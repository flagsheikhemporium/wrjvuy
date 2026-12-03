# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Phase 4: the temperature (tau) sweep -- this project's centerpiece.

Measures four quantities across a tau sweep, per docs/ROADMAP.md section 6:

1. Faithfulness gap   |Sharpe_hard(theta) - Sharpe_soft(theta, tau)| at the
   trained theta -- should shrink as tau -> 0.
2. Gradient signal-to-noise   ||mean grad|| / ||std grad|| across
   block-resampled contiguous sub-windows of the training series, measured
   at each run's random initial theta -- should collapse as tau -> 0, since
   the soft strategy becomes a step function again. (Resampling individual
   bars would break the temporal structure the EMA and the backtest scan
   both depend on, hence contiguous blocks rather than i.i.d. bootstrap.)
3. Optimization success   final hard-mode training Sharpe after a fixed
   step budget, at each tau.
4. Generalization gap   train-hard minus test-hard Sharpe, at each tau.

The central claim under test: (1) and (2) pull in opposite directions, so
there is an interior optimum tau, and annealing tau to zero is wrong past
some point. A second hypothesis: tau acts as a regularizer, so moderate tau
may show a *smaller* generalization gap than small tau even after
accounting for its lower training score.

Protocol, matching the roadmap: multiple assets (BTC/ETH/SOL, not one
series), fixed reported seeds, runnable from one script, every headline
number hard-mode -- soft-mode numbers appear only in the faithfulness gap,
where they are the subject.

NOT yet implemented, scoped out rather than silently skipped: walk-forward
validation. Every asset still uses a single chronological 70/30 split, the
same limitation Milestones 1.3/1.4 and the Phase 2 portfolio experiment all
carry. The roadmap says walk-forward should land "once Phase 2 makes it
affordable" -- Phase 2 is done, but implementing the walk-forward protocol
itself is separate work this file does not do. Flagged here rather than
left to be discovered as a gap in what "the centerpiece" actually measured.

Run directly:  python -m experiments.phase4_tau_sweep
"""

from __future__ import annotations

import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe, sharpe
from diffbt.relaxations import smooth_clip, soft_sign
from experiments.phase1_ema import TRAIN_FRAC, ema_crossover_signal, init_params
import pandas as pd

from analysis.schema import (
    build_phase4_mechanism_row,
    build_phase4_row,
    git_commit,
    git_is_dirty,
    sha256_file,
    utc_timestamp,
    write_phase4_mechanism_results,
    write_phase4_results,
)

RESULTS_PATH = "results/raw/phase4_tau_sweep.csv"
MECHANISM_RESULTS_PATH = "results/raw/phase4_mechanism_sweep.csv"

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
TAUS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
SEEDS = (0, 1, 2, 3, 4)
N_STEPS = 250
LEARNING_RATE = 0.05
N_SNR_SUBSAMPLES = 10
SNR_WINDOW_FRAC = 0.8

# smooth_abs's default eps, from diffbt.relaxations. Recorded as a config
# identifier because it sets the position scale below which transaction
# costs stop being proportional and become quadratic -- which turns out to
# matter for reading this sweep.
SMOOTH_ABS_EPS = 1e-4

# Fields the mechanism run must reproduce bit-for-bit from the original
# sweep. If instrumenting the run moves any of these, the instrumentation
# changed the experiment.
REPRODUCIBILITY_CHECK_FIELDS = (
    "train_hard_sharpe",
    "train_soft_sharpe",
    "faithfulness_gap",
    "test_hard_sharpe",
    "generalization_gap",
    "gradient_snr",
    "gradient_mean_norm",
    "gradient_std_norm",
)


def _params_to_array(params: dict) -> jax.Array:
    return jnp.array([params["log_hl_fast"], params["raw_gap"], params["raw_scale"]])


def loss_fn(params: dict, close: jax.Array, log_returns: jax.Array, tau: float) -> jax.Array:
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig(tau=tau))
    return negative_sharpe(result.net_returns)


def evaluate_sharpe(params: dict, close: jax.Array, log_returns: jax.Array,
                    tau: float, hard: bool) -> float:
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig(tau=tau, hard=hard))
    return float(sharpe(result.net_returns))


def train_at_tau(seed: int, train, tau: float, n_steps: int = N_STEPS,
                 lr: float = LEARNING_RATE) -> dict:
    key = jax.random.PRNGKey(seed)
    params = init_params(key)
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)
    value_and_grad_fn = jax.value_and_grad(loss_fn)

    @jax.jit
    def step(params, opt_state):
        loss, grads = value_and_grad_fn(params, train.close, train.log_returns, tau)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    for _ in range(n_steps):
        params, opt_state, loss = step(params, opt_state)
    return params


def _resampled_windows(key: jax.Array, close: jax.Array, log_returns: jax.Array,
                       n_subsamples: int, window_frac: float) -> list:
    """The exact contiguous sub-windows gradient_snr_components draws its
    gradient samples from. Factored out so a diagnostic (see
    boundary_occupancy_components) can measure something else on the
    identical windows, rather than an approximation of them -- if the two
    functions ever used different random draws, a claim that "occupancy
    tracks the gradient numbers" would be comparing different data."""
    T = close.shape[0]
    window_len = int(T * window_frac)
    windows = []
    for _ in range(n_subsamples):
        key, subkey = jax.random.split(key)
        start = int(jax.random.randint(subkey, (), 0, T - window_len + 1))
        windows.append((close[start:start + window_len], log_returns[start:start + window_len]))
    return windows


def _resampled_gradients(key: jax.Array, params: dict, close: jax.Array, log_returns: jax.Array,
                         tau: float, n_subsamples: int, window_frac: float) -> jax.Array:
    windows = _resampled_windows(key, close, log_returns, n_subsamples, window_frac)
    grads = [
        _params_to_array(jax.grad(loss_fn)(params, sub_close, sub_log_returns, tau))
        for sub_close, sub_log_returns in windows
    ]
    return jnp.stack(grads)


def gradient_snr_components(key: jax.Array, params: dict, close: jax.Array, log_returns: jax.Array,
                            tau: float, n_subsamples: int = N_SNR_SUBSAMPLES,
                            window_frac: float = SNR_WINDOW_FRAC) -> dict:
    """SNR's numerator and denominator, measured separately.

    The ratio alone can't distinguish two different low-tau failure modes:
    a shrinking mean_norm (the classical "vanishing gradient" signature,
    from saturating tanh/sigmoid relaxations) versus a shrinking std_norm
    (the mechanism this project's block-resampled SNR was designed to
    watch for). Returning both lets a flat/rising ratio be checked against
    which one is actually moving.
    """
    grads = _resampled_gradients(key, params, close, log_returns, tau, n_subsamples, window_frac)
    mean_norm = float(jnp.linalg.norm(jnp.mean(grads, axis=0)))
    std_norm = float(jnp.linalg.norm(jnp.std(grads, axis=0)))
    return {"mean_norm": mean_norm, "std_norm": std_norm, "snr": mean_norm / (std_norm + 1e-12)}


def gradient_snr(key: jax.Array, params: dict, close: jax.Array, log_returns: jax.Array,
                 tau: float, n_subsamples: int = N_SNR_SUBSAMPLES,
                 window_frac: float = SNR_WINDOW_FRAC) -> float:
    return gradient_snr_components(key, params, close, log_returns, tau, n_subsamples, window_frac)["snr"]


def position_map(signal: jax.Array, tau: float, max_leverage: float = 1.0) -> jax.Array:
    """The soft position map simulate() applies, as a standalone pure
    function of the signal.

    This must stay byte-identical to the soft branch of
    diffbt.backtest.simulate's step(): smooth_clip(soft_sign(s, tau), -lev,
    lev, tau). Duplicated here (rather than imported out of the scan) only
    so a diagnostic can differentiate the position map on its own; a test
    asserts the two agree, so drift between them fails loudly.

    Note that tau appears TWICE -- once as the tanh temperature and once as
    the smooth_clip temperature. Any account of "what tau does to the
    gradient" that only considers the tanh is describing half the map.
    """
    return smooth_clip(soft_sign(signal, tau), -max_leverage, max_leverage, tau)


# Autodiff helpers, built once at import.
#
# Defined at module scope with tau as a traced ARGUMENT rather than closed
# over inside _boundary_stats. Building them per call creates a fresh Python
# function object each time, which JAX cannot match against its compilation
# cache, so every call retraces: the sweep grew past 4 GB of accumulated
# traces and did not finish. As written here it compiles once per array
# shape and the whole sweep reuses those two executables.
_position_slope = jax.jit(jax.vmap(jax.grad(position_map, argnums=0),
                                   in_axes=(0, None)))
_clip_slope = jax.jit(jax.vmap(jax.grad(lambda y, t: smooth_clip(y, -1.0, 1.0, t),
                                        argnums=0),
                               in_axes=(0, None)))


def _boundary_stats(signal: jax.Array, tau: float, cost_eps: float = 1e-4) -> dict:
    """Every per-window boundary/regime quantity, from one signal series.

    mean_sech2       mean of sech^2(signal/tau). This is the shape factor in
                     d(tanh(x/tau))/dx = (1/tau) * sech^2(x/tau) -- computed
                     as 1 - tanh(x/tau)^2 rather than 1/cosh(x/tau)^2, since
                     cosh overflows for |signal| >> tau while tanh saturates
                     safely to +-1. The two forms are exactly equal in exact
                     arithmetic; in float32 the 1 - tanh^2 form underflows to
                     exactly 0 once |signal|/tau > ~8.7, where the true value
                     is ~1e-8 and contributes nothing to the mean anyway.
    near_boundary_frac  fraction of timesteps with |signal| < tau. A cruder
                     threshold count, kept for intuition.
    slope_amplification  mean_sech2 / tau. THIS, not mean_sech2, is the
                     quantity the O(1/tau) hypothesis actually names: the
                     hypothesis is about local slope, and local slope carries
                     the 1/tau prefactor. Reporting mean_sech2 alone would
                     understate the predicted effect by a factor of tau.
    mean_clip_deriv  mean d(smooth_clip)/d(its input), evaluated at
                     tanh(signal/tau). The second tau-dependent Jacobian
                     factor, which a tanh-only account omits entirely.
    mean_abs_slope   mean |dw/ds| for the FULL composite map, by autodiff.
                     This is the honest "local derivative amplification":
                     clip' * (1/tau) * sech^2. Computed by differentiation
                     rather than by multiplying the two factors above, so it
                     cannot inherit an algebra error from them -- a test
                     checks the analytic product against this.
    mean_abs_position  mean |w|. How large a bet the soft strategy actually
                     takes. In the affine regime this scales as 1/tau.
    mean_abs_dposition mean |w_t - w_{t-1}|, the turnover scale.
    frac_turnover_below_cost_eps  fraction of bars whose turnover falls below
                     smooth_abs's eps. smooth_abs(x) = sqrt(x^2+eps^2)-eps is
                     ~|x| for |x| >> eps but ~x^2/(2 eps) for |x| << eps, so
                     a high value here means the cost model is effectively
                     quadratic rather than proportional -- a different
                     strategy, not a different temperature.
    signal_abs_median / signal_abs_max  scale of the signal itself. These do
                     NOT depend on tau (the EMA crossover is computed before
                     the relaxation), which is what makes them the right
                     denominator for a regime diagnostic.
    tau_over_signal_median  tau / median|signal|. The dimensionless number
                     that actually says where in the relaxation's regime a
                     given tau sits. tau alone does not: tau is in signal
                     units, and the signal here is ~1e-3, so a "small" tau of
                     0.01 is still ten times larger than the thing it is
                     supposed to be sharpening.
    """
    sech2 = 1.0 - jnp.tanh(signal / tau) ** 2
    clip_deriv = _clip_slope(jnp.tanh(signal / tau), tau)
    slope = _position_slope(signal, tau)
    w = position_map(signal, tau)
    dw = jnp.abs(jnp.diff(w))
    abs_signal = jnp.abs(signal)
    median_abs = float(jnp.median(abs_signal))
    return {
        "mean_sech2": float(jnp.mean(sech2)),
        "near_boundary_frac": float(jnp.mean(abs_signal < tau)),
        "slope_amplification": float(jnp.mean(sech2)) / tau,
        "mean_clip_deriv": float(jnp.mean(clip_deriv)),
        "mean_abs_slope": float(jnp.mean(jnp.abs(slope))),
        "mean_abs_position": float(jnp.mean(jnp.abs(w))),
        "mean_abs_dposition": float(jnp.mean(dw)),
        "frac_turnover_below_cost_eps": float(jnp.mean(dw < cost_eps)),
        "signal_abs_median": median_abs,
        "signal_abs_max": float(jnp.max(abs_signal)),
        "tau_over_signal_median": tau / median_abs if median_abs > 0 else float("inf"),
    }


def boundary_occupancy_components(key: jax.Array, params: dict, close: jax.Array, log_returns: jax.Array,
                                  tau: float, n_subsamples: int = N_SNR_SUBSAMPLES,
                                  window_frac: float = SNR_WINDOW_FRAC) -> dict:
    """Direct test of the boundary-slope hypothesis (docs/ROADMAP.md
    section 6, 2026-08-20): does the fraction of signal mass near the
    decision boundary track gradient_mean_norm's observed growth as tau
    shrinks?

    Uses _resampled_windows with the SAME key gradient_snr_components
    would receive, so a caller can pass run_one's exact snr_key and get
    occupancy measured on the identical windows that produced a given
    run's gradient_mean_norm -- comparing occupancy against gradient
    numbers from different random windows would not actually test
    anything.

    Returns every quantity in _boundary_stats, averaged over the windows.
    All windows are the same length, so a mean of per-window means is the
    pooled mean, not a weighted approximation of it.
    """
    windows = _resampled_windows(key, close, log_returns, n_subsamples, window_frac)
    per_window = [
        _boundary_stats(ema_crossover_signal(sub_close, params), tau)
        for sub_close, _ in windows
    ]
    return {k: float(np.mean([d[k] for d in per_window])) for k in per_window[0]}


def boundary_occupancy_full_series(params: dict, close: jax.Array, tau: float) -> dict:
    """The same quantities on the entire training series, with no window
    resampling at all.

    Why both: boundary_occupancy_components shares gradient_snr's windows,
    which is what makes occupancy comparable to a given run's gradient
    numbers -- but those windows are drawn from a key that includes tau, so
    a different set of bars is used at every tau. That is fine for pairing
    and wrong for scaling analysis, where any drift across tau must come
    from tau and not from which 80% of the series got drawn. This version
    is deterministic and uses identical bars at every tau, so a log-log
    slope fitted on it is measuring the relaxation and nothing else.
    """
    return _boundary_stats(ema_crossover_signal(close, params), tau)


def run_one(symbol: str, seed: int, tau: float, train, test,
            measure_mechanism: bool = False) -> dict:
    """One (symbol, seed, tau) cell.

    ``measure_mechanism`` adds the boundary/regime instruments and nothing
    else. It does not touch the training call, the evaluation calls, the SNR
    key, or any existing field -- the mechanism run has to reproduce the
    original sweep's numbers exactly or the instrumentation has changed the
    experiment, which a test and a run-time check both verify.
    """
    t0 = time.time()
    trained_params = train_at_tau(seed, train, tau)
    elapsed = time.time() - t0

    train_hard = evaluate_sharpe(trained_params, train.close, train.log_returns, tau, hard=True)
    train_soft = evaluate_sharpe(trained_params, train.close, train.log_returns, tau, hard=False)
    test_hard = evaluate_sharpe(trained_params, test.close, test.log_returns, tau, hard=True)

    # SNR is measured at the random INITIAL theta, not the trained one -- it
    # characterizes tau's raw gradient quality at the start of training,
    # independent of wherever a particular run's optimization ends up.
    init_theta = init_params(jax.random.PRNGKey(seed))
    snr_key = jax.random.PRNGKey(seed * 100_003 + hash(tau) % 99_991)
    snr_components = gradient_snr_components(snr_key, init_theta, train.close, train.log_returns, tau)

    row = {
        "symbol": symbol,
        "seed": seed,
        "tau": tau,
        "train_hard_sharpe": train_hard,
        "train_soft_sharpe": train_soft,
        "faithfulness_gap": abs(train_hard - train_soft),
        "test_hard_sharpe": test_hard,
        "generalization_gap": train_hard - test_hard,
        "gradient_snr": snr_components["snr"],
        "gradient_mean_norm": snr_components["mean_norm"],
        "gradient_std_norm": snr_components["std_norm"],
        "seconds": elapsed,
    }

    if measure_mechanism:
        # Same init_theta and the same snr_key the gradients just used, so
        # occupancy describes the windows that produced this row's
        # gradient_mean_norm rather than a fresh draw.
        row.update(boundary_occupancy_components(
            snr_key, init_theta, train.close, train.log_returns, tau
        ))
        for k, v in boundary_occupancy_full_series(init_theta, train.close, tau).items():
            row["fs_" + k] = v

    return row


def main(symbols=SYMBOLS, seeds=SEEDS, taus=TAUS, results_path: str = RESULTS_PATH) -> list[dict]:
    rows = []
    result_rows = []
    commit = git_commit()
    timestamp = utc_timestamp()
    for symbol in symbols:
        data = load_prices(symbol)
        train, test = data.train_test_split(TRAIN_FRAC)
        for tau in taus:
            for seed in seeds:
                row = run_one(symbol, seed, tau, train, test)
                rows.append(row)
                result_rows.append(build_phase4_row(
                    row, symbol, train, test,
                    n_steps=N_STEPS, learning_rate=LEARNING_RATE,
                    n_snr_subsamples=N_SNR_SUBSAMPLES, snr_window_frac=SNR_WINDOW_FRAC,
                    git_commit_hash=commit, timestamp=timestamp,
                ))
                print(
                    f"{symbol:<10} tau={tau:<7} seed={seed}  "
                    f"train_hard={row['train_hard_sharpe']:+.3f}  "
                    f"faithfulness_gap={row['faithfulness_gap']:.4f}  "
                    f"test_hard={row['test_hard_sharpe']:+.3f}  "
                    f"gen_gap={row['generalization_gap']:+.3f}  "
                    f"grad_snr={row['gradient_snr']:8.3f}  "
                    f"mean_norm={row['gradient_mean_norm']:.4g}  "
                    f"std_norm={row['gradient_std_norm']:.4g}  "
                    f"({row['seconds']:.2f}s)"
                )

    print("\n=== Per-tau summary (mean across symbols x seeds) ===")
    for tau in taus:
        tau_rows = [r for r in rows if r["tau"] == tau]
        faith = np.mean([r["faithfulness_gap"] for r in tau_rows])
        snr = np.mean([r["gradient_snr"] for r in tau_rows])
        mean_norm = np.mean([r["gradient_mean_norm"] for r in tau_rows])
        std_norm = np.mean([r["gradient_std_norm"] for r in tau_rows])
        train_hard = np.mean([r["train_hard_sharpe"] for r in tau_rows])
        test_hard = np.mean([r["test_hard_sharpe"] for r in tau_rows])
        gen_gap = np.mean([r["generalization_gap"] for r in tau_rows])
        print(
            f"tau={tau:<7}  faithfulness_gap={faith:.4f}  grad_snr={snr:9.3f}  "
            f"mean_norm={mean_norm:.4g}  std_norm={std_norm:.4g}  "
            f"train_hard={train_hard:+.3f}  test_hard={test_hard:+.3f}  "
            f"gen_gap={gen_gap:+.3f}"
        )

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    write_phase4_results(result_rows, results_path)
    print(f"\nWrote {len(result_rows)} rows to {results_path}")

    return rows


def run_mechanism_sweep(symbols=SYMBOLS, seeds=SEEDS, taus=TAUS,
                        results_path: str = MECHANISM_RESULTS_PATH,
                        baseline_path: str = RESULTS_PATH) -> list[dict]:
    """The identical 3 x 7 x 5 sweep, with the boundary instruments recorded.

    Nothing about the protocol changes: same assets, same tau grid, same
    seeds, same optimizer, same step budget, same split, same block
    resampling, same SNR key derivation. The only difference is that more is
    measured.

    Before writing anything, every row's pre-existing fields are checked
    against the original artifact at `baseline_path`. If instrumenting the
    run perturbed a single reported number, that is a defect in the
    instrumentation and this function says so instead of publishing a
    quietly-different result under a new filename.
    """
    import jax as _jax

    commit = git_commit()
    dirty = git_is_dirty()
    timestamp = utc_timestamp()
    x64 = bool(_jax.config.read("jax_enable_x64"))

    if dirty:
        print("WARNING: working tree is dirty. The git_commit recorded in this "
              "run's rows does not identify the code that produced them.\n")

    baseline = None
    if os.path.exists(baseline_path):
        baseline = pd.read_csv(baseline_path)

    rows, result_rows, mismatches = [], [], []
    for symbol in symbols:
        data = load_prices(symbol)
        train, test = data.train_test_split(TRAIN_FRAC)
        data_hash = sha256_file(os.path.join("data", f"{symbol}_1d.csv"))
        for tau in taus:
            for seed in seeds:
                row = run_one(symbol, seed, tau, train, test, measure_mechanism=True)
                rows.append(row)

                if baseline is not None:
                    prior = baseline[(baseline.symbol == symbol)
                                     & (baseline.seed == seed)
                                     & (np.isclose(baseline.tau, tau))]
                    if len(prior) == 1:
                        for field in REPRODUCIBILITY_CHECK_FIELDS:
                            old, new = float(prior.iloc[0][field]), float(row[field])
                            if not np.isclose(old, new, rtol=1e-9, atol=1e-12):
                                mismatches.append((symbol, seed, tau, field, old, new))

                result_rows.append(build_phase4_mechanism_row(
                    row, symbol, train, test,
                    n_steps=N_STEPS, learning_rate=LEARNING_RATE,
                    n_snr_subsamples=N_SNR_SUBSAMPLES, snr_window_frac=SNR_WINDOW_FRAC,
                    git_commit_hash=commit, timestamp=timestamp,
                    baseline_commit=commit, data_sha256=data_hash,
                    jax_x64_enabled=x64,
                    cost_bps=BacktestConfig().cost_bps,
                    max_leverage=BacktestConfig().max_leverage,
                    smooth_abs_eps=SMOOTH_ABS_EPS,
                ))
                print(
                    f"{symbol:<10} tau={tau:<7} seed={seed}  "
                    f"grad_mean={row['gradient_mean_norm']:.4g}  "
                    f"snr={row['gradient_snr']:7.3f}  "
                    f"sech2={row['fs_mean_sech2']:.4f}  "
                    f"near_bnd={row['fs_near_boundary_frac']:.4f}  "
                    f"slope_amp={row['fs_slope_amplification']:9.2f}  "
                    f"tau/|s|={row['fs_tau_over_signal_median']:9.2f}"
                )

    print("\n=== Reproducibility check against the original sweep ===")
    if baseline is None:
        print(f"  SKIPPED: no baseline artifact at {baseline_path}")
    elif mismatches:
        print(f"  FAILED: {len(mismatches)} field(s) differ from the original run.")
        for m in mismatches[:10]:
            print(f"    {m[0]} seed={m[1]} tau={m[2]} {m[3]}: {m[4]!r} -> {m[5]!r}")
        raise SystemExit(
            "Instrumentation changed the experiment. Not writing results: a "
            "mechanism analysis of numbers that no longer match the published "
            "sweep would be analysing a different experiment."
        )
    else:
        print(f"  PASSED: all {len(REPRODUCIBILITY_CHECK_FIELDS)} reported fields "
              f"reproduce exactly across all {len(rows)} cells.")

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    write_phase4_mechanism_results(result_rows, results_path)
    print(f"\nWrote {len(result_rows)} rows to {results_path}")
    print(f"Original artifact at {baseline_path} left untouched.")
    return rows


if __name__ == "__main__":
    import sys

    if "--mechanism" in sys.argv:
        run_mechanism_sweep()
    else:
        main()
