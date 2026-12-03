# free signals: https://194-242-56-10.sslip.io/m/gh
"""Targeted probes that try to kill both the boundary-slope mechanism and
its leading alternative.

The mechanism sweep (`phase4_tau_sweep.py --mechanism`) measures what tau
does. These probes test *why*, by constructing cases where the competing
explanations make different predictions and checking which one the code
actually obeys. Each probe is exact or near-exact algebra rather than a
correlation, so each one can come back "no" unambiguously.

Probe 1  reparameterization equivalence
    In the regime where smooth_clip is effectively the identity, the soft
    position depends on (scale, tau) only through their RATIO, because
    tanh(scale * g / tau) is a function of scale/tau alone. If that holds
    numerically, then this sweep's "temperature" axis is, over most of its
    range, the same axis as signal gain -- and a gain axis is not a
    faithfulness axis.

Probe 2  loss sensitivity to gain
    Sharpe is invariant to a uniform rescaling of the position when costs
    are exactly proportional. So if probe 1 holds, the loss should be nearly
    flat along the tau axis, and whatever variation remains has to come from
    the two things that break the invariance: smooth_clip's saturation at
    large tau, and smooth_abs's quadratic knee at small position scale.
    Measured by ablating each in turn.

Probe 3  where the hard limit actually starts (EXPLORATORY)
    Not part of the confirmatory result and deliberately small. The sweep's
    stated purpose was to watch gradients degrade as the relaxation
    approaches a step function. If the reason no degradation appeared is
    that the swept range never reached that regime, then extending tau below
    the swept range should show it. One asset, one seed, no claims drawn
    beyond "the regime boundary is here, and the published sweep is on the
    wrong side of it."

Run:  python -m experiments.phase4_falsification_probes
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe
from diffbt.relaxations import smooth_clip
from experiments.phase1_ema import TRAIN_FRAC, ema_crossover_signal, init_params
from experiments.phase4_tau_sweep import (
    _params_to_array,
    gradient_snr_components,
    loss_fn,
    position_map,
)

PROBE_SYMBOL = "BTCUSDT"
PROBE_SEED = 0
SWEPT_TAUS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
EXTENDED_TAUS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)


def _raw_scale_for(scale: float) -> float:
    """Inverse softplus: the raw parameter that yields a given scale."""
    return float(np.log(np.expm1(scale)))


# ---------------------------------------------------------------------------
# Probe 1: does the position map depend on (scale, tau) only via scale/tau?
# ---------------------------------------------------------------------------
def probe_reparameterization_equivalence(close, params, taus=SWEPT_TAUS,
                                         factor: float = 10.0) -> list[dict]:
    """Compare w(scale, tau) against w(scale * c, tau * c).

    tanh's argument is invariant under this transformation exactly.
    smooth_clip's is not, so any discrepancy isolates the clip's
    contribution -- which is the point: it tells us over which part of the
    swept range the "temperature" is doing something a gain change could
    not do.
    """
    g = ema_crossover_signal(close, params)          # signal at scale = softplus(raw)
    rows = []
    for tau in taus:
        w_base = position_map(g, tau)
        w_reparam = position_map(g * factor, tau * factor)
        denom = float(jnp.mean(jnp.abs(w_base)))
        rows.append({
            "tau": tau,
            "max_abs_diff": float(jnp.max(jnp.abs(w_base - w_reparam))),
            "rel_diff": float(jnp.mean(jnp.abs(w_base - w_reparam))) / denom if denom else np.nan,
            "mean_abs_w": denom,
        })
    return rows


# ---------------------------------------------------------------------------
# Probe 2: what actually moves the loss along the tau axis?
# ---------------------------------------------------------------------------
def _loss_with_overrides(params, close, log_returns, tau, cost_bps=None):
    cfg = BacktestConfig(tau=tau) if cost_bps is None else BacktestConfig(tau=tau, cost_bps=cost_bps)
    signal = ema_crossover_signal(close, params)
    return float(negative_sharpe(simulate(signal, log_returns, cfg).net_returns))


def probe_loss_sensitivity(close, log_returns, params, taus=SWEPT_TAUS) -> list[dict]:
    """The loss and its gradient norm across tau, with and without costs.

    Zero-cost is the clean scale-invariance case: with cost_bps = 0 the
    smooth_abs term drops out of net returns entirely, so Sharpe becomes
    exactly invariant to a uniform position rescaling, and any remaining
    tau-dependence must come from the position map's own nonlinearity.
    """
    grad_fn = jax.grad(loss_fn)
    rows = []
    for tau in taus:
        gn = float(jnp.linalg.norm(_params_to_array(
            grad_fn(params, close, log_returns, tau))))

        def zero_cost_loss(p):
            sig = ema_crossover_signal(close, p)
            res = simulate(sig, log_returns, BacktestConfig(tau=tau, cost_bps=0.0))
            return negative_sharpe(res.net_returns)

        gn_free = float(jnp.linalg.norm(_params_to_array(jax.grad(zero_cost_loss)(params))))
        rows.append({
            "tau": tau,
            "loss": _loss_with_overrides(params, close, log_returns, tau),
            "loss_zero_cost": _loss_with_overrides(params, close, log_returns, tau, cost_bps=0.0),
            "grad_norm": gn,
            "grad_norm_zero_cost": gn_free,
        })
    return rows


# ---------------------------------------------------------------------------
# Probe 3 (EXPLORATORY): where does the hard-sign regime actually begin?
# ---------------------------------------------------------------------------
def probe_extended_tau(close, log_returns, params, taus=EXTENDED_TAUS) -> list[dict]:
    """SNR and boundary occupancy below the swept range.

    Exploratory. One asset, one seed, no seed averaging, no confirmatory
    claim attached. Its only job is to show whether the quantities the
    published sweep reported as "not collapsing" do collapse once tau is
    actually small relative to the signal.
    """
    rows = []
    for tau in taus:
        key = jax.random.PRNGKey(PROBE_SEED * 100_003 + hash(tau) % 99_991)
        comp = gradient_snr_components(key, params, close, log_returns, tau)
        sig = ema_crossover_signal(close, params)
        sech2 = float(jnp.mean(1.0 - jnp.tanh(sig / tau) ** 2))
        rows.append({
            "tau": tau,
            "tau_over_signal_median": tau / float(jnp.median(jnp.abs(sig))),
            "mean_sech2": sech2,
            "near_boundary_frac": float(jnp.mean(jnp.abs(sig) < tau)),
            "gradient_mean_norm": comp["mean_norm"],
            "gradient_std_norm": comp["std_norm"],
            "gradient_snr": comp["snr"],
        })
    return rows


def main() -> dict:
    data = load_prices(PROBE_SYMBOL)
    train, _ = data.train_test_split(TRAIN_FRAC)
    params = init_params(jax.random.PRNGKey(PROBE_SEED))
    close, log_returns = train.close, train.log_returns

    print(f"Probes on {PROBE_SYMBOL}, seed {PROBE_SEED}, "
          f"{len(close)} training bars.\n")

    print("=== Probe 1: is the tau axis a gain axis? ===")
    print("w(g, tau) vs w(10g, 10tau). Identical => tau and signal gain are")
    print("the same knob, and this sweep never varied a temperature.\n")
    print(f"{'tau':>8} {'mean|w|':>10} {'max|diff|':>12} {'rel_diff':>12}")
    p1 = probe_reparameterization_equivalence(close, params)
    for r in p1:
        print(f"{r['tau']:>8} {r['mean_abs_w']:>10.5f} {r['max_abs_diff']:>12.3e} "
              f"{r['rel_diff']:>12.3e}")

    print("\n=== Probe 2: what moves the loss along the tau axis? ===")
    print("With cost_bps=0 the cost term vanishes and Sharpe is exactly")
    print("invariant to position scale, so any residual tau-dependence is")
    print("the position map's own nonlinearity.\n")
    print(f"{'tau':>8} {'loss':>12} {'loss(c=0)':>12} {'|grad|':>12} {'|grad|(c=0)':>13}")
    p2 = probe_loss_sensitivity(close, log_returns, params)
    for r in p2:
        print(f"{r['tau']:>8} {r['loss']:>12.6f} {r['loss_zero_cost']:>12.6f} "
              f"{r['grad_norm']:>12.4e} {r['grad_norm_zero_cost']:>13.4e}")

    print("\n=== Probe 3 (EXPLORATORY): below the swept range ===")
    print("Not a confirmatory result. One asset, one seed.\n")
    print(f"{'tau':>9} {'tau/|s|':>9} {'sech2':>9} {'near_bnd':>9} "
          f"{'mean_norm':>11} {'std_norm':>11} {'snr':>9}")
    p3 = probe_extended_tau(close, log_returns, params)
    for r in p3:
        print(f"{r['tau']:>9.0e} {r['tau_over_signal_median']:>9.3f} "
              f"{r['mean_sech2']:>9.4f} {r['near_boundary_frac']:>9.4f} "
              f"{r['gradient_mean_norm']:>11.4e} {r['gradient_std_norm']:>11.4e} "
              f"{r['gradient_snr']:>9.3f}")

    return {"reparameterization": p1, "loss_sensitivity": p2, "extended_tau": p3}


if __name__ == "__main__":
    main()
