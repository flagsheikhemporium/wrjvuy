# free signals: https://194-242-56-10.sslip.io/m/gh
"""Milestone 1.4: gradient descent vs. random search vs. a grid, on an
equal budget of simulator evaluations.

This reuses the exact strategy family from ``experiments/phase1_ema.py`` —
same three parameters, same signal, same simulator — and only swaps out how
each method searches that parameter space. That is deliberate: this is a
test of the search method, not a test of the strategy.

Budget accounting. One gradient step costs a forward pass plus a backward
pass through the same graph, so it is charged as 2 evaluation-units.
Random search and the grid pay 1 unit per candidate (forward pass only, no
backward pass to compute). ``GRADIENT_STEPS`` gradient steps therefore cost
``2 * GRADIENT_STEPS`` units, and that is the number of candidates each
derivative-free baseline gets — not the same step count, which would quietly
give gradient descent twice its stated budget.

The methods are also let each optimize what they are actually suited for:
gradient descent can only follow the soft, differentiable surrogate, so its
training criterion is soft train Sharpe. Random search and the grid need no
gradient at all, so there is no reason to hand them the same handicap —
they optimize the real, hard-mode train Sharpe directly. Handicapping the
derivative-free baselines with an unnecessary relaxation would stack the
comparison in gradient descent's favor before it starts, which defeats the
point of asking whether differentiability earns its keep.

Report a spread across seeds, not a best-of-N pick — the same reporting
practice ``docs/ROADMAP.md`` flags as exactly what the Phase 4 chapter
criticizes.

Run directly:  python -m experiments.compare_optimizers
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import optax

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe
from experiments.phase1_ema import (
    TRAIN_FRAC,
    ema_crossover_signal,
    evaluate,
    init_params,
    loss_fn,
)

GRADIENT_STEPS = 250
EVAL_UNIT_BUDGET = 2 * GRADIENT_STEPS   # shared budget, single-forward-pass units
GRID_POINTS_PER_DIM = 8                 # 8**3 = 512, ~parity with EVAL_UNIT_BUDGET
LEARNING_RATE = 0.05
SEEDS = (0, 1, 2, 3, 4)

# Search ranges shared by random search and the grid. Must cover the same
# region init_params draws from, or gradient descent and the derivative-free
# baselines aren't even searching the same space.
LOG_HL_FAST_RANGE = (float(jnp.log(2.0)), float(jnp.log(30.0)))
RAW_GAP_RANGE = (-2.0, 2.0)
RAW_SCALE_RANGE = (-2.0, 2.0)


def _params_from_array(arr: jax.Array) -> dict:
    return {"log_hl_fast": arr[0], "raw_gap": arr[1], "raw_scale": arr[2]}


def _hard_negative_sharpe(params: dict, close: jax.Array, log_returns: jax.Array) -> jax.Array:
    """The true (non-differentiable) training objective, for the methods
    that don't need it to be smooth."""
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig(hard=True))
    return negative_sharpe(result.net_returns)


def evaluate_all(params: dict, train, test, train_hard: bool) -> dict:
    return {
        "train_sharpe": evaluate(params, train.close, train.log_returns, hard=train_hard),
        "test_sharpe": evaluate(params, test.close, test.log_returns, hard=False),
        "test_hard_sharpe": evaluate(params, test.close, test.log_returns, hard=True),
    }


# --------------------------------------------------------------------------
# Method 1: gradient descent (Adam on the soft surrogate)
# --------------------------------------------------------------------------
def run_gradient_descent(seed: int, train, n_steps: int = GRADIENT_STEPS,
                         lr: float = LEARNING_RATE):
    key = jax.random.PRNGKey(seed)
    params = init_params(key)
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)
    value_and_grad_fn = jax.value_and_grad(loss_fn)

    @jax.jit
    def step(params, opt_state):
        loss, grads = value_and_grad_fn(params, train.close, train.log_returns)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    t0 = time.time()
    for _ in range(n_steps):
        params, opt_state, loss = step(params, opt_state)
    elapsed = time.time() - t0
    return params, elapsed, 2 * n_steps  # evaluation-units spent


# --------------------------------------------------------------------------
# Method 2: random search (hard train Sharpe, uniform over the same range)
# --------------------------------------------------------------------------
def run_random_search(seed: int, train, n_evals: int = EVAL_UNIT_BUDGET):
    # Offset from the gradient-descent seed so the two methods never draw
    # the same underlying random stream for what are conceptually different
    # random choices (an init point vs. a full candidate pool).
    key = jax.random.PRNGKey(seed + 10_000)
    lo = jnp.array([LOG_HL_FAST_RANGE[0], RAW_GAP_RANGE[0], RAW_SCALE_RANGE[0]])
    hi = jnp.array([LOG_HL_FAST_RANGE[1], RAW_GAP_RANGE[1], RAW_SCALE_RANGE[1]])
    samples = jax.random.uniform(key, (n_evals, 3), minval=lo, maxval=hi)

    t0 = time.time()
    losses = jax.vmap(
        lambda arr: _hard_negative_sharpe(_params_from_array(arr), train.close, train.log_returns)
    )(samples)
    losses = jax.block_until_ready(losses)
    elapsed = time.time() - t0

    best_idx = int(jnp.argmin(losses))
    return _params_from_array(samples[best_idx]), elapsed, n_evals


# --------------------------------------------------------------------------
# Method 3: grid search (hard train Sharpe, deterministic -- no seed)
# --------------------------------------------------------------------------
def run_grid_search(train, n_per_dim: int = GRID_POINTS_PER_DIM):
    fast_grid = jnp.linspace(*LOG_HL_FAST_RANGE, n_per_dim)
    gap_grid = jnp.linspace(*RAW_GAP_RANGE, n_per_dim)
    scale_grid = jnp.linspace(*RAW_SCALE_RANGE, n_per_dim)
    mesh = jnp.stack(
        jnp.meshgrid(fast_grid, gap_grid, scale_grid, indexing="ij"), axis=-1
    )
    grid_points = mesh.reshape(-1, 3)

    t0 = time.time()
    losses = jax.vmap(
        lambda arr: _hard_negative_sharpe(_params_from_array(arr), train.close, train.log_returns)
    )(grid_points)
    losses = jax.block_until_ready(losses)
    elapsed = time.time() - t0

    best_idx = int(jnp.argmin(losses))
    return _params_from_array(grid_points[best_idx]), elapsed, grid_points.shape[0]


def _print_seeded_table(name: str, entries: list[dict]) -> None:
    print(f"-- {name} --")
    for r in entries:
        print(
            f"  seed={r['seed']}  train={r['train_sharpe']:+.3f}  "
            f"test={r['test_sharpe']:+.3f}  test_hard={r['test_hard_sharpe']:+.3f}  "
            f"evals={r['evals']}  ({r['seconds']:.2f}s)"
        )
    train_vals = [r["train_sharpe"] for r in entries]
    test_hard_vals = [r["test_hard_sharpe"] for r in entries]
    print(
        f"  spread: train [{min(train_vals):+.3f}, {max(train_vals):+.3f}]  "
        f"test_hard [{min(test_hard_vals):+.3f}, {max(test_hard_vals):+.3f}]\n"
    )


def main(seeds=SEEDS) -> dict:
    data = load_prices()
    train, test = data.train_test_split(TRAIN_FRAC)

    grid_params, grid_seconds, grid_n = run_grid_search(train)
    grid_metrics = evaluate_all(grid_params, train, test, train_hard=True)

    gd_rows, rs_rows = [], []
    for seed in seeds:
        gd_params, gd_seconds, gd_evals = run_gradient_descent(seed, train)
        gd_metrics = evaluate_all(gd_params, train, test, train_hard=False)
        gd_metrics.update({"seed": seed, "seconds": gd_seconds, "evals": gd_evals})
        gd_rows.append(gd_metrics)

        rs_params, rs_seconds, rs_evals = run_random_search(seed, train)
        rs_metrics = evaluate_all(rs_params, train, test, train_hard=True)
        rs_metrics.update({"seed": seed, "seconds": rs_seconds, "evals": rs_evals})
        rs_rows.append(rs_metrics)

    print(
        f"Budget accounting: gradient descent = {GRADIENT_STEPS} steps "
        f"({2 * GRADIENT_STEPS} forward+backward evaluation-units); "
        f"random search = {EVAL_UNIT_BUDGET} forward-pass evaluations; "
        f"grid search = {grid_n} forward-pass evaluations "
        f"({GRID_POINTS_PER_DIM} points/dim), run once since it has no seed.\n"
        f"train_sharpe is soft-mode for gradient descent (its actual training "
        f"criterion) and hard-mode for the derivative-free methods (theirs).\n"
    )

    _print_seeded_table("gradient descent (Adam, soft train Sharpe)", gd_rows)
    _print_seeded_table("random search (hard train Sharpe)", rs_rows)

    print("-- grid search (hard train Sharpe, deterministic) --")
    print(
        f"  train={grid_metrics['train_sharpe']:+.3f}  "
        f"test={grid_metrics['test_sharpe']:+.3f}  "
        f"test_hard={grid_metrics['test_hard_sharpe']:+.3f}  "
        f"evals={grid_n}  ({grid_seconds:.2f}s)\n"
    )

    return {
        "gradient_descent": gd_rows,
        "random_search": rs_rows,
        "grid_search": {**grid_metrics, "evals": grid_n, "seconds": grid_seconds},
    }


if __name__ == "__main__":
    main()
