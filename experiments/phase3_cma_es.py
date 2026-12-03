# free signals: https://194-242-56-10.sslip.io/m/gh
"""Phase 3: CMA-ES baseline via evosax, on the same problem, budget, and
reporting conventions as Milestone 1.4's compare_optimizers.py.

CMA-ES is the closest competitor to gradient descent: derivative-free,
handles the real non-differentiable (hard-mode) objective directly, and is
strong on exactly this kind of low-dimensional problem -- the roadmap's own
expectation is that it wins on the 3-parameter EMA crossover. This reports
whichever way it actually goes, not the expected direction.

Budget accounting matches compare_optimizers.py exactly, so the two tables
are directly comparable: EVAL_UNIT_BUDGET evaluation-units total, gradient
descent spending 2 units per step (forward + backward), CMA-ES spending
population_size units per generation (forward-pass only -- ask/tell needs
no gradient). Population size 8 is close to Hansen's own recommended
default (4 + floor(3 * ln(n)) = 7 for n=3 parameters) and divides the
budget cleanly: 500 // 8 = 62 generations, 496 of 500 units used.

Run directly:  python -m experiments.phase3_cma_es
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
from evosax.algorithms import CMA_ES

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe
from experiments.compare_optimizers import (
    EVAL_UNIT_BUDGET,
    LOG_HL_FAST_RANGE,
    RAW_GAP_RANGE,
    RAW_SCALE_RANGE,
    evaluate_all,
    run_gradient_descent,
)
from experiments.phase1_ema import TRAIN_FRAC, ema_crossover_signal, init_params

POPULATION_SIZE = 8
SEEDS = (0, 1, 2, 3, 4)

# Same box compare_optimizers.py's random search and grid are confined to.
# CMA-ES has no such fence by default -- see the "unbounded" result below,
# and section 5 of docs/ROADMAP.md for why that turned out to matter.
BOUNDS_LO = jnp.array([LOG_HL_FAST_RANGE[0], RAW_GAP_RANGE[0], RAW_SCALE_RANGE[0]])
BOUNDS_HI = jnp.array([LOG_HL_FAST_RANGE[1], RAW_GAP_RANGE[1], RAW_SCALE_RANGE[1]])


def _params_to_array(params: dict) -> jax.Array:
    return jnp.array([params["log_hl_fast"], params["raw_gap"], params["raw_scale"]])


def _array_to_params(arr: jax.Array) -> dict:
    return {"log_hl_fast": arr[0], "raw_gap": arr[1], "raw_scale": arr[2]}


def _hard_negative_sharpe(params: dict, close: jax.Array, log_returns: jax.Array) -> jax.Array:
    """CMA-ES needs no gradient, so -- same call made for random search and
    the grid in compare_optimizers.py -- it optimizes the real hard-mode
    objective directly rather than the soft surrogate gradient descent is
    stuck with."""
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig(hard=True))
    return negative_sharpe(result.net_returns)


# --------------------------------------------------------------------------
# CMA-ES via evosax's ask/tell loop. ``bounded=True`` clips each generation's
# candidates into the same box compare_optimizers.py's random search and
# grid search use, both before scoring and before feeding back to ``tell`` --
# the standard "clip and evaluate" box-constraint repair, simple enough not
# to need a dependency for it.
# --------------------------------------------------------------------------
def run_cma_es(seed: int, train, population_size: int = POPULATION_SIZE,
              eval_budget: int = EVAL_UNIT_BUDGET, bounded: bool = False):
    key = jax.random.PRNGKey(seed)
    init_key, es_key = jax.random.split(key)
    x0 = _params_to_array(init_params(init_key))
    if bounded:
        x0 = jnp.clip(x0, BOUNDS_LO, BOUNDS_HI)

    es = CMA_ES(population_size=population_size, solution=x0)
    es_params = es.default_params
    state = es.init(es_key, x0, es_params)

    n_generations = eval_budget // population_size

    def fitness_fn(arr):
        return _hard_negative_sharpe(_array_to_params(arr), train.close, train.log_returns)

    t0 = time.time()
    for _ in range(n_generations):
        es_key, ask_key, tell_key = jax.random.split(es_key, 3)
        population, state = es.ask(ask_key, state, es_params)
        if bounded:
            population = jnp.clip(population, BOUNDS_LO, BOUNDS_HI)
        fitness = jax.vmap(fitness_fn)(population)
        state, _ = es.tell(tell_key, population, fitness, state, es_params)
    elapsed = time.time() - t0

    best_solution = jnp.clip(state.best_solution, BOUNDS_LO, BOUNDS_HI) if bounded else state.best_solution
    best_params = _array_to_params(best_solution)
    evals_used = n_generations * population_size
    return best_params, elapsed, evals_used


def _n_trades_in_test(params: dict, test) -> int:
    """How many times the resulting hard-mode position actually changed
    during test. Cheap, decisive diagnostic for the degenerate-optimum
    mechanism this file's docstring and docs/ROADMAP.md section 5 describe:
    an astronomical half-life freezes the EMA gap near zero for the whole
    window, so the strategy takes at most a handful of static bets rather
    than genuinely trading a crossover."""
    signal = ema_crossover_signal(test.close, params)
    result = simulate(signal, test.log_returns, BacktestConfig(hard=True))
    return int(jnp.sum(result.turnover > 0))


def main(seeds=SEEDS) -> dict:
    data = load_prices()
    train, test = data.train_test_split(TRAIN_FRAC)

    cma_rows, cma_bounded_rows, gd_rows = [], [], []
    for seed in seeds:
        cma_params, cma_seconds, cma_evals = run_cma_es(seed, train, bounded=False)
        cma_metrics = evaluate_all(cma_params, train, test, train_hard=True)
        cma_metrics.update({
            "seed": seed, "seconds": cma_seconds, "evals": cma_evals,
            "hl_fast": float(jnp.exp(cma_params["log_hl_fast"])),
            "test_trades": _n_trades_in_test(cma_params, test),
        })
        cma_rows.append(cma_metrics)

        cma_b_params, cma_b_seconds, cma_b_evals = run_cma_es(seed, train, bounded=True)
        cma_b_metrics = evaluate_all(cma_b_params, train, test, train_hard=True)
        cma_b_metrics.update({
            "seed": seed, "seconds": cma_b_seconds, "evals": cma_b_evals,
            "hl_fast": float(jnp.exp(cma_b_params["log_hl_fast"])),
            "test_trades": _n_trades_in_test(cma_b_params, test),
        })
        cma_bounded_rows.append(cma_b_metrics)

        gd_params, gd_seconds, gd_evals = run_gradient_descent(seed, train)
        gd_metrics = evaluate_all(gd_params, train, test, train_hard=False)
        gd_metrics.update({
            "seed": seed, "seconds": gd_seconds, "evals": gd_evals,
            "hl_fast": float(jnp.exp(gd_params["log_hl_fast"])),
            "test_trades": _n_trades_in_test(gd_params, test),
        })
        gd_rows.append(gd_metrics)

    print(
        f"Budget accounting: {EVAL_UNIT_BUDGET} evaluation-units each. "
        f"CMA-ES: population_size={POPULATION_SIZE}, "
        f"{EVAL_UNIT_BUDGET // POPULATION_SIZE} generations "
        f"({(EVAL_UNIT_BUDGET // POPULATION_SIZE) * POPULATION_SIZE} units used). "
        f"Gradient descent: {EVAL_UNIT_BUDGET // 2} steps "
        f"(forward+backward, {EVAL_UNIT_BUDGET} units).\n"
        f"All three optimize hard-mode train Sharpe directly except gradient "
        f"descent, which can only follow the soft surrogate. 'bounded' "
        f"confines log_hl_fast/raw_gap/raw_scale to the same box "
        f"compare_optimizers.py's random search and grid already use.\n"
    )

    def _print_table(name, rows):
        print(f"-- {name} --")
        for r in rows:
            print(
                f"  seed={r['seed']}  train={r['train_sharpe']:+.3f}  "
                f"test={r['test_sharpe']:+.3f}  test_hard={r['test_hard_sharpe']:+.3f}  "
                f"hl_fast={r['hl_fast']:9.1f}  test_trades={r['test_trades']:<3}"
                f"evals={r['evals']}  ({r['seconds']:.2f}s)"
            )
        test_hard_vals = [r["test_hard_sharpe"] for r in rows]
        print(f"  spread: test_hard [{min(test_hard_vals):+.3f}, {max(test_hard_vals):+.3f}]\n")

    _print_table("CMA-ES, UNBOUNDED (evosax, hard train Sharpe)", cma_rows)
    _print_table("CMA-ES, bounded to compare_optimizers.py's box", cma_bounded_rows)
    _print_table("gradient descent (Adam, soft train Sharpe)", gd_rows)

    return {
        "cma_es_unbounded": cma_rows,
        "cma_es_bounded": cma_bounded_rows,
        "gradient_descent": gd_rows,
    }


if __name__ == "__main__":
    main()
