# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for experiments.compare_optimizers.

Like test_phase1_ema.py, these check mechanical properties -- budget parity
actually holds by construction, each method is reproducible (or, for the
grid, deterministic) from a seed, and evaluation counts match what the
budget accounting in the module docstring claims. They use synthetic data
and tiny budgets to stay fast; the real comparison table (real BTC series,
full budget) is produced by running the script directly, not by pytest --
see docs/ROADMAP.md's Milestone 1.4 section for that result.

Run from the project root:  pytest tests/ -q
"""

import jax.numpy as jnp
import numpy as np
import pytest

from diffbt.data import synthetic_prices
from experiments.compare_optimizers import (
    EVAL_UNIT_BUDGET,
    GRADIENT_STEPS,
    evaluate_all,
    run_gradient_descent,
    run_grid_search,
    run_random_search,
)


@pytest.fixture
def train_test():
    data = synthetic_prices(n=120, seed=0)
    return data.train_test_split(0.7)


# --------------------------------------------------------------------------
# The budget accounting the module docstring claims must actually hold.
# --------------------------------------------------------------------------
def test_derivative_free_budget_is_double_the_gradient_step_count():
    assert EVAL_UNIT_BUDGET == 2 * GRADIENT_STEPS


def test_gradient_descent_reports_evals_as_two_per_step(train_test):
    train, _ = train_test
    _, _, evals = run_gradient_descent(seed=0, train=train, n_steps=5)
    assert evals == 10


def test_random_search_evals_matches_requested_count(train_test):
    train, _ = train_test
    _, _, evals = run_random_search(seed=0, train=train, n_evals=17)
    assert evals == 17


def test_grid_search_evals_is_n_per_dim_cubed(train_test):
    train, _ = train_test
    _, _, evals = run_grid_search(train, n_per_dim=4)
    assert evals == 4 ** 3


# --------------------------------------------------------------------------
# Reproducibility (seeded methods) / determinism (the grid)
# --------------------------------------------------------------------------
def test_gradient_descent_reproducible_from_seed(train_test):
    train, _ = train_test
    params_a, _, _ = run_gradient_descent(seed=3, train=train, n_steps=5)
    params_b, _, _ = run_gradient_descent(seed=3, train=train, n_steps=5)
    for k in params_a:
        np.testing.assert_allclose(float(params_a[k]), float(params_b[k]))


def test_random_search_reproducible_from_seed(train_test):
    train, _ = train_test
    params_a, _, _ = run_random_search(seed=3, train=train, n_evals=20)
    params_b, _, _ = run_random_search(seed=3, train=train, n_evals=20)
    for k in params_a:
        np.testing.assert_allclose(float(params_a[k]), float(params_b[k]))


def test_grid_search_is_deterministic(train_test):
    train, _ = train_test
    params_a, _, _ = run_grid_search(train, n_per_dim=4)
    params_b, _, _ = run_grid_search(train, n_per_dim=4)
    for k in params_a:
        np.testing.assert_allclose(float(params_a[k]), float(params_b[k]))


# --------------------------------------------------------------------------
# evaluate_all's train_hard flag actually switches which mode is reported
# --------------------------------------------------------------------------
def test_evaluate_all_train_hard_flag_changes_train_sharpe(train_test):
    train, test = train_test
    params = {
        "log_hl_fast": jnp.array(2.0),
        "raw_gap": jnp.array(0.5),
        "raw_scale": jnp.array(0.3),
    }
    soft = evaluate_all(params, train, test, train_hard=False)
    hard = evaluate_all(params, train, test, train_hard=True)
    # Same params, same train split, different mode -- no reason these
    # should coincide exactly, and if they do it's a sign train_hard is
    # being ignored rather than genuinely switching modes.
    assert soft["train_sharpe"] != hard["train_sharpe"]
    # test metrics don't depend on train_hard at all
    assert soft["test_sharpe"] == hard["test_sharpe"]
    assert soft["test_hard_sharpe"] == hard["test_hard_sharpe"]


def test_all_methods_produce_finite_metrics(train_test):
    train, test = train_test
    gd_params, _, _ = run_gradient_descent(seed=0, train=train, n_steps=5)
    rs_params, _, _ = run_random_search(seed=0, train=train, n_evals=20)
    grid_params, _, _ = run_grid_search(train, n_per_dim=4)

    for params, train_hard in ((gd_params, False), (rs_params, True), (grid_params, True)):
        metrics = evaluate_all(params, train, test, train_hard=train_hard)
        for v in metrics.values():
            assert np.isfinite(v)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
