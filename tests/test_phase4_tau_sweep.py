# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for experiments.phase4_tau_sweep.

Same spirit as the other experiment test files: mechanical properties
checked fast against synthetic data and tiny budgets, not a re-run of the
real multi-asset sweep. See docs/ROADMAP.md section 6 for that result.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.phase4_tau_sweep import (
    evaluate_sharpe,
    gradient_snr,
    gradient_snr_components,
    loss_fn,
    run_one,
    train_at_tau,
)
from diffbt.data import synthetic_prices

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def small_data():
    return synthetic_prices(n=120, seed=0)


# --------------------------------------------------------------------------
# loss_fn / evaluate_sharpe are finite and tau actually reaches simulate()
# --------------------------------------------------------------------------
def test_loss_fn_is_finite_across_tau(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    for tau in (1.0, 0.1, 0.01):
        loss = loss_fn(params, small_data.close, small_data.log_returns, tau)
        assert jnp.isfinite(loss)


def test_evaluate_sharpe_hard_mode_ignores_tau(small_data):
    # hard=True substitutes the exact ops, so changing tau must not change
    # the result -- the same invariant Milestone 1.1 established for
    # simulate() itself, just exercised through this file's wrapper.
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    a = evaluate_sharpe(params, small_data.close, small_data.log_returns, tau=1.0, hard=True)
    b = evaluate_sharpe(params, small_data.close, small_data.log_returns, tau=0.001, hard=True)
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_evaluate_sharpe_soft_mode_changes_with_tau(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    a = evaluate_sharpe(params, small_data.close, small_data.log_returns, tau=1.0, hard=False)
    b = evaluate_sharpe(params, small_data.close, small_data.log_returns, tau=0.01, hard=False)
    assert a != b


# --------------------------------------------------------------------------
# Training runs and is reproducible from a seed, for any tau
# --------------------------------------------------------------------------
def test_train_at_tau_reproducible_from_seed(small_data):
    a = train_at_tau(seed=2, train=small_data, tau=0.1, n_steps=10)
    b = train_at_tau(seed=2, train=small_data, tau=0.1, n_steps=10)
    for k in a:
        np.testing.assert_allclose(float(a[k]), float(b[k]))


def test_train_at_tau_returns_finite_params(small_data):
    params = train_at_tau(seed=0, train=small_data, tau=0.05, n_steps=10)
    for v in params.values():
        assert jnp.isfinite(v)


# --------------------------------------------------------------------------
# gradient_snr: finite, non-negative, and reproducible from its key
# --------------------------------------------------------------------------
def test_gradient_snr_is_finite_and_nonnegative(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    snr = gradient_snr(jax.random.PRNGKey(1), params, small_data.close,
                       small_data.log_returns, tau=0.1, n_subsamples=3)
    assert np.isfinite(snr)
    assert snr >= 0.0


def test_gradient_snr_reproducible_from_key(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    a = gradient_snr(jax.random.PRNGKey(5), params, small_data.close,
                     small_data.log_returns, tau=0.1, n_subsamples=3)
    b = gradient_snr(jax.random.PRNGKey(5), params, small_data.close,
                     small_data.log_returns, tau=0.1, n_subsamples=3)
    np.testing.assert_allclose(a, b)


# --------------------------------------------------------------------------
# gradient_snr_components: decomposes the same ratio into mean_norm/std_norm,
# so the sweep can tell a shrinking numerator (vanishing gradients) apart
# from a shrinking denominator (the mechanism SNR was designed to watch).
# --------------------------------------------------------------------------
def test_gradient_snr_components_ratio_matches_gradient_snr(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    components = gradient_snr_components(jax.random.PRNGKey(7), params, small_data.close,
                                         small_data.log_returns, tau=0.1, n_subsamples=3)
    scalar = gradient_snr(jax.random.PRNGKey(7), params, small_data.close,
                          small_data.log_returns, tau=0.1, n_subsamples=3)
    np.testing.assert_allclose(components["snr"], scalar)


def test_gradient_snr_components_are_finite_and_nonnegative(small_data):
    from experiments.phase1_ema import init_params
    params = init_params(jax.random.PRNGKey(0))
    components = gradient_snr_components(jax.random.PRNGKey(1), params, small_data.close,
                                         small_data.log_returns, tau=0.1, n_subsamples=3)
    for key in ("mean_norm", "std_norm", "snr"):
        assert np.isfinite(components[key]), f"{key} is not finite"
        assert components[key] >= 0.0


# --------------------------------------------------------------------------
# run_one produces every field the sweep's reporting depends on, all finite
# --------------------------------------------------------------------------
def test_run_one_returns_all_expected_finite_fields(small_data):
    train, test = small_data.train_test_split(0.7)
    row = run_one("SYNTH", seed=0, tau=0.1, train=train, test=test)

    expected_keys = {
        "symbol", "seed", "tau", "train_hard_sharpe", "train_soft_sharpe",
        "faithfulness_gap", "test_hard_sharpe", "generalization_gap",
        "gradient_snr", "gradient_mean_norm", "gradient_std_norm", "seconds",
    }
    assert expected_keys.issubset(row.keys())
    for k in ("train_hard_sharpe", "train_soft_sharpe", "faithfulness_gap",
             "test_hard_sharpe", "generalization_gap", "gradient_snr",
             "gradient_mean_norm", "gradient_std_norm"):
        assert np.isfinite(row[k]), f"{k} is not finite"
    assert row["faithfulness_gap"] >= 0.0
    assert row["gradient_snr"] >= 0.0
    assert row["gradient_mean_norm"] >= 0.0
    assert row["gradient_std_norm"] >= 0.0


def test_faithfulness_gap_matches_its_own_definition(small_data):
    train, test = small_data.train_test_split(0.7)
    row = run_one("SYNTH", seed=0, tau=0.1, train=train, test=test)
    expected = abs(row["train_hard_sharpe"] - row["train_soft_sharpe"])
    np.testing.assert_allclose(row["faithfulness_gap"], expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
