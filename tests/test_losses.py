"""Tests for diffbt.losses.

Milestone 1.2 acceptance criteria from the roadmap: known-value cases
against hand-computed numbers, gradient finiteness on all four metrics,
degenerate inputs, and tau -> 0 convergence for max_drawdown.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffbt.losses import (
    sharpe,
    sortino,
    max_drawdown,
    calmar,
    total_log_return,
    negative_sharpe,
)

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------
# Known-value cases (independent numpy computation as ground truth)
# --------------------------------------------------------------------------
def test_sharpe_matches_hand_computation():
    r = jnp.array([0.01, 0.02, -0.01, 0.03, -0.02])
    mu, sigma = float(np.mean(r)), float(np.std(r))
    expected = mu / (sigma + 1e-8) * np.sqrt(365)
    np.testing.assert_allclose(float(sharpe(r)), expected, rtol=1e-6)


def test_sortino_matches_hand_computation():
    r = jnp.array([0.01, 0.02, -0.01, 0.03, -0.02])
    mu = float(np.mean(r))
    downside = np.minimum(np.asarray(r), 0.0)
    downside_std = float(np.sqrt(np.mean(downside * downside)))
    expected = mu / (downside_std + 1e-8) * np.sqrt(365)
    np.testing.assert_allclose(float(sortino(r)), expected, rtol=1e-6)


def test_total_log_return_is_the_sum():
    r = jnp.array([0.01, 0.02, -0.01, 0.03, -0.02])
    np.testing.assert_allclose(float(total_log_return(r)), float(jnp.sum(r)))


def test_negative_sharpe_is_negated_sharpe():
    r = jnp.array([0.01, 0.02, -0.01, 0.03, -0.02])
    np.testing.assert_allclose(float(negative_sharpe(r)), -float(sharpe(r)))


def test_max_drawdown_matches_hand_computation():
    # equity path 1.0 -> 1.2 -> 0.9 -> 1.3 -> 0.7: worst drop is the final
    # leg, from the 1.3 peak down to 0.7, a 1 - 0.7/1.3 = 0.4615... drawdown.
    equity_target = jnp.array([1.0, 1.2, 0.9, 1.3, 0.7])
    log_eq = jnp.log(equity_target)
    returns = jnp.concatenate([jnp.zeros(1), jnp.diff(log_eq)])

    hard_running_max = jax.lax.cummax(equity_target)
    hard_drawdowns = 1.0 - equity_target / hard_running_max
    expected = float(jnp.max(hard_drawdowns))

    mdd = float(max_drawdown(returns, tau=1e-3))
    np.testing.assert_allclose(mdd, expected, atol=1e-3)


# --------------------------------------------------------------------------
# Gradient finiteness on all four metrics
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fn", [sharpe, sortino, max_drawdown, calmar])
def test_gradient_is_finite(fn):
    r = jnp.array([0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.03])
    grad = jax.grad(lambda x: fn(x))(r)
    assert jnp.all(jnp.isfinite(grad))


# --------------------------------------------------------------------------
# Degenerate inputs stay finite
# --------------------------------------------------------------------------
@pytest.mark.parametrize("returns", [
    jnp.zeros(10),
    jnp.array([0.02]),
    jnp.full((10,), 0.01),
])
@pytest.mark.parametrize("fn", [sharpe, sortino, max_drawdown, calmar, total_log_return])
def test_degenerate_inputs_stay_finite(fn, returns):
    assert jnp.isfinite(fn(returns))


# --------------------------------------------------------------------------
# max_drawdown converges to the hard drawdown as tau -> 0
# --------------------------------------------------------------------------
def test_max_drawdown_converges_as_tau_shrinks():
    equity_target = jnp.array([1.0, 1.2, 0.9, 1.3, 0.7, 0.8, 1.1])
    log_eq = jnp.log(equity_target)
    returns = jnp.concatenate([jnp.zeros(1), jnp.diff(log_eq)])

    hard_running_max = jax.lax.cummax(equity_target)
    hard_mdd = float(jnp.max(1.0 - equity_target / hard_running_max))

    gaps = []
    for tau in (0.5, 0.05, 0.005, 5e-4):
        gaps.append(abs(float(max_drawdown(returns, tau=tau)) - hard_mdd))

    for looser_gap, tighter_gap in zip(gaps, gaps[1:]):
        assert tighter_gap < looser_gap
    assert gaps[-1] < 1e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
