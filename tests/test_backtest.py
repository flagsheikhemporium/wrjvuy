"""Tests for diffbt.backtest.

Milestone 1.1 acceptance criteria, straight from the roadmap: zero-signal
flatness, buy-and-hold-minus-entry-cost, an exact hand-computed toy case,
the no-look-ahead timing convention, gradient flow through the scan, cost
monotonicity, and soft-to-hard convergence as tau -> 0.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffbt.backtest import (
    BacktestConfig,
    simulate,
    PortfolioBacktestConfig,
    simulate_portfolio,
)

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------
# Zero signal -> completely flat
# --------------------------------------------------------------------------
def test_zero_signal_is_flat():
    T = 10
    signals = jnp.zeros(T)
    returns = jnp.full((T,), 0.01)  # nonzero, so a flat result isn't a fluke
    result = simulate(signals, returns, BacktestConfig())

    np.testing.assert_allclose(result.positions, 0.0, atol=1e-4)
    np.testing.assert_allclose(result.turnover, 0.0, atol=1e-4)
    np.testing.assert_allclose(result.net_returns, 0.0, atol=1e-4)
    np.testing.assert_allclose(result.equity, 1.0, atol=1e-3)


# --------------------------------------------------------------------------
# Constant positive signal -> buy-and-hold minus one entry cost
# --------------------------------------------------------------------------
def test_constant_signal_buy_and_hold_minus_entry_cost():
    T = 20
    signals = jnp.full((T,), 5.0)
    returns = jnp.concatenate([jnp.zeros(1), jnp.full((T - 1,), 0.01)])
    cost_bps = 10.0

    hard_cfg = BacktestConfig(cost_bps=cost_bps, hard=True)
    hard_result = simulate(signals, returns, hard_cfg)

    cost_rate = cost_bps * 1e-4
    expected_final_log_equity = jnp.sum(returns) - cost_rate
    np.testing.assert_allclose(
        jnp.log(hard_result.equity[-1]), expected_final_log_equity, atol=1e-8
    )

    # Soft mode with a tight tau should land close to the hard reference.
    # tau must be small relative to smooth_clip's O(tau) boundary residual
    # (softplus(0) = log(2), so the clip never quite reaches the exact
    # bound); tau=1e-4 keeps that residual well under this test's tolerance.
    soft_cfg = BacktestConfig(tau=1e-4, cost_bps=cost_bps)
    soft_result = simulate(signals, returns, soft_cfg)
    np.testing.assert_allclose(
        soft_result.equity[-1], hard_result.equity[-1], atol=1e-3
    )


# --------------------------------------------------------------------------
# Hand-computed 5-bar toy case (hard mode, exact arithmetic)
# --------------------------------------------------------------------------
def test_five_bar_toy_case_matches_hand_computation():
    signals = jnp.array([1.0, 1.0, -1.0, -1.0, 1.0])
    returns = jnp.array([0.0, 0.02, -0.01, 0.03, 0.01])
    cfg = BacktestConfig(cost_bps=100.0, hard=True)  # 1% for a visible effect

    result = simulate(signals, returns, cfg)

    expected_positions = jnp.array([1.0, 1.0, -1.0, -1.0, 1.0])
    expected_turnover = jnp.array([1.0, 0.0, 2.0, 0.0, 2.0])
    expected_net_returns = jnp.array([-0.01, 0.02, -0.03, -0.03, -0.03])
    expected_equity = jnp.exp(jnp.cumsum(expected_net_returns))

    np.testing.assert_allclose(result.positions, expected_positions, atol=1e-10)
    np.testing.assert_allclose(result.turnover, expected_turnover, atol=1e-10)
    np.testing.assert_allclose(result.net_returns, expected_net_returns, atol=1e-10)
    np.testing.assert_allclose(result.equity, expected_equity, atol=1e-10)


# --------------------------------------------------------------------------
# No-look-ahead: shifting returns forward by one bar must change the result
# --------------------------------------------------------------------------
def test_no_lookahead_shifting_returns_changes_result():
    T = 10
    signals = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    returns = jnp.linspace(-0.02, 0.02, T)
    cfg = BacktestConfig(hard=True)

    result = simulate(signals, returns, cfg)
    shifted_returns = jnp.concatenate([jnp.zeros(1), returns[:-1]])
    result_shifted = simulate(signals, shifted_returns, cfg)

    assert not jnp.allclose(result.net_returns, result_shifted.net_returns)


# --------------------------------------------------------------------------
# Gradients reach the signal vector
# --------------------------------------------------------------------------
def test_gradient_flows_to_signals():
    T = 30
    signals = jnp.sin(jnp.linspace(0.0, 4 * jnp.pi, T))
    returns = jnp.cos(jnp.linspace(0.0, 4 * jnp.pi, T)) * 0.01
    cfg = BacktestConfig()

    def terminal_equity(sig):
        return simulate(sig, returns, cfg).equity[-1]

    grad = jax.grad(terminal_equity)(signals)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(jnp.abs(grad) > 0.0)


# --------------------------------------------------------------------------
# Raising cost_bps monotonically decreases terminal equity while trading
# --------------------------------------------------------------------------
def test_higher_cost_decreases_equity_when_trading():
    T = 20
    signals = jnp.sin(jnp.linspace(0.1, 6 * jnp.pi + 0.1, T))
    returns = jnp.full((T,), 0.005)

    equities = []
    for cost_bps in (0.0, 5.0, 10.0, 20.0, 50.0):
        cfg = BacktestConfig(cost_bps=cost_bps, hard=True)
        equities.append(float(simulate(signals, returns, cfg).equity[-1]))

    for higher_cost_equity, lower_cost_equity in zip(equities[1:], equities[:-1]):
        assert higher_cost_equity < lower_cost_equity


# --------------------------------------------------------------------------
# Soft output converges to hard output as tau -> 0
# --------------------------------------------------------------------------
def test_soft_converges_to_hard_as_tau_shrinks():
    # Values are hand-picked well away from zero: soft_sign's convergence to
    # hard sign is pointwise, not uniform, so a signal landing near an exact
    # zero crossing (e.g. sampling sin() at a multiple of pi) would make the
    # gap shrink arbitrarily slowly right at that bar for reasons unrelated
    # to whether the relaxation is behaving correctly elsewhere.
    signals = jnp.array([1.5, 1.8, -0.9, -1.6, 1.2, -1.9, 0.8, 1.7, -1.3,
                         1.9, -0.7, 1.4, -1.8, 1.1, -1.5])
    T = signals.shape[0]
    returns = jnp.linspace(-0.01, 0.02, T)

    hard_result = simulate(signals, returns, BacktestConfig(hard=True))

    gaps = []
    for tau in (1.0, 0.1, 0.01, 1e-3):
        soft_result = simulate(signals, returns, BacktestConfig(tau=tau))
        gaps.append(float(jnp.max(jnp.abs(soft_result.equity - hard_result.equity))))

    for looser_gap, tighter_gap in zip(gaps, gaps[1:]):
        assert tighter_gap < looser_gap
    assert gaps[-1] < 1e-2


# --------------------------------------------------------------------------
# jax.jit(simulate) compiles and runs on the full cached series
# --------------------------------------------------------------------------
def test_jit_compiles_and_runs_on_full_series():
    from diffbt.data import load_prices

    data = load_prices()
    cfg = BacktestConfig()

    jitted = jax.jit(simulate)
    result = jitted(data.log_returns, data.log_returns, cfg)

    assert result.equity.shape == data.log_returns.shape
    assert jnp.all(jnp.isfinite(result.equity))


# ==========================================================================
# Phase 2: simulate_portfolio
# ==========================================================================

# --------------------------------------------------------------------------
# Equal scores -> uniform allocation, not "no position". This is the
# opposite of simulate()'s zero-signal behavior and is worth locking down
# explicitly so nobody carries the scalar-case intuition over by mistake.
# --------------------------------------------------------------------------
def test_equal_scores_give_uniform_allocation_not_flat():
    T, N = 5, 4
    signals = jnp.zeros((T, N))
    returns = jnp.full((T, N), 0.01)

    result = simulate_portfolio(signals, returns, PortfolioBacktestConfig())

    np.testing.assert_allclose(result.weights, 1.0 / N, atol=1e-4)
    # Uniform from bar 0 onward -> no turnover after the initial allocation.
    np.testing.assert_allclose(result.turnover[1:], 0.0, atol=1e-4)


# --------------------------------------------------------------------------
# Both allocators produce rows that sum to 1 -- the simplex constraint that
# makes max_leverage unnecessary here, unlike the scalar BacktestConfig.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("allocator", ["sparsemax", "softmax"])
def test_weights_sum_to_one_each_bar(allocator):
    T, N = 8, 5
    key = jax.random.PRNGKey(0)
    signals = jax.random.normal(key, (T, N))
    returns = jnp.zeros((T, N))

    result = simulate_portfolio(signals, returns, PortfolioBacktestConfig(allocator=allocator))
    row_sums = jnp.sum(result.weights, axis=-1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


# --------------------------------------------------------------------------
# The economically meaningful difference between the two allocators:
# sparsemax can hold exact zeros, softmax never does. This is the concrete
# version of the roadmap's claim that this choice "changes the economics".
# --------------------------------------------------------------------------
def test_sparsemax_allocator_produces_exact_zeros():
    signals = jnp.array([[5.0, -2.0, -3.0, -4.0]])
    returns = jnp.zeros((1, 4))
    result = simulate_portfolio(signals, returns, PortfolioBacktestConfig(allocator="sparsemax"))
    assert jnp.sum(result.weights[0] == 0.0) >= 1


def test_softmax_allocator_never_produces_exact_zeros():
    signals = jnp.array([[5.0, -2.0, -3.0, -4.0]])
    returns = jnp.zeros((1, 4))
    result = simulate_portfolio(signals, returns, PortfolioBacktestConfig(allocator="softmax", tau=1.0))
    assert jnp.all(result.weights[0] > 0.0)


def test_unknown_allocator_raises():
    signals = jnp.zeros((3, 2))
    returns = jnp.zeros((3, 2))
    with pytest.raises(ValueError):
        simulate_portfolio(signals, returns, PortfolioBacktestConfig(allocator="nope"))


# --------------------------------------------------------------------------
# Hand-computed 3-bar, 2-asset toy case (sparsemax, hard-decisive scores so
# the allocation itself is exact; only smooth_abs's turnover carries the
# same eps residual documented for the scalar case in Milestone 1.1)
# --------------------------------------------------------------------------
def test_three_bar_two_asset_toy_case_matches_hand_computation():
    signals = jnp.array([[5.0, -5.0], [-5.0, 5.0], [1.0, 1.0]])
    returns = jnp.array([[0.0, 0.0], [0.02, -0.01], [0.03, 0.01]])
    cfg = PortfolioBacktestConfig(cost_bps=100.0, allocator="sparsemax")

    result = simulate_portfolio(signals, returns, cfg)

    expected_weights = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    expected_turnover = jnp.array([1.0, 2.0, 1.0])
    expected_net_returns = jnp.array([-0.01, 0.0, 0.0])
    expected_equity = jnp.exp(jnp.cumsum(expected_net_returns))

    np.testing.assert_allclose(result.weights, expected_weights, atol=1e-8)
    np.testing.assert_allclose(result.turnover, expected_turnover, atol=1e-3)
    np.testing.assert_allclose(result.net_returns, expected_net_returns, atol=1e-3)
    np.testing.assert_allclose(result.equity, expected_equity, atol=1e-3)


# --------------------------------------------------------------------------
# No-look-ahead, same pattern as the scalar case
# --------------------------------------------------------------------------
def test_portfolio_no_lookahead_shifting_returns_changes_result():
    T, N = 10, 3
    key = jax.random.PRNGKey(1)
    signals = jax.random.normal(key, (T, N))
    returns = jnp.linspace(-0.02, 0.02, T * N).reshape(T, N)

    result = simulate_portfolio(signals, returns, PortfolioBacktestConfig())
    shifted_returns = jnp.concatenate([jnp.zeros((1, N)), returns[:-1]], axis=0)
    result_shifted = simulate_portfolio(signals, shifted_returns, PortfolioBacktestConfig())

    assert not jnp.allclose(result.net_returns, result_shifted.net_returns)


# --------------------------------------------------------------------------
# Gradients reach the full (T, N) signal array
# --------------------------------------------------------------------------
@pytest.mark.parametrize("allocator", ["sparsemax", "softmax"])
def test_portfolio_gradient_flows_to_signals(allocator):
    T, N = 12, 4
    key = jax.random.PRNGKey(2)
    signals = jax.random.normal(key, (T, N)) * 2.0
    returns = jax.random.normal(jax.random.PRNGKey(3), (T, N)) * 0.01
    cfg = PortfolioBacktestConfig(allocator=allocator)

    def terminal_equity(sig):
        return simulate_portfolio(sig, returns, cfg).equity[-1]

    grad = jax.grad(terminal_equity)(signals)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(jnp.abs(grad) > 0.0)


# --------------------------------------------------------------------------
# Higher cost_bps decreases terminal equity while the portfolio is trading
# --------------------------------------------------------------------------
def test_portfolio_higher_cost_decreases_equity_when_trading():
    T, N = 10, 3
    key = jax.random.PRNGKey(4)
    signals = jax.random.normal(key, (T, N))  # different winner most bars
    returns = jnp.full((T, N), 0.005)

    equities = []
    for cost_bps in (0.0, 5.0, 10.0, 20.0, 50.0):
        cfg = PortfolioBacktestConfig(cost_bps=cost_bps)
        equities.append(float(simulate_portfolio(signals, returns, cfg).equity[-1]))

    for higher_cost_equity, lower_cost_equity in zip(equities[1:], equities[:-1]):
        assert higher_cost_equity < lower_cost_equity


# --------------------------------------------------------------------------
# jax.jit(simulate_portfolio) compiles and runs
# --------------------------------------------------------------------------
def test_portfolio_jit_compiles_and_runs():
    T, N = 50, 4
    key = jax.random.PRNGKey(5)
    signals = jax.random.normal(key, (T, N))
    returns = jax.random.normal(jax.random.PRNGKey(6), (T, N)) * 0.01
    cfg = PortfolioBacktestConfig()

    jitted = jax.jit(simulate_portfolio)
    result = jitted(signals, returns, cfg)

    assert result.weights.shape == (T, N)
    assert result.equity.shape == (T,)
    assert jnp.all(jnp.isfinite(result.equity))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
