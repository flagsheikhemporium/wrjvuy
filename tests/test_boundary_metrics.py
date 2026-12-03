# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the Phase-4 mechanism instrumentation.

These exist because the boundary metrics are about to be used as evidence
for or against a causal claim, and a measurement used that way has to be
checked against something other than itself. Every test here either pins a
value to closed-form mathematics, or pins one implementation against an
independent second one -- autodiff against hand algebra, the standalone
position map against the one inside the backtest scan.

The failure this file is guarding against is specific: a plausible-looking
diagnostic that is quietly wrong produces a plausible-looking mechanism
story, and nothing downstream would catch it.

Run from the project root:  pytest tests/test_boundary_metrics.py -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffbt.backtest import BacktestConfig, simulate
from diffbt.relaxations import smooth_clip, soft_sign
from experiments.phase1_ema import ema_crossover_signal, init_params
from experiments.phase4_tau_sweep import (
    _boundary_stats,
    boundary_occupancy_components,
    boundary_occupancy_full_series,
    position_map,
)
from diffbt.data import synthetic_prices

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def small_data():
    return synthetic_prices(n=120, seed=0)


@pytest.fixture
def params():
    return init_params(jax.random.PRNGKey(0))


# --------------------------------------------------------------------------
# position_map must be the map the backtest actually applies.
#
# The diagnostic differentiates position_map; the experiment differentiates
# the scan. If those two ever diverge, every mechanism number would describe
# a function the experiment does not use, while still looking self-consistent.
# --------------------------------------------------------------------------
def test_position_map_matches_simulate_soft_positions(small_data):
    signal = jnp.linspace(-0.05, 0.05, 40)
    log_returns = jnp.zeros_like(signal)
    for tau in (1.0, 0.1, 0.01, 0.001):
        from_scan = simulate(signal, log_returns, BacktestConfig(tau=tau)).positions
        from_map = position_map(signal, tau)
        np.testing.assert_allclose(from_scan, from_map, rtol=1e-12, atol=1e-14)


# --------------------------------------------------------------------------
# sech^2 identity and its limits
# --------------------------------------------------------------------------
def test_mean_sech2_matches_closed_form_sech_squared():
    # 1 - tanh(u)^2 == 1/cosh(u)^2 exactly. Checked on a range where cosh
    # does not overflow, which is precisely why the implementation uses the
    # tanh form for the range where it would.
    signal = jnp.linspace(-0.5, 0.5, 101)
    tau = 0.1
    stats = _boundary_stats(signal, tau)
    expected = float(jnp.mean(1.0 / jnp.cosh(signal / tau) ** 2))
    np.testing.assert_allclose(stats["mean_sech2"], expected, rtol=1e-12)


def test_sech2_is_one_at_the_boundary_and_zero_far_from_it():
    # At the decision boundary the relaxation has its maximum slope factor;
    # far outside it the factor vanishes. Both limits, checked directly.
    at_boundary = _boundary_stats(jnp.zeros(10), tau=0.1)
    np.testing.assert_allclose(at_boundary["mean_sech2"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(at_boundary["near_boundary_frac"], 1.0)

    far = _boundary_stats(jnp.full((10,), 5.0), tau=0.001)
    assert far["mean_sech2"] < 1e-12
    np.testing.assert_allclose(far["near_boundary_frac"], 0.0)


def test_mean_sech2_decreases_as_tau_shrinks_for_a_fixed_signal():
    # The signal does not depend on tau, so shrinking tau can only move
    # signal mass OUT of the boundary region. Monotone by construction; if
    # this ever fails, the metric is not measuring what it claims.
    signal = jnp.linspace(-0.1, 0.1, 201)
    values = [_boundary_stats(signal, tau)["mean_sech2"]
              for tau in (1.0, 0.1, 0.01, 0.001)]
    assert values == sorted(values, reverse=True)


def test_near_boundary_frac_counts_exactly_the_threshold_it_claims():
    signal = jnp.array([-0.2, -0.05, 0.0, 0.05, 0.2])
    stats = _boundary_stats(signal, tau=0.1)
    # |signal| < 0.1 holds for -0.05, 0.0, 0.05 -> 3 of 5
    np.testing.assert_allclose(stats["near_boundary_frac"], 3 / 5)


# --------------------------------------------------------------------------
# The full local slope: autodiff vs. hand algebra.
#
# This is the test that matters most. mean_abs_slope is computed by
# differentiating the composite map; the chain rule says it should equal
# clip'(tanh(s/tau)) * (1/tau) * sech^2(s/tau). Deriving that product by
# hand and checking it against autodiff catches an error in either one.
# --------------------------------------------------------------------------
def test_autodiff_slope_equals_analytic_chain_rule():
    signal = jnp.linspace(-0.05, 0.05, 61)
    for tau in (1.0, 0.1, 0.01, 0.001):
        by_autodiff = jax.vmap(jax.grad(lambda x: position_map(x, tau)))(signal)

        sech2 = 1.0 - jnp.tanh(signal / tau) ** 2
        clip_deriv = jax.vmap(jax.grad(lambda y: smooth_clip(y, -1.0, 1.0, tau)))(
            jnp.tanh(signal / tau)
        )
        analytic = clip_deriv * (1.0 / tau) * sech2

        np.testing.assert_allclose(by_autodiff, analytic, rtol=1e-9, atol=1e-12)


def test_slope_amplification_carries_the_one_over_tau_prefactor():
    # The O(1/tau) hypothesis is a claim about slope, and slope has the
    # 1/tau factor. mean_sech2 alone does not. Pinning the relationship
    # keeps the two from being confused downstream.
    signal = jnp.linspace(-0.02, 0.02, 51)
    for tau in (0.1, 0.01):
        stats = _boundary_stats(signal, tau)
        np.testing.assert_allclose(
            stats["slope_amplification"], stats["mean_sech2"] / tau, rtol=1e-12
        )


def test_slope_amplification_is_one_over_tau_when_signal_is_far_inside_boundary():
    # The regime this project's tau sweep actually sits in: |signal| << tau,
    # so sech^2 ~ 1 and the amplification is essentially 1/tau with no
    # dependence on the signal distribution at all.
    signal = jnp.full((50,), 1e-6)
    for tau in (0.1, 0.01, 0.001):
        stats = _boundary_stats(signal, tau)
        np.testing.assert_allclose(stats["slope_amplification"], 1.0 / tau, rtol=1e-6)


# --------------------------------------------------------------------------
# Finiteness across the extremes the sweep actually visits
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tau", [1.0, 0.1, 0.01, 0.001, 1e-5])
def test_all_metrics_finite_across_extreme_tau(tau, params, small_data):
    signal = ema_crossover_signal(small_data.close, params)
    stats = _boundary_stats(signal, tau)
    for k, v in stats.items():
        assert np.isfinite(v), f"{k} is not finite at tau={tau}"


def test_metrics_stay_finite_when_signal_is_identically_zero():
    # A degenerate but reachable input: a collapsed signal. sech^2 -> 1 and
    # median|signal| -> 0, so tau_over_signal_median must not divide by zero.
    stats = _boundary_stats(jnp.zeros(20), tau=0.01)
    np.testing.assert_allclose(stats["mean_sech2"], 1.0)
    assert stats["tau_over_signal_median"] == float("inf")
    assert np.isfinite(stats["mean_abs_slope"])


# --------------------------------------------------------------------------
# Regime diagnostics behave as claimed
# --------------------------------------------------------------------------
def test_tau_over_signal_median_is_the_dimensionless_ratio_it_claims():
    signal = jnp.array([-0.002, -0.001, 0.001, 0.002])   # median |signal| = 0.0015
    stats = _boundary_stats(signal, tau=0.15)
    np.testing.assert_allclose(stats["tau_over_signal_median"], 0.15 / 0.0015, rtol=1e-9)


def test_signal_scale_metrics_do_not_depend_on_tau(params, small_data):
    # The EMA crossover is computed before the relaxation is applied, so the
    # signal scale is a property of the data and parameters only. This is
    # what licenses using it as the denominator of a regime diagnostic.
    signal = ema_crossover_signal(small_data.close, params)
    a = _boundary_stats(signal, tau=1.0)
    b = _boundary_stats(signal, tau=0.001)
    np.testing.assert_allclose(a["signal_abs_median"], b["signal_abs_median"], rtol=1e-12)
    np.testing.assert_allclose(a["signal_abs_max"], b["signal_abs_max"], rtol=1e-12)


def test_position_scale_grows_as_one_over_tau_in_the_affine_regime(params, small_data):
    # With |signal| << tau the map is effectively affine, so halving tau
    # roughly doubles the position taken. This is the fact that makes
    # Sharpe's scale-invariance relevant to the mechanism question.
    signal = ema_crossover_signal(small_data.close, params)
    big = _boundary_stats(signal, tau=0.1)["mean_abs_position"]
    small = _boundary_stats(signal, tau=0.01)["mean_abs_position"]
    assert small > 5 * big, f"expected ~10x, got {small / big:.2f}x"


# --------------------------------------------------------------------------
# Integration: callable on the exact data representation Phase 4 uses, and
# the window-resampled form agrees with the deterministic full-series form
# when the window is the whole series.
# --------------------------------------------------------------------------
def test_boundary_occupancy_components_runs_on_phase4_data_shape(params, small_data):
    train, _ = small_data.train_test_split(0.7)
    out = boundary_occupancy_components(
        jax.random.PRNGKey(3), params, train.close, train.log_returns,
        tau=0.01, n_subsamples=3,
    )
    for key in ("mean_sech2", "near_boundary_frac", "slope_amplification",
                "mean_clip_deriv", "mean_abs_slope", "mean_abs_position",
                "mean_abs_dposition", "frac_turnover_below_cost_eps",
                "signal_abs_median", "signal_abs_max", "tau_over_signal_median"):
        assert key in out, f"missing {key}"
        assert np.isfinite(out[key]), f"{key} is not finite"


def test_resampled_and_full_series_agree_at_window_frac_one(params, small_data):
    train, _ = small_data.train_test_split(0.7)
    resampled = boundary_occupancy_components(
        jax.random.PRNGKey(11), params, train.close, train.log_returns,
        tau=0.01, n_subsamples=2, window_frac=1.0,
    )
    full = boundary_occupancy_full_series(params, train.close, tau=0.01)
    for key in ("mean_sech2", "near_boundary_frac", "mean_abs_slope"):
        np.testing.assert_allclose(resampled[key], full[key], rtol=1e-10,
                                   err_msg=f"{key} differs")


def test_boundary_occupancy_components_reproducible_from_key(params, small_data):
    train, _ = small_data.train_test_split(0.7)
    kwargs = dict(tau=0.02, n_subsamples=3)
    a = boundary_occupancy_components(jax.random.PRNGKey(9), params, train.close,
                                      train.log_returns, **kwargs)
    b = boundary_occupancy_components(jax.random.PRNGKey(9), params, train.close,
                                      train.log_returns, **kwargs)
    for key in a:
        np.testing.assert_allclose(a[key], b[key], err_msg=f"{key} not reproducible")


def test_full_series_form_is_deterministic_and_key_free(params, small_data):
    a = boundary_occupancy_full_series(params, small_data.close, tau=0.05)
    b = boundary_occupancy_full_series(params, small_data.close, tau=0.05)
    assert a == b


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
