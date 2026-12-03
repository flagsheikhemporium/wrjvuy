# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for experiments.phase2_portfolio.

Same spirit as test_phase1_ema.py: mechanical properties a training script
needs to be trustworthy (reproducibility, gradients reaching every
parameter), checked fast against synthetic data. They do not re-run the
real 5-seed experiment against the real BTC/ETH/SOL series -- see
docs/ROADMAP.md's Phase 2 section for that honest result: 5/5 seeds beat
their own random init, but both train and test Sharpe are dominated by the
same bull-train/bear-test regime shift found in Phase 1, now hitting all
three assets simultaneously since they move together in this window, and
the sparsemax dead zone was empirically reached in ~35% of training bars.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.phase2_portfolio import (
    init_params,
    portfolio_signal,
    loss_fn,
    evaluate,
)
from diffbt.data import MultiPriceData, synthetic_prices

jax.config.update("jax_enable_x64", True)


def _synthetic_multi(n=200, n_assets=3, seed=0) -> MultiPriceData:
    """N independent synthetic series stacked into a MultiPriceData, built
    directly rather than through load_prices_multi -- no network, and no
    need to exercise the date-alignment logic tested separately in
    tests/test_data.py."""
    series = [synthetic_prices(n=n, seed=seed + i) for i in range(n_assets)]
    close = jnp.stack([s.close for s in series], axis=1)
    zero_row = jnp.zeros((1, n_assets))
    log_returns = jnp.concatenate([zero_row, jnp.diff(jnp.log(close), axis=0)])
    return MultiPriceData(close, log_returns, series[0].dates,
                          [f"SYNTH{i}" for i in range(n_assets)])


# --------------------------------------------------------------------------
# Reproducibility: same seed -> identical per-asset parameters
# --------------------------------------------------------------------------
def test_init_params_reproducible_from_seed():
    a = init_params(jax.random.PRNGKey(7), n_assets=4)
    b = init_params(jax.random.PRNGKey(7), n_assets=4)
    for k in a:
        np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]))


def test_init_params_shape_is_per_asset():
    params = init_params(jax.random.PRNGKey(0), n_assets=5)
    for k in params:
        assert params[k].shape == (5,)


# --------------------------------------------------------------------------
# The signal is finite and gradients reach every parameter, for every asset
# --------------------------------------------------------------------------
def test_signal_is_finite_and_shaped_like_close():
    data = _synthetic_multi(n=200, n_assets=3)
    params = init_params(jax.random.PRNGKey(0), n_assets=3)
    signal = portfolio_signal(data.close, params)
    assert signal.shape == data.close.shape
    assert jnp.all(jnp.isfinite(signal))


def test_gradient_reaches_every_asset_of_every_parameter():
    data = _synthetic_multi(n=200, n_assets=3)
    params = init_params(jax.random.PRNGKey(0), n_assets=3)

    grads = jax.grad(loss_fn)(params, data.close, data.log_returns)

    for name, g in grads.items():
        assert jnp.all(jnp.isfinite(g)), f"grad wrt {name} has a non-finite entry"
        assert jnp.any(jnp.abs(g) > 0.0), f"grad wrt {name} is exactly zero everywhere"


def test_one_gradient_step_moves_every_parameter():
    data = _synthetic_multi(n=200, n_assets=3)
    params = init_params(jax.random.PRNGKey(0), n_assets=3)

    grads = jax.grad(loss_fn)(params, data.close, data.log_returns)
    updated = jax.tree_util.tree_map(lambda p, g: p - 0.01 * g, params, grads)

    for name in params:
        assert not jnp.allclose(updated[name], params[name])


# --------------------------------------------------------------------------
# evaluate() is finite under both allocators and reports a sane dead-zone
# fraction (a proportion, so it must live in [0, 1])
# --------------------------------------------------------------------------
@pytest.mark.parametrize("allocator", ["sparsemax", "softmax"])
def test_evaluate_is_finite_and_dead_zone_is_a_fraction(allocator):
    data = _synthetic_multi(n=200, n_assets=3)
    params = init_params(jax.random.PRNGKey(0), n_assets=3)

    result = evaluate(params, data.close, data.log_returns, allocator=allocator)

    assert np.isfinite(result["sharpe"])
    assert 0.0 <= result["dead_zone_frac"] <= 1.0


def test_softmax_allocator_never_reports_dead_zone():
    # Softmax's Jacobian only vanishes in the tau -> 0 limit, not at any
    # finite concentration, so with tau=1.0 it should essentially never hit
    # the |S|=1-style "dead zone" metric (defined via an exact-1.0 weight
    # threshold that sparsemax, but not a finite-tau softmax, can reach).
    data = _synthetic_multi(n=200, n_assets=3)
    params = init_params(jax.random.PRNGKey(0), n_assets=3)
    result = evaluate(params, data.close, data.log_returns, allocator="softmax")
    assert result["dead_zone_frac"] == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
