# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for experiments.phase1_ema.

These check the mechanical properties a training script needs to be
trustworthy: reproducibility, gradients actually reaching every parameter,
and the anti-collapse guard genuinely holding. They do not check the
"beats its own random init" acceptance bar from the roadmap — that is an
empirical, data-dependent claim (see docs/ROADMAP.md's Milestone 1.3 section
for the honest result: 0/5 seeds on the real BTC series, root-caused to a
train/test regime shift, not a code defect), not a mechanical invariant a
unit test can assert as a property that must always hold.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.phase1_ema import (
    init_params,
    ema_crossover_signal,
    loss_fn,
    evaluate,
)
from diffbt.data import synthetic_prices

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------
# The anti-collapse guard is a real invariant over any range of raw_gap
# training can actually reach: halflife_slow > halflife_fast strictly.
# It is NOT a universal guarantee in floating point. The failure mode is
# floating-point addition absorption, not softplus underflowing to 0.0 (that
# alone doesn't happen until z is below roughly -740): once
# softplus(raw_gap) drops beneath the ULP of halflife_fast (~1.6e-15 in
# relative terms for a halflife around 7-20), `halflife_fast + softplus(...)`
# silently rounds back down to exactly halflife_fast. Measured directly at
# halflife_fast ~= 7.39: still separated (by ~9e-13 relative) at raw_gap=-30,
# collapsed bit-for-bit by raw_gap=-36. That's a real, comparatively nearby
# floor -- training in this file only ever reached raw_gap ~= -4.4, an 8x
# margin in log-space, not an enormous one, so this is worth knowing if a
# more aggressive learning rate or more steps ever get tried.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("raw_gap", [-30.0, -20.0, -1.0, 0.0, 1.0, 20.0, 30.0])
def test_slow_halflife_exceeds_fast_over_the_reachable_range(raw_gap):
    params = {
        "log_hl_fast": jnp.array(2.0),
        "raw_gap": jnp.array(raw_gap),
        "raw_scale": jnp.array(0.0),
    }
    halflife_fast = jnp.exp(params["log_hl_fast"])
    halflife_slow = halflife_fast + jax.nn.softplus(params["raw_gap"])
    assert float(halflife_slow) > float(halflife_fast)


def test_softplus_guard_collapses_via_addition_absorption_at_extreme_values():
    # Documents the float64 floor above, so it doesn't get "rediscovered" as
    # a surprise bug later. raw_gap=-36 is well outside the region training
    # in this file ever visits (observed max magnitude ~4.4).
    halflife_fast = jnp.exp(jnp.array(2.0, dtype=jnp.float64))
    gap = jax.nn.softplus(jnp.array(-36.0, dtype=jnp.float64))
    assert float(gap) > 0.0  # softplus itself is still nonzero here
    assert float(halflife_fast + gap) == float(halflife_fast)  # but absorbed


# --------------------------------------------------------------------------
# Reproducibility: same seed -> identical parameters -> identical signal
# --------------------------------------------------------------------------
def test_init_params_reproducible_from_seed():
    a = init_params(jax.random.PRNGKey(7))
    b = init_params(jax.random.PRNGKey(7))
    for k in a:
        np.testing.assert_allclose(float(a[k]), float(b[k]))


def test_different_seeds_give_different_params():
    a = init_params(jax.random.PRNGKey(0))
    b = init_params(jax.random.PRNGKey(1))
    assert any(float(a[k]) != float(b[k]) for k in a)


# --------------------------------------------------------------------------
# The signal is finite and gradients reach all three trainable parameters
# --------------------------------------------------------------------------
def test_signal_is_finite():
    data = synthetic_prices(n=200, seed=0)
    params = init_params(jax.random.PRNGKey(0))
    signal = ema_crossover_signal(data.close, params)
    assert signal.shape == data.close.shape
    assert jnp.all(jnp.isfinite(signal))


def test_gradient_reaches_all_three_parameters():
    data = synthetic_prices(n=200, seed=0)
    params = init_params(jax.random.PRNGKey(0))

    grads = jax.grad(loss_fn)(params, data.close, data.log_returns)

    for name, g in grads.items():
        assert jnp.isfinite(g), f"grad wrt {name} is not finite"
        assert abs(float(g)) > 0.0, f"grad wrt {name} is exactly zero"


# --------------------------------------------------------------------------
# One training step actually changes every parameter (gradient path reaches
# every parameter, not just some of them -- part of the Phase 1 exit bar)
# --------------------------------------------------------------------------
def test_one_gradient_step_moves_every_parameter():
    data = synthetic_prices(n=200, seed=0)
    params = init_params(jax.random.PRNGKey(0))

    grads = jax.grad(loss_fn)(params, data.close, data.log_returns)
    updated = jax.tree_util.tree_map(lambda p, g: p - 0.01 * g, params, grads)

    for name in params:
        assert float(updated[name]) != float(params[name])


def test_evaluate_is_finite_hard_and_soft():
    data = synthetic_prices(n=200, seed=0)
    params = init_params(jax.random.PRNGKey(0))
    assert np.isfinite(evaluate(params, data.close, data.log_returns, hard=False))
    assert np.isfinite(evaluate(params, data.close, data.log_returns, hard=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
