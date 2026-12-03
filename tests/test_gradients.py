# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for diffbt.relaxations.

Every relaxation must satisfy three properties:
  1. FINITE   — no NaN/Inf on ordinary inputs.
  2. SMOOTH   — the gradient exists and is non-zero where it matters
                (this is the entire reason the module exists).
  3. FAITHFUL — as temperature -> 0 the proxy approaches the hard op.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffbt import (
    soft_sign,
    smooth_gate,
    smooth_abs,
    smooth_clip,
    smooth_greater,
    softmax_weights,
    sparsemax,
)

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------
# soft_sign
# --------------------------------------------------------------------------
def test_soft_sign_finite_and_bounded():
    x = jnp.linspace(-10, 10, 101)
    y = soft_sign(x, tau=0.1)
    assert jnp.all(jnp.isfinite(y))
    # Bounded in [-1, 1]; note that for large |x|/tau the proxy saturates to
    # exactly +/-1 in floating point, which is expected and fine.
    assert jnp.all((y >= -1) & (y <= 1))
    # Strictly interior for moderate inputs (well before float saturation).
    ym = soft_sign(jnp.linspace(-1, 1, 21), tau=0.1)
    assert jnp.all((ym > -1) & (ym < 1))


def test_soft_sign_has_gradient():
    # Gradient at 0 must be strictly positive — the hard sign has none.
    g = jax.grad(lambda x: soft_sign(x, tau=0.1))(0.0)
    assert g > 0.0


def test_soft_sign_converges_to_hard():
    x = jnp.array([-2.0, -0.3, 0.3, 2.0])
    y = soft_sign(x, tau=1e-3)
    np.testing.assert_allclose(y, jnp.sign(x), atol=1e-2)


# --------------------------------------------------------------------------
# smooth_gate
# --------------------------------------------------------------------------
def test_smooth_gate_in_unit_interval():
    x = jnp.linspace(-5, 5, 50)
    y = smooth_gate(x, tau=0.2)
    assert jnp.all((y > 0) & (y < 1))


def test_smooth_gate_converges_to_step():
    x = jnp.array([-1.0, 1.0])
    y = smooth_gate(x, tau=1e-3)
    np.testing.assert_allclose(y, jnp.array([0.0, 1.0]), atol=1e-2)


# --------------------------------------------------------------------------
# smooth_abs
# --------------------------------------------------------------------------
def test_smooth_abs_zero_at_zero():
    assert abs(float(smooth_abs(jnp.array(0.0)))) < 1e-6


def test_smooth_abs_gradient_defined_at_zero():
    # |x| has an undefined derivative at 0; the proxy must not.
    g = jax.grad(lambda x: smooth_abs(x))(0.0)
    assert jnp.isfinite(g)


def test_smooth_abs_matches_abs_away_from_kink():
    x = jnp.array([-3.0, -1.0, 1.0, 3.0])
    np.testing.assert_allclose(smooth_abs(x, eps=1e-4), jnp.abs(x), atol=1e-3)


# --------------------------------------------------------------------------
# smooth_clip
# --------------------------------------------------------------------------
def test_smooth_clip_respects_bounds_loosely():
    x = jnp.linspace(-5, 5, 100)
    y = smooth_clip(x, lo=-1.0, hi=1.0, tau=0.05)
    # Soft clip can overshoot slightly; allow a small margin.
    assert jnp.all(y < 1.1) and jnp.all(y > -1.1)


def test_smooth_clip_gradient_nonzero_outside_bounds():
    # A hard clip has ZERO gradient beyond the bounds; the proxy must not,
    # otherwise an out-of-range parameter can never be pulled back.
    g = jax.grad(lambda x: smooth_clip(x, -1.0, 1.0, tau=0.1))(3.0)
    assert g > 0.0


# --------------------------------------------------------------------------
# smooth_greater
# --------------------------------------------------------------------------
def test_smooth_greater_matches_comparison():
    a = jnp.array([1.0, 0.0])
    b = jnp.array([0.0, 1.0])
    y = smooth_greater(a, b, tau=1e-3)
    np.testing.assert_allclose(y, jnp.array([1.0, 0.0]), atol=1e-2)


# --------------------------------------------------------------------------
# softmax_weights
# --------------------------------------------------------------------------
def test_softmax_weights_sum_to_one():
    scores = jnp.array([1.0, 2.0, 3.0])
    w = softmax_weights(scores, tau=1.0)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert jnp.all(w > 0)


def test_softmax_low_tau_concentrates():
    scores = jnp.array([1.0, 2.0, 5.0])
    w = softmax_weights(scores, tau=0.05)
    assert w.argmax() == 2 and w[2] > 0.99


# --------------------------------------------------------------------------
# sparsemax
# --------------------------------------------------------------------------
def test_sparsemax_sums_to_one_and_nonneg():
    scores = jnp.array([0.1, 0.2, 3.0, -1.0])
    w = sparsemax(scores)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert jnp.all(w >= 0)


def test_sparsemax_produces_exact_zeros():
    # This is sparsemax's whole selling point vs softmax.
    scores = jnp.array([5.0, -2.0, -3.0, -4.0])
    w = sparsemax(scores)
    assert jnp.sum(w == 0.0) >= 1


def test_sparsemax_gradient_finite_and_nonzero_when_support_is_mixed():
    # The paper's closed-form Jacobian is taken over the support set, so a
    # genuinely mixed support (more than one nonzero weight) is where real
    # gradient signal should reach the scores.
    scores = jnp.array([1.0, 0.9, 0.5, 0.1])
    w = sparsemax(scores)
    assert jnp.sum(w > 0) > 1  # confirm this input really is mixed-support
    grad = jax.grad(lambda s: jnp.sum(sparsemax(s) ** 2))(scores)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.any(jnp.abs(grad) > 0.0)


def test_sparsemax_gradient_is_exactly_zero_when_fully_concentrated():
    # A real, non-obvious limitation, not a hypothetical one: when
    # sparsemax's support collapses to a single asset (a decisive,
    # one-hot-like allocation), its closed-form Jacobian
    # J = diag(s) - (1/|S|) s s^T is EXACTLY zero, not just small, since
    # |S|=1 makes diag(s) and s @ s.T identical on the support. This is a
    # genuine dead zone -- the same failure mode relaxations.py exists to
    # avoid elsewhere, reappearing one level up in the portfolio allocator.
    # A strategy whose scores become decisive enough to fully concentrate
    # sparsemax's output stops receiving gradient entirely, silently.
    scores = jnp.array([5.0, -2.0, -3.0, -4.0])
    w = sparsemax(scores)
    assert jnp.sum(w > 0) == 1  # confirm full concentration
    grad = jax.grad(lambda s: jnp.sum(sparsemax(s) ** 2))(scores)
    assert jnp.all(jnp.isfinite(grad))
    np.testing.assert_allclose(grad, 0.0, atol=1e-10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
