# free signals: https://194-242-56-10.sslip.io/m/gh
"""Smooth relaxations — the foundation of the differentiable backtester.

A backtest is full of non-differentiable operations: sign(), abs(),
comparisons, argmax, clipping. Each has zero (or undefined) gradient, which
kills gradient-based optimization. This module replaces every one of them
with a smooth proxy controlled by a temperature ``tau`` (or sharpness
``beta``).

Design rule for every function here:
  * as the temperature -> 0 (or sharpness -> infinity) the proxy recovers
    the exact hard operation;
  * for a finite temperature the proxy is smooth and has non-zero gradients
    everywhere useful.

Nothing in this file knows anything about trading — it is pure math, so it
is trivial to unit-test. Everything else in the project imports from here.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

__all__ = [
    "soft_sign",
    "smooth_gate",
    "smooth_abs",
    "smooth_clip",
    "smooth_greater",
    "softmax_weights",
    "sparsemax",
]


# --------------------------------------------------------------------------
# 1. sign(x)  ->  soft_sign(x, tau)
# --------------------------------------------------------------------------
def soft_sign(x: Array, tau: float = 0.1) -> Array:
    """Smooth proxy for ``jnp.sign(x)``, valued in (-1, 1).

    Hard op:   sign(x)  in {-1, 0, +1}
    Proxy:     tanh(x / tau)

    This is the single most important relaxation in the project: it turns a
    "go long / go short" decision into a differentiable position size. As
    ``tau -> 0`` it converges to the hard sign; larger ``tau`` gives a
    gentler, more gradient-friendly transition through zero.
    """
    return jnp.tanh(x / tau)


# --------------------------------------------------------------------------
# 2. binary on/off gate  ->  smooth_gate(x, tau)
# --------------------------------------------------------------------------
def smooth_gate(x: Array, tau: float = 0.1) -> Array:
    """Smooth proxy for the step gate ``(x > 0)``, valued in (0, 1).

    Hard op:   1 if x > 0 else 0
    Proxy:     sigmoid(x / tau)

    Use this for "are we in a trade?" style flags where the output should
    live in [0, 1] rather than [-1, 1].
    """
    return jax.nn.sigmoid(x / tau)


# --------------------------------------------------------------------------
# 3. abs(x)  ->  smooth_abs(x, eps)
# --------------------------------------------------------------------------
def smooth_abs(x: Array, eps: float = 1e-4) -> Array:
    """Smooth proxy for ``jnp.abs(x)`` (the "pseudo-Huber" absolute value).

    Hard op:   |x|                       (kink at 0, subgradient there)
    Proxy:     sqrt(x^2 + eps^2) - eps

    Needed for proportional transaction costs, which are proportional to the
    absolute change in position, ``cost ~ |w_t - w_{t-1}|``. The ``-eps``
    keeps ``smooth_abs(0) == 0`` so zero turnover costs exactly zero.
    """
    return jnp.sqrt(x * x + eps * eps) - eps


# --------------------------------------------------------------------------
# 4. clip(x, lo, hi)  ->  smooth_clip(x, lo, hi, tau)
# --------------------------------------------------------------------------
def smooth_clip(x: Array, lo: float = -1.0, hi: float = 1.0,
                tau: float = 0.05) -> Array:
    """Smooth proxy for ``jnp.clip(x, lo, hi)``.

    Hard op:   min(max(x, lo), hi)       (flat, zero-gradient outside [lo,hi])
    Proxy:     softplus-based soft min/max

    Used to bound leverage/position without the dead gradient regions that
    a hard clip introduces. ``softplus(z) = log(1 + e^z)`` is a smooth relu;
    we build soft-max and soft-min from it.
    """
    sp = jax.nn.softplus
    # soft maximum with lo, then soft minimum with hi
    soft_lo = lo + tau * sp((x - lo) / tau)          # smooth max(x, lo)
    soft_hi = hi - tau * sp((hi - soft_lo) / tau)    # smooth min(., hi)
    return soft_hi


# --------------------------------------------------------------------------
# 5. (a > b)  ->  smooth_greater(a, b, tau)
# --------------------------------------------------------------------------
def smooth_greater(a: Array, b: Array, tau: float = 0.1) -> Array:
    """Smooth proxy for the comparison ``(a > b)``, valued in (0, 1).

    Hard op:   1.0 if a > b else 0.0
    Proxy:     sigmoid((a - b) / tau)

    This is what an EMA crossover uses: ``fast > slow`` becomes a smooth
    membership value that a gradient can push around.
    """
    return jax.nn.sigmoid((a - b) / tau)


# --------------------------------------------------------------------------
# 6. portfolio weights: softmax and sparsemax
# --------------------------------------------------------------------------
def softmax_weights(scores: Array, tau: float = 1.0) -> Array:
    """Convert per-asset scores into long-only weights that sum to 1.

    Hard op:   one-hot(argmax(scores))   (put everything in the best asset)
    Proxy:     softmax(scores / tau)

    Smaller ``tau`` concentrates weight on the top asset (approaching a hard
    argmax); larger ``tau`` spreads weight more evenly.
    """
    return jax.nn.softmax(scores / tau, axis=-1)


def sparsemax(scores: Array) -> Array:
    """Sparsemax (Martins & Astudillo, 2016): a softmax that can output
    exact zeros, giving genuinely sparse portfolios while staying almost-
    everywhere differentiable.

    Returns weights in the probability simplex (non-negative, sum to 1),
    but unlike softmax many entries are exactly 0. This matters for a
    portfolio: softmax always holds a little of every asset, sparsemax can
    hold nothing.

    Implementation of the exact projection onto the simplex from the paper.
    Operates on the last axis.
    """
    # Sort scores descending along the last axis.
    z_sorted = jnp.sort(scores, axis=-1)[..., ::-1]
    k = jnp.arange(1, scores.shape[-1] + 1)
    # Find the support: 1 + k * z_(k) > cumsum(z_(1..k))
    cumsum = jnp.cumsum(z_sorted, axis=-1)
    support = 1.0 + k * z_sorted > cumsum
    k_max = jnp.sum(support, axis=-1, keepdims=True)
    # Threshold tau(z) = (cumsum_up_to_kmax - 1) / kmax
    cumsum_k = jnp.take_along_axis(cumsum, k_max - 1, axis=-1)
    threshold = (cumsum_k - 1.0) / k_max
    return jnp.maximum(scores - threshold, 0.0)
