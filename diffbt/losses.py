# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Differentiable risk and return metrics — File 4 of 5.

Everything here takes a series of *net log returns* (the output of
``diffbt.backtest.simulate(...).net_returns``) and reduces it to a scalar a
gradient can be taken with respect to. ``negative_sharpe`` is the default
training loss: minimizing it maximizes Sharpe.

Two of these metrics hide non-differentiable operations of their own.
``sharpe``/``sortino`` divide by a standard deviation that can collapse
toward zero when a strategy stops trading, so both carry an ``eps`` floor.
``max_drawdown`` needs a running maximum, which is piecewise constant
(``jax.lax.cummax``) and therefore has zero gradient almost everywhere — the
same failure mode ``relaxations.py`` exists to avoid, just one level higher
up the stack. It is replaced here with a soft running maximum built from
``logsumexp``, in the same spirit as every relaxation in this project: as
``tau -> 0`` it recovers the exact drawdown; for ``tau > 0`` it stays
differentiable everywhere.

Annualization uses 365, not 252 — the underlying market (crypto) trades
every day, so there are no market-hours gaps to exclude.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import logsumexp

__all__ = [
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "total_log_return",
    "negative_sharpe",
]


def sharpe(returns: Array, periods_per_year: int = 365, eps: float = 1e-8) -> Array:
    """Annualized Sharpe ratio of a log-return series.

    ``eps`` floors the denominator so a strategy that stops trading (constant
    or near-constant returns, sigma -> 0) produces a finite ratio instead of
    a gradient explosion.
    """
    mu = jnp.mean(returns)
    sigma = jnp.std(returns)
    return mu / (sigma + eps) * jnp.sqrt(periods_per_year)


def sortino(returns: Array, periods_per_year: int = 365, eps: float = 1e-8) -> Array:
    """Annualized Sortino ratio: like Sharpe, but only penalizes downside
    variance. A strategy with volatile upside and flat downside scores
    better here than under Sharpe, which is the whole point of the metric.
    """
    mu = jnp.mean(returns)
    downside = jnp.minimum(returns, 0.0)
    downside_std = jnp.sqrt(jnp.mean(downside * downside))
    return mu / (downside_std + eps) * jnp.sqrt(periods_per_year)


def max_drawdown(returns: Array, tau: float = 0.05, eps: float = 1e-8) -> Array:
    """Soft maximum drawdown: the worst peak-to-trough decline, as a
    fraction of the peak, over the whole series.

    Two non-differentiable maxima are involved and both are relaxed the same
    way, via ``logsumexp``: the running peak of equity (a ``cummax``), and
    the worst drawdown across time (a final ``max`` over the per-bar
    drawdown series). Bar 0 is defined to have exactly zero drawdown — its
    "running peak" is itself, by definition, not an approximation — which is
    why the scan starts from bar 1 rather than folding bar 0 through the
    soft max and picking up a spurious ``tau * log(2)`` bias there too.
    """
    equity = jnp.exp(jnp.cumsum(returns))

    def step(running_max, eq_t):
        stacked = jnp.stack([running_max, eq_t])
        new_running_max = tau * logsumexp(stacked / tau)
        drawdown_t = 1.0 - eq_t / (new_running_max + eps)
        return new_running_max, drawdown_t

    _, tail_drawdowns = jax.lax.scan(step, equity[0], equity[1:])
    drawdowns = jnp.concatenate([jnp.zeros(1, dtype=equity.dtype), tail_drawdowns])
    return tau * logsumexp(drawdowns / tau)


def calmar(returns: Array, periods_per_year: int = 365, eps: float = 1e-8) -> Array:
    """Annualized return divided by max drawdown — return earned per unit of
    the worst pain endured to earn it."""
    annualized_return = jnp.mean(returns) * periods_per_year
    return annualized_return / (max_drawdown(returns) + eps)


def total_log_return(returns: Array) -> Array:
    """Sum of log returns == log(final equity / initial equity)."""
    return jnp.sum(returns)


def negative_sharpe(returns: Array, **kw) -> Array:
    """The default training loss: minimizing this maximizes Sharpe."""
    return -sharpe(returns, **kw)
