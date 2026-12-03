# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Simulation core — File 3 of 5.

This is where the relaxations in ``relaxations.py`` earn their keep. A
``jax.lax.scan`` carries the current position through time, so a gradient
taken on any output can flow backward across every bar in the series in one
reverse-mode pass.

One simulator, two modes: ``BacktestConfig.hard`` swaps every relaxation for
its exact op (``jnp.sign``, ``jnp.abs``, ``jnp.clip``) without touching the
surrounding accounting. Soft and hard runs therefore differ only in the
position-forming and turnover ops, never in the cost model or the timing
convention. That is what makes a soft-vs-hard comparison a measurement of
``tau`` rather than of two different implementations.

No-look-ahead is enforced by construction: the scan carry is ``w_prev``
(the position formed at the *previous* bar), and it is ``w_prev`` — not the
position just formed at bar ``t`` — that multiplies ``r_t``. A position can
only earn the return of the bar that comes after it was decided.

Returns are log returns (see ``diffbt.data``), and costs are subtracted
directly in log-return units — the standard small-cost approximation
``log(1 - c) ~= -c``. That keeps ``equity = exp(cumsum(net_returns))`` a true
cumulative product of per-bar gross-return factors, computed via exp-cumsum
rather than repeated multiplication for numerical stability over long series.

Public API:
    BacktestConfig   simulation parameters, including the hard/soft switch
    BacktestResult   positions, net returns, turnover, and equity paths
    simulate(...)    run the scan over a signal and return series
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from diffbt.relaxations import (
    smooth_abs,
    smooth_clip,
    soft_sign,
    softmax_weights,
    sparsemax,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "simulate",
    "PortfolioBacktestConfig",
    "PortfolioBacktestResult",
    "simulate_portfolio",
]


# --------------------------------------------------------------------------
# Config: registered as an aux-only pytree so a plain ``jax.jit(simulate)``
# treats it as compile-time-static automatically, with no static_argnames
# needed at the call site and no retracing unless a field actually changes.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    """Simulation parameters.

    tau           relaxation temperature shared by soft_sign and smooth_clip
    cost_bps      proportional transaction cost, basis points of turnover
    slippage_bps  additional proportional cost, same units as cost_bps
    max_leverage  bound on |position|; enforced softly unless hard=True
    hard          swap every relaxation for its exact op; used for scoring,
                  not for differentiating
    """
    tau: float = 0.1
    cost_bps: float = 10.0
    slippage_bps: float = 0.0
    max_leverage: float = 1.0
    hard: bool = False


jax.tree_util.register_pytree_node(
    BacktestConfig,
    lambda cfg: ((), cfg),
    lambda aux, children: aux,
)


# --------------------------------------------------------------------------
# Result: a real array-container pytree, so it can be returned from and
# passed through jit/grad/scan like any other JAX structure.
# --------------------------------------------------------------------------
@dataclass
class BacktestResult:
    """Per-bar output series, all shape (T,).

    positions     weight held into each bar (formed at that bar's close)
    net_returns   log return after costs
    turnover      |w_t - w_{t-1}|
    equity        cumulative product of gross-return factors, equity[0]
                  reflecting the first bar's cost/return already applied
    """
    positions: Array
    net_returns: Array
    turnover: Array
    equity: Array


jax.tree_util.register_pytree_node(
    BacktestResult,
    lambda r: ((r.positions, r.net_returns, r.turnover, r.equity), None),
    lambda aux, children: BacktestResult(*children),
)


# --------------------------------------------------------------------------
# The scan
# --------------------------------------------------------------------------
def simulate(signals: Array, log_returns: Array,
            config: BacktestConfig = BacktestConfig()) -> BacktestResult:
    """Run the backtest over one asset's signal and return series.

    ``signals`` and ``log_returns`` must be 1-D and the same length. Position
    at bar 0 is formed from a zero carry (no prior position), so the first
    bar always pays a full entry cost and earns no return regardless of the
    signal there.
    """
    lev = config.max_leverage
    tau = config.tau
    cost_rate = (config.cost_bps + config.slippage_bps) * 1e-4
    hard = config.hard

    def step(w_prev, xs):
        signal_t, r_t = xs
        if hard:
            w_t = jnp.clip(jnp.sign(signal_t), -lev, lev)
            turn_t = jnp.abs(w_t - w_prev)
        else:
            w_t = smooth_clip(soft_sign(signal_t, tau), -lev, lev, tau)
            turn_t = smooth_abs(w_t - w_prev)
        cost_t = cost_rate * turn_t
        ret_t = w_prev * r_t - cost_t
        return w_t, (w_t, ret_t, turn_t)

    w0 = jnp.zeros((), dtype=signals.dtype)
    _, (positions, net_returns, turnover) = jax.lax.scan(
        step, w0, (signals, log_returns)
    )
    equity = jnp.exp(jnp.cumsum(net_returns))
    return BacktestResult(positions, net_returns, turnover, equity)


# --------------------------------------------------------------------------
# Phase 2: multi-asset. The scan carry generalizes from a scalar position to
# an (N,) weight vector on the simplex (long-only -- see docs/ROADMAP.md's
# Phase 2 section for why long-short is scoped out rather than guessed at).
# There is no hard/soft duality here the way BacktestConfig has one:
# sparsemax is already an exact projection, not a temperature-relaxed proxy
# for some other "true" allocator, so the choice that matters is *which*
# allocator (sparsemax vs softmax), not a tau -> 0 limit of one of them.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PortfolioBacktestConfig:
    """Multi-asset simulation parameters.

    tau           softmax temperature; unused when allocator="sparsemax"
    cost_bps      proportional transaction cost, basis points of turnover
    slippage_bps  additional proportional cost, same units as cost_bps
    allocator     "sparsemax" (can hold exact zeros) or "softmax" (dense,
                  every asset gets some weight)
    """
    tau: float = 1.0
    cost_bps: float = 10.0
    slippage_bps: float = 0.0
    allocator: str = "sparsemax"


jax.tree_util.register_pytree_node(
    PortfolioBacktestConfig,
    lambda cfg: ((), cfg),
    lambda aux, children: aux,
)


@dataclass
class PortfolioBacktestResult:
    """Per-bar output series.

    weights       (T, N) weight vector held into each bar, rows sum to 1
    net_returns   (T,)   log return after costs
    turnover      (T,)   L1 distance the weight vector moved, sum(|w_t - w_{t-1}|)
    equity        (T,)   cumulative product of gross-return factors
    """
    weights: Array
    net_returns: Array
    turnover: Array
    equity: Array


jax.tree_util.register_pytree_node(
    PortfolioBacktestResult,
    lambda r: ((r.weights, r.net_returns, r.turnover, r.equity), None),
    lambda aux, children: PortfolioBacktestResult(*children),
)


def simulate_portfolio(signals: Array, log_returns: Array,
                       config: PortfolioBacktestConfig = PortfolioBacktestConfig()
                       ) -> PortfolioBacktestResult:
    """Run the backtest over N assets' per-bar scores.

    ``signals`` and ``log_returns`` must both be ``(T, N)``. Unlike the
    scalar ``simulate()``, an all-equal score row (e.g. all zeros) does not
    mean "no position" -- both allocators project onto the simplex, so equal
    scores give the uniform 1/N portfolio, not a flat one. Position at bar 0
    is formed from a zero carry, so bar 0 always pays a full entry cost
    (moving from nothing to the bar-0 allocation) and earns no return.
    """
    cost_rate = (config.cost_bps + config.slippage_bps) * 1e-4
    tau = config.tau
    allocator = config.allocator
    n_assets = signals.shape[-1]

    if allocator == "sparsemax":
        def allocate(scores):
            return sparsemax(scores)
    elif allocator == "softmax":
        def allocate(scores):
            return softmax_weights(scores, tau)
    else:
        raise ValueError(f"unknown allocator: {allocator!r}")

    def step(w_prev, xs):
        signal_t, r_t = xs
        w_t = allocate(signal_t)
        turn_t = jnp.sum(smooth_abs(w_t - w_prev))
        cost_t = cost_rate * turn_t
        ret_t = jnp.sum(w_prev * r_t) - cost_t
        return w_t, (w_t, ret_t, turn_t)

    w0 = jnp.zeros((n_assets,), dtype=signals.dtype)
    _, (weights, net_returns, turnover) = jax.lax.scan(
        step, w0, (signals, log_returns)
    )
    equity = jnp.exp(jnp.cumsum(net_returns))
    return PortfolioBacktestResult(weights, net_returns, turnover, equity)
