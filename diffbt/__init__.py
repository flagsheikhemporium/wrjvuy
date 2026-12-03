"""diffbt — a differentiable backtester in JAX."""

from diffbt.relaxations import (
    soft_sign,
    smooth_gate,
    smooth_abs,
    smooth_clip,
    smooth_greater,
    softmax_weights,
    sparsemax,
)
from diffbt.backtest import (
    BacktestConfig,
    BacktestResult,
    simulate,
    PortfolioBacktestConfig,
    PortfolioBacktestResult,
    simulate_portfolio,
)
from diffbt.losses import (
    sharpe,
    sortino,
    max_drawdown,
    calmar,
    total_log_return,
    negative_sharpe,
)
from diffbt.data import PriceData, MultiPriceData, load_prices, load_prices_multi

__all__ = [
    "soft_sign",
    "smooth_gate",
    "smooth_abs",
    "smooth_clip",
    "smooth_greater",
    "softmax_weights",
    "sparsemax",
    "BacktestConfig",
    "BacktestResult",
    "simulate",
    "PortfolioBacktestConfig",
    "PortfolioBacktestResult",
    "simulate_portfolio",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "total_log_return",
    "negative_sharpe",
    "PriceData",
    "MultiPriceData",
    "load_prices",
    "load_prices_multi",
]
