# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Grouping helpers built on analysis.statistics.summarize.

Kept separate from statistics.py so the statistical method (bootstrap CI,
SEM) stays in one place and these functions only decide *what* to group
by, not *how* to summarize.
"""

from __future__ import annotations

import pandas as pd

from analysis.statistics import summarize


def by_tau(df: pd.DataFrame, value_col: str, **kwargs) -> pd.DataFrame:
    """Pooled across symbols and seeds -- one row per tau."""
    return summarize(df, ["tau"], value_col, **kwargs)


def by_tau_symbol(df: pd.DataFrame, value_col: str, **kwargs) -> pd.DataFrame:
    """One row per (symbol, tau) -- pooled across seeds only."""
    return summarize(df, ["symbol", "tau"], value_col, **kwargs)


def heatmap_pivot(df: pd.DataFrame, value_col: str, agg: str = "mean") -> pd.DataFrame:
    """Symbol x tau pivot table for Figure 8. `agg` is any pandas-supported
    aggregation name ('mean', 'median', etc.) -- passed straight to
    DataFrame.pivot_table, not reimplemented here, so grouping matches
    exactly what pandas itself defines."""
    return df.pivot_table(index="symbol", columns="tau", values=value_col, aggfunc=agg)
