"""Plotly-based exploratory tool -- for research exploration, not the final
paper output (see visualization/publication.py for that).

One figure, one dropdown to switch metric, native Plotly legend-click to
filter by asset, hover to inspect exact (symbol, seed, tau, value). Kept to
a single reusable function rather than a full dashboard app, since this
project has one experiment (phase4_tau_sweep) to explore so far -- a
heavier app framework would be infrastructure ahead of the data that
justifies it.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from analysis.loaders import PHASE4_METRICS, to_long
from visualization.styles import color_for, marker_for

_PLOTLY_SYMBOL = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond"}


def build_interactive_explorer(df: pd.DataFrame, metrics: list = None,
                               default_metric: str = "gradient_snr") -> go.Figure:
    """Interactive tau vs. metric scatter, filterable by asset (click the
    legend) and switchable by metric (dropdown). Every point is one
    (symbol, seed, tau) run -- no aggregation, so nothing is hidden."""
    metrics = metrics or PHASE4_METRICS
    long_df = to_long(df, metrics=metrics)

    fig = go.Figure()
    symbols = sorted(df["symbol"].unique())
    # One trace per (metric, symbol); only the default metric's traces start visible.
    trace_index = {}
    for metric in metrics:
        for symbol in symbols:
            sub = long_df[(long_df["metric"] == metric) & (long_df["symbol"] == symbol)]
            fig.add_trace(go.Scatter(
                x=sub["tau"], y=sub["value"],
                mode="markers",
                name=symbol,
                legendgroup=symbol,
                marker=dict(
                    color=f"rgb{tuple(int(255 * c) for c in color_for(symbol))}",
                    symbol=_PLOTLY_SYMBOL.get(marker_for(symbol), "circle"),
                    size=9,
                ),
                customdata=sub[["seed"]],
                hovertemplate=(
                    f"{symbol}<br>tau=%{{x}}<br>{metric}=%{{y:.4g}}"
                    "<br>seed=%{customdata[0]}<extra></extra>"
                ),
                visible=(metric == default_metric),
            ))
            trace_index[(metric, symbol)] = len(fig.data) - 1

    buttons = []
    for metric in metrics:
        visibility = [False] * len(fig.data)
        for symbol in symbols:
            visibility[trace_index[(metric, symbol)]] = True
        buttons.append(dict(
            label=metric,
            method="update",
            args=[{"visible": visibility}, {"yaxis": {"title": metric}}],
        ))

    fig.update_layout(
        updatemenus=[dict(active=metrics.index(default_metric), buttons=buttons, x=1.15, y=1.0)],
        xaxis=dict(type="log", title="relaxation temperature tau (log scale)", autorange="reversed"),
        yaxis=dict(title=default_metric),
        title="diffbt Phase 4 -- interactive exploration (click legend to filter asset)",
        legend_title="asset",
        template="plotly_white",
    )
    return fig


def save_interactive_html(fig: go.Figure, out_path: str) -> str:
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path
