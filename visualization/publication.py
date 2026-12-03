# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Publication figures.

Each function takes the raw phase4_tau_sweep DataFrame (analysis.loaders.
load_phase4_results) and an output path, and returns the output path. Every
figure shows every individual seed observation as a scatter point --
per project policy (see analysis/statistics.py), a mean/CI band never
stands in alone for n=5 raw points.

Figures 4 and 7 are deliberately NOT implemented as real figures here.
Building them would require data these experiments don't currently record
(see each function's docstring for exactly what's missing) -- faking them
from what does exist would misrepresent the evidence. They raise
NotImplementedError with the specific missing input named, rather than
being silently omitted from this file.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.aggregations import by_tau_symbol, heatmap_pivot
from visualization.styles import color_for, marker_for, publication_style

FIGURE_REGISTRY = {
    "figure_01": "SNR vs tau (central result)",
    "figure_02": "Gradient magnitude vs tau",
    "figure_03": "Gradient variance vs tau",
    "figure_04": "Gradient direction consistency vs tau -- NOT reproducible, see docstring",
    "figure_05": "Soft/hard faithfulness vs tau",
    "figure_06": "Optimization behavior vs tau",
    "figure_07": "Temporal/walk-forward behavior -- NOT reproducible, see docstring",
    "figure_08": "Cross-asset x tau heatmap",
}


def _log_tau_axis(ax):
    ax.set_xscale("log")
    ax.set_xlabel(r"relaxation temperature $\tau$ (log scale)")
    ax.invert_xaxis()  # tau -> 0 reads left-to-right as "sharper relaxation"


def _scatter_seeds_with_summary(ax, df: pd.DataFrame, value_col: str, ylabel: str):
    """Shared plotting body for Figures 1, 2, 3, 5, 6: raw seed points per
    (symbol, tau), plus a per-symbol mean line with a bootstrap CI band."""
    summary = by_tau_symbol(df, value_col)
    for symbol in sorted(df["symbol"].unique()):
        sym_raw = df[df["symbol"] == symbol]
        ax.scatter(
            sym_raw["tau"], sym_raw[value_col],
            color=color_for(symbol), marker=marker_for(symbol),
            alpha=0.45, s=22, linewidths=0, zorder=2,
        )
        sym_summary = summary[summary["symbol"] == symbol].sort_values("tau")
        ax.plot(
            sym_summary["tau"], sym_summary["mean"],
            color=color_for(symbol), marker=marker_for(symbol),
            label=symbol, zorder=3,
        )
        ax.fill_between(
            sym_summary["tau"], sym_summary["ci_lo"], sym_summary["ci_hi"],
            color=color_for(symbol), alpha=0.15, zorder=1,
        )
    _log_tau_axis(ax)
    ax.set_ylabel(ylabel)
    ax.legend(title="asset")


def figure_01_snr_vs_tau(df: pd.DataFrame, out_path: str) -> str:
    """The central result: gradient SNR vs tau. Points are individual seeds;
    lines are per-symbol means; bands are 95% bootstrap CIs (n=5 seeds per
    point -- see analysis/statistics.py for why bootstrap over SEM, and the
    small-n caveat that applies to the band regardless of method)."""
    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        _scatter_seeds_with_summary(ax, df, "gradient_snr", "gradient SNR")
        ax.set_title("Gradient signal-to-noise ratio vs. relaxation temperature")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def figure_02_gradient_magnitude_vs_tau(df: pd.DataFrame, out_path: str) -> str:
    """Gradient magnitude (mean_norm: the numerator of SNR) vs tau -- checks
    for the classical vanishing-gradient signature directly, separately
    from the ratio."""
    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        _scatter_seeds_with_summary(ax, df, "gradient_mean_norm", r"$\|\mathbb{E}[\nabla_\theta L]\|$")
        ax.set_title("Gradient magnitude vs. relaxation temperature")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def figure_03_gradient_variance_vs_tau(df: pd.DataFrame, out_path: str) -> str:
    """Gradient variance (std_norm: the denominator of SNR) vs tau --
    checks whether SNR's behavior is explained by the numerator, the
    denominator, or both moving together."""
    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        _scatter_seeds_with_summary(ax, df, "gradient_std_norm", r"$\|\mathrm{Std}[\nabla_\theta L]\|$")
        ax.set_title("Gradient variance vs. relaxation temperature")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def figure_04_gradient_direction_consistency(df: pd.DataFrame, out_path: str) -> str:
    """NOT reproducible from current experiment output.

    This figure needs pairwise cosine similarity cos(g_i, g_j) between the
    individual resampled gradient vectors within each (symbol, tau, seed)
    cell. experiments.phase4_tau_sweep.gradient_snr_components already
    computes those vectors internally (in _resampled_gradients), but only
    returns their aggregate norms -- the raw (n_subsamples, n_params) array
    itself is discarded, not persisted.

    To make this figure real: extend _resampled_gradients' caller to
    optionally save the raw gradient array per run (e.g. as a .npy file
    alongside the CSV row, keyed by (symbol, tau, seed)), then this
    function can load those arrays and compute directional consistency.
    That is a real, scoped experiment-output change, not a plotting change
    -- deliberately not made here without being asked, per this task's own
    instruction not to modify experiments merely to make plots work.
    """
    raise NotImplementedError(
        "figure_04 requires per-subsample gradient vectors, which "
        "experiments.phase4_tau_sweep currently computes but does not "
        "persist (see this function's docstring for the exact change "
        "needed). No figure was generated."
    )


def figure_05_faithfulness_vs_tau(df: pd.DataFrame, out_path: str) -> str:
    """Soft/hard faithfulness gap vs tau, using the project's own existing
    definition (analysis/loaders.py PHASE4_METRICS: faithfulness_gap =
    |train_hard_sharpe - train_soft_sharpe|, computed in
    experiments.phase4_tau_sweep.run_one) -- not a new definition."""
    with publication_style():
        fig, ax = plt.subplots(figsize=(5, 3.5))
        _scatter_seeds_with_summary(ax, df, "faithfulness_gap", "faithfulness gap (|hard - soft| Sharpe)")
        ax.set_title("Soft/hard faithfulness gap vs. relaxation temperature")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def figure_06_optimization_behavior_vs_tau(df: pd.DataFrame, out_path: str) -> str:
    """Optimization outcome vs tau: train_hard_sharpe (the metric
    docs/ROADMAP.md's protocol defines as "optimization success" -- final
    hard-mode training Sharpe after a fixed step budget) side by side with
    test_hard_sharpe, so the same panel shows both training success and
    the generalization gap it leaves behind."""
    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
        _scatter_seeds_with_summary(axes[0], df, "train_hard_sharpe", "train Sharpe (hard mode)")
        axes[0].set_title("Optimization success")
        _scatter_seeds_with_summary(axes[1], df, "test_hard_sharpe", "test Sharpe (hard mode)")
        axes[1].set_title("Out-of-sample outcome")
        fig.suptitle("Optimization behavior vs. relaxation temperature")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def figure_07_temporal_walkforward(df: pd.DataFrame, out_path: str) -> str:
    """NOT reproducible from current experiment output.

    No walk-forward experiment exists in this project -- every phase
    (including phase4_tau_sweep) uses a single chronological 70/30 split,
    which is a known, explicitly-flagged gap (see docs/ROADMAP.md section
    7, Project Context.md -> Next Steps). There is no `regime` labeling and
    no multi-window data to plot; the `regime` column in the results schema
    exists but is always empty for exactly this reason (see
    analysis/schema.py).

    The loader/schema already support adding this once a walk-forward
    experiment exists: a future experiments/phase5_walk_forward.py could
    write rows with the same schema, multiple `train_start_date`/
    `test_start_date` windows per (symbol, tau, seed), and a filled-in
    `regime` column, and this function could then be implemented against
    that data without a schema change.
    """
    raise NotImplementedError(
        "figure_07 requires a walk-forward experiment with multiple "
        "temporal windows and regime labels, neither of which exists yet "
        "in this project. No figure was generated."
    )


def figure_08_cross_asset_heatmap(df: pd.DataFrame, out_path: str, metric: str = "gradient_snr") -> str:
    """Symbol x tau heatmap. `metric` selects which column to show --
    any column in analysis.loaders.PHASE4_METRICS is valid."""
    import seaborn as sns

    pivot = heatmap_pivot(df, metric)
    pivot = pivot.reindex(sorted(pivot.columns, reverse=True), axis=1)  # tau descending, left-to-right
    with publication_style():
        fig, ax = plt.subplots(figsize=(6, 2.5))
        sns.heatmap(
            pivot, annot=True, fmt=".3g", cmap="viridis", ax=ax,
            cbar_kws={"label": metric}, linewidths=0.5, linecolor="white",
        )
        ax.set_xlabel(r"relaxation temperature $\tau$")
        ax.set_ylabel("asset")
        ax.set_title(f"{metric} across assets and temperatures")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path
