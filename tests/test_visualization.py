# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Tests for the visualization layer: publication figures, interactive
explorer, and the generate_figures CLI.

Uses matplotlib's Agg backend (no display needed) and a small synthetic
results table, same convention as tests/test_analysis.py. Figures are only
checked for "generates a non-empty file without raising" -- visual
correctness is a human judgment call, not something a unit test verifies.
"""

import os

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from analysis.schema import PHASE4_COLUMNS
from analysis.loaders import PHASE4_METRICS
from scripts.generate_figures import main as generate_figures_main
from visualization.interactive import build_interactive_explorer, save_interactive_html
from visualization.publication import (
    FIGURE_REGISTRY,
    figure_01_snr_vs_tau,
    figure_02_gradient_magnitude_vs_tau,
    figure_03_gradient_variance_vs_tau,
    figure_04_gradient_direction_consistency,
    figure_05_faithfulness_vs_tau,
    figure_06_optimization_behavior_vs_tau,
    figure_07_temporal_walkforward,
    figure_08_cross_asset_heatmap,
)


@pytest.fixture
def small_results_df():
    rng = np.random.default_rng(0)
    rows = []
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        for tau in (1.0, 0.1, 0.01):
            for seed in range(5):
                rows.append({
                    "experiment": "phase4_tau_sweep", "git_commit": "x", "run_timestamp_utc": "t",
                    "symbol": symbol, "seed": seed, "tau": tau,
                    "relaxation_type": "x", "optimizer": "adam", "n_steps": 250, "learning_rate": 0.05,
                    "n_snr_subsamples": 10, "snr_window_frac": 0.8,
                    "train_start_date": "a", "train_end_date": "b", "train_n_bars": 700,
                    "test_start_date": "c", "test_end_date": "d", "test_n_bars": 300, "regime": "",
                    "train_hard_sharpe": float(rng.normal(0.5, 0.2)),
                    "train_soft_sharpe": float(rng.normal(0.5, 0.2)),
                    "faithfulness_gap": float(abs(rng.normal(0.05, 0.02))),
                    "test_hard_sharpe": float(rng.normal(-0.5, 0.3)),
                    "generalization_gap": float(rng.normal(1.0, 0.3)),
                    "gradient_snr": float(abs(rng.normal(10.0 / tau, 2.0))),
                    "gradient_mean_norm": float(abs(rng.normal(1.0, 0.1))),
                    "gradient_std_norm": float(abs(rng.normal(0.1, 0.02))),
                    "seconds": 1.2,
                })
    return pd.DataFrame(rows, columns=PHASE4_COLUMNS)


# --------------------------------------------------------------------------
# Reproducible figures: generate without error, produce a non-empty file
# --------------------------------------------------------------------------
REPRODUCIBLE_FIGURES = [
    ("figure_01", figure_01_snr_vs_tau),
    ("figure_02", figure_02_gradient_magnitude_vs_tau),
    ("figure_03", figure_03_gradient_variance_vs_tau),
    ("figure_05", figure_05_faithfulness_vs_tau),
    ("figure_06", figure_06_optimization_behavior_vs_tau),
]


@pytest.mark.parametrize("fig_id,fn", REPRODUCIBLE_FIGURES)
def test_reproducible_figure_generates_nonempty_file(small_results_df, tmp_path, fig_id, fn):
    out_path = str(tmp_path / f"{fig_id}.pdf")
    result = fn(small_results_df, out_path)
    assert result == out_path
    assert os.path.exists(out_path)
    assert os.path.getsize(out_path) > 0


def test_figure_08_heatmap_generates_nonempty_file(small_results_df, tmp_path):
    out_path = str(tmp_path / "figure_08.pdf")
    figure_08_cross_asset_heatmap(small_results_df, out_path)
    assert os.path.exists(out_path)
    assert os.path.getsize(out_path) > 0


def test_figure_08_metric_is_selectable(small_results_df, tmp_path):
    out_path = str(tmp_path / "figure_08_alt.pdf")
    figure_08_cross_asset_heatmap(small_results_df, out_path, metric="train_hard_sharpe")
    assert os.path.exists(out_path)


# --------------------------------------------------------------------------
# Figures that require data this project doesn't have yet: must NOT
# silently produce a plausible-looking figure from the wrong inputs.
# --------------------------------------------------------------------------
def test_figure_04_raises_not_implemented(small_results_df, tmp_path):
    with pytest.raises(NotImplementedError):
        figure_04_gradient_direction_consistency(small_results_df, str(tmp_path / "f4.pdf"))


def test_figure_07_raises_not_implemented(small_results_df, tmp_path):
    with pytest.raises(NotImplementedError):
        figure_07_temporal_walkforward(small_results_df, str(tmp_path / "f7.pdf"))


def test_figure_registry_lists_all_eight_figures():
    assert len(FIGURE_REGISTRY) == 8
    assert set(FIGURE_REGISTRY.keys()) == {f"figure_{i:02d}" for i in range(1, 9)}


# --------------------------------------------------------------------------
# Interactive explorer
# --------------------------------------------------------------------------
def test_interactive_explorer_has_one_trace_per_metric_per_symbol(small_results_df):
    fig = build_interactive_explorer(small_results_df)
    n_symbols = small_results_df["symbol"].nunique()
    n_metrics = len(PHASE4_METRICS)
    assert len(fig.data) == n_symbols * n_metrics


def test_interactive_explorer_default_metric_visible(small_results_df):
    fig = build_interactive_explorer(small_results_df, default_metric="gradient_snr")
    visible_flags = [trace.visible for trace in fig.data]
    n_symbols = small_results_df["symbol"].nunique()
    assert sum(bool(v) for v in visible_flags) == n_symbols


def test_save_interactive_html_writes_nonempty_file(small_results_df, tmp_path):
    fig = build_interactive_explorer(small_results_df)
    out_path = str(tmp_path / "explore.html")
    save_interactive_html(fig, out_path)
    assert os.path.exists(out_path)
    assert os.path.getsize(out_path) > 0


# --------------------------------------------------------------------------
# generate_figures CLI
# --------------------------------------------------------------------------
def test_generate_figures_cli_writes_requested_figures(small_results_df, tmp_path):
    results_path = str(tmp_path / "results.csv")
    small_results_df.to_csv(results_path, index=False)
    out_dir = str(tmp_path / "out")

    exit_code = generate_figures_main([
        "--results", results_path, "--out-dir", out_dir, "--figure", "figure_01", "figure_08",
    ])
    assert exit_code == 0
    assert os.path.exists(os.path.join(out_dir, "figure_01_snr_vs_tau.pdf"))
    assert os.path.exists(os.path.join(out_dir, "figure_08_cross_asset_heatmap.pdf"))


def test_generate_figures_cli_skips_unreproducible_figures_gracefully(small_results_df, tmp_path):
    results_path = str(tmp_path / "results.csv")
    small_results_df.to_csv(results_path, index=False)
    out_dir = str(tmp_path / "out")

    exit_code = generate_figures_main([
        "--results", results_path, "--out-dir", out_dir, "--figure", "figure_04",
    ])
    assert exit_code == 0
    assert not os.path.exists(os.path.join(out_dir, "figure_04_direction_consistency.pdf"))


def test_generate_figures_cli_rejects_unknown_figure_id(small_results_df, tmp_path, capsys):
    results_path = str(tmp_path / "results.csv")
    small_results_df.to_csv(results_path, index=False)
    with pytest.raises(SystemExit):
        generate_figures_main(["--results", results_path, "--figure", "figure_99"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
