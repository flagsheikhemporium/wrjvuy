"""Tests for the analysis layer: schema, loaders, statistics, aggregations.

Uses a small synthetic results table rather than a real 105-run sweep --
fast and offline, same convention as the rest of the test suite. One
end-to-end test exercises the real schema-building code
(build_phase4_row/write_phase4_results) against synthetic_prices so the
full experiment-row -> CSV -> loader chain is checked, not just each
function in isolation.
"""

import os

import numpy as np
import pandas as pd
import pytest

from analysis.aggregations import by_tau, by_tau_symbol, heatmap_pivot
from analysis.loaders import PHASE4_METRICS, load_phase4_results, to_long
from analysis.schema import PHASE4_COLUMNS, build_phase4_row, write_phase4_results
from analysis.statistics import bootstrap_ci, summarize
from diffbt.data import synthetic_prices


@pytest.fixture
def small_results_df():
    rng = np.random.default_rng(0)
    rows = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for tau in (1.0, 0.1, 0.01):
            for seed in range(5):
                rows.append({
                    "experiment": "phase4_tau_sweep",
                    "git_commit": "deadbeef",
                    "run_timestamp_utc": "2026-08-20T00:00:00+00:00",
                    "symbol": symbol,
                    "seed": seed,
                    "tau": tau,
                    "relaxation_type": "soft_sign(tanh)+smooth_clip(softplus), deterministic, tau-parameterized",
                    "optimizer": "adam",
                    "n_steps": 250,
                    "learning_rate": 0.05,
                    "n_snr_subsamples": 10,
                    "snr_window_frac": 0.8,
                    "train_start_date": "2023-11-11",
                    "train_end_date": "2025-10-01",
                    "train_n_bars": 700,
                    "test_start_date": "2025-10-02",
                    "test_end_date": "2026-08-18",
                    "test_n_bars": 300,
                    "regime": "",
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
# schema.build_phase4_row / write_phase4_results, end-to-end with real code
# --------------------------------------------------------------------------
def test_build_phase4_row_end_to_end(tmp_path):
    from experiments.phase4_tau_sweep import run_one

    data = synthetic_prices(n=120, seed=0)
    train, test = data.train_test_split(0.7)
    run_result = run_one("SYNTH", seed=0, tau=0.1, train=train, test=test)

    row = build_phase4_row(
        run_result, "SYNTH", train, test,
        n_steps=10, learning_rate=0.05, n_snr_subsamples=3, snr_window_frac=0.8,
        git_commit_hash="abc123", timestamp="2026-08-20T00:00:00+00:00",
    )
    assert set(row.keys()) == set(PHASE4_COLUMNS)
    assert row["symbol"] == "SYNTH"
    assert row["tau"] == 0.1
    assert row["train_n_bars"] == len(train)

    out_path = str(tmp_path / "results.csv")
    df = write_phase4_results([row], out_path)
    assert os.path.exists(out_path)
    assert list(df.columns) == PHASE4_COLUMNS

    reloaded = load_phase4_results(out_path)
    assert len(reloaded) == 1
    assert reloaded.loc[0, "symbol"] == "SYNTH"


def test_build_phase4_row_raises_on_missing_field():
    from experiments.phase4_tau_sweep import run_one
    data = synthetic_prices(n=120, seed=0)
    train, test = data.train_test_split(0.7)
    run_result = run_one("SYNTH", seed=0, tau=0.1, train=train, test=test)
    del run_result["gradient_snr"]
    with pytest.raises(KeyError):
        build_phase4_row(
            run_result, "SYNTH", train, test,
            n_steps=10, learning_rate=0.05, n_snr_subsamples=3, snr_window_frac=0.8,
            git_commit_hash="abc123", timestamp="2026-08-20T00:00:00+00:00",
        )


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------
def test_load_phase4_results_rejects_missing_columns(tmp_path):
    bad = pd.DataFrame({"symbol": ["BTCUSDT"], "tau": [0.1]})
    path = str(tmp_path / "bad.csv")
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_phase4_results(path)


def test_to_long_preserves_row_count(small_results_df):
    long = to_long(small_results_df)
    assert len(long) == len(small_results_df) * len(PHASE4_METRICS)
    assert set(long["metric"].unique()) == set(PHASE4_METRICS)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def test_bootstrap_ci_is_finite_and_ordered():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo, hi = bootstrap_ci(values, n_boot=500, seed=0)
    assert np.isfinite(lo) and np.isfinite(hi)
    assert lo <= hi


def test_bootstrap_ci_handles_empty():
    lo, hi = bootstrap_ci(np.array([]))
    assert np.isnan(lo) and np.isnan(hi)


def test_summarize_reproducible(small_results_df):
    a = summarize(small_results_df, ["tau"], "gradient_snr", seed=1)
    b = summarize(small_results_df, ["tau"], "gradient_snr", seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_summarize_n_matches_group_size(small_results_df):
    result = summarize(small_results_df, ["symbol", "tau"], "gradient_snr")
    # 2 symbols x 3 taus x 5 seeds each
    assert (result["n"] == 5).all()
    assert len(result) == 6


# --------------------------------------------------------------------------
# aggregations
# --------------------------------------------------------------------------
def test_by_tau_pools_across_symbols(small_results_df):
    result = by_tau(small_results_df, "gradient_snr")
    assert len(result) == 3  # 3 tau values
    assert (result["n"] == 10).all()  # 2 symbols x 5 seeds


def test_by_tau_symbol_matches_summarize(small_results_df):
    result = by_tau_symbol(small_results_df, "gradient_snr")
    assert len(result) == 6


def test_heatmap_pivot_shape(small_results_df):
    pivot = heatmap_pivot(small_results_df, "gradient_snr")
    assert pivot.shape == (2, 3)  # 2 symbols, 3 taus


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
