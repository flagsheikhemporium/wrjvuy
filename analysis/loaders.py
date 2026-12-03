# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Load raw experiment CSVs and reshape them for analysis.

Loaders only read what an experiment already wrote to results/raw/ -- they
never compute a metric that isn't already a column in the CSV.
"""

from __future__ import annotations

import pandas as pd

from analysis.schema import PHASE4_COLUMNS

# Outcome metrics (as opposed to provenance/config columns) that the
# figures in visualization/publication.py plot against tau.
PHASE4_METRICS = [
    "train_hard_sharpe",
    "train_soft_sharpe",
    "faithfulness_gap",
    "test_hard_sharpe",
    "generalization_gap",
    "gradient_snr",
    "gradient_mean_norm",
    "gradient_std_norm",
]


def load_phase4_results(path: str) -> pd.DataFrame:
    """Read a phase4_tau_sweep results CSV and validate it matches the
    schema this analysis layer was written against. Raises rather than
    silently coercing on a schema mismatch -- a figure built on a column
    that's missing or renamed should fail loudly at load time, not produce
    a plot with a wrong or empty axis."""
    df = pd.read_csv(path)
    missing = set(PHASE4_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing expected columns: {sorted(missing)}. "
            "Was this file written by an older/different version of "
            "experiments.phase4_tau_sweep?"
        )
    return df.sort_values(["symbol", "tau", "seed"], ascending=[True, False, True]).reset_index(drop=True)


def to_long(df: pd.DataFrame, metrics: list = None) -> pd.DataFrame:
    """Melt the wide (one row per run) results into tidy long form: one row
    per (run, metric). Provenance/config columns are preserved as id_vars
    so a long-form row never loses where it came from."""
    metrics = metrics or PHASE4_METRICS
    id_vars = [c for c in df.columns if c not in metrics]
    long = df.melt(id_vars=id_vars, value_vars=metrics, var_name="metric", value_name="value")
    return long
