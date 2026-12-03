"""Uncertainty quantification for small-sample experiment results.

Uncertainty choice, stated explicitly rather than left implicit (per the
project's own requirement to document this): each (symbol, tau) cell in
phase4_tau_sweep has n=5 seeds. Standard error of the mean assumes the
sampling distribution is close to normal, which is not a safe assumption
at n=5. The default here is a percentile bootstrap over the 5 seed values
-- still a small-sample estimate, and said so in every docstring and in
docs/VISUALIZATION.md, not papered over by presenting it as a robust CI.
SEM is still computed and exposed alongside the bootstrap CI for
comparison, not hidden.

Raw seed-level observations should always be shown alongside any summary
(see visualization/publication.py) rather than a mean/CI band standing in
for them -- with n=5, hiding the individual points behind a line would
misrepresent how much is actually known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, ci_level: float = 0.95,
                 seed: int = 0) -> tuple:
    """Percentile bootstrap confidence interval for the mean of `values`.

    With very small n (this project's cells have n=5), this CI is itself a
    small-sample estimate -- it should be read as indicative, not as a
    tight, well-calibrated interval.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = 1.0 - ci_level
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def summarize(df: pd.DataFrame, group_cols: list, value_col: str,
             n_boot: int = 2000, ci_level: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Group `df` by `group_cols` and summarize `value_col`: n, mean,
    median, std, sem, and a percentile bootstrap CI. Both SEM and the
    bootstrap CI are returned so a reader can compare them rather than
    trusting one silently-chosen method."""
    records = []
    for key, group in df.groupby(group_cols, sort=True):
        vals = group[value_col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        n = len(vals)
        mean = float(np.mean(vals)) if n else np.nan
        median = float(np.median(vals)) if n else np.nan
        std = float(np.std(vals, ddof=1)) if n > 1 else np.nan
        sem = float(std / np.sqrt(n)) if n > 1 else np.nan
        ci_lo, ci_hi = bootstrap_ci(vals, n_boot=n_boot, ci_level=ci_level, seed=seed)
        key_tuple = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_cols, key_tuple))
        record.update({
            "n": n, "mean": mean, "median": median, "std": std, "sem": sem,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
        })
        records.append(record)
    return pd.DataFrame.from_records(records)
