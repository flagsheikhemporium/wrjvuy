# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Result-row schema and provenance capture for experiment outputs.

One schema per experiment (only `phase4_tau_sweep` exists so far, since
that's the experiment behind the project's current research question). A
row is one (asset, seed, tau) run, with every field the visualization
layer or a future reader needs to know what produced a number and under
what conditions -- so aggregating never throws away where a value came
from.

`regime` is included but always empty: this project has no market-regime
labeling yet (see docs/ROADMAP.md's open gaps). The column stays in the
schema so a future run that does add regime labels doesn't require a
schema migration, and so its current absence is visible in the data
itself, not just in prose.

Known provenance gap, stated rather than papered over: there is no content
hash of the cached CSVs in data/, so exact byte-for-byte reproducibility of
a run depends on those files not having changed since the run. Date range
and bar count are recorded as a practical (not cryptographic) proxy.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone

import pandas as pd

PHASE4_COLUMNS = [
    "experiment",
    "git_commit",
    "run_timestamp_utc",
    "symbol",
    "seed",
    "tau",
    "relaxation_type",
    "optimizer",
    "n_steps",
    "learning_rate",
    "n_snr_subsamples",
    "snr_window_frac",
    "train_start_date",
    "train_end_date",
    "train_n_bars",
    "test_start_date",
    "test_end_date",
    "test_n_bars",
    "regime",
    "train_hard_sharpe",
    "train_soft_sharpe",
    "faithfulness_gap",
    "test_hard_sharpe",
    "generalization_gap",
    "gradient_snr",
    "gradient_mean_norm",
    "gradient_std_norm",
    "seconds",
]

RELAXATION_TYPE = "soft_sign(tanh)+smooth_clip(softplus), deterministic, tau-parameterized"
OPTIMIZER = "adam"


def git_commit() -> str:
    """Current commit hash, or 'unknown' if not in a git checkout / dirty
    state makes it ambiguous. Never silently omitted -- 'unknown' is an
    explicit, visible value, not a missing column."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _date_str(dates, index: int) -> str:
    return str(pd.Timestamp(dates[index]).date())


def build_phase4_row(run_result: dict, symbol: str, train, test,
                     n_steps: int, learning_rate: float,
                     n_snr_subsamples: int, snr_window_frac: float,
                     git_commit_hash: str, timestamp: str) -> dict:
    """Expand one experiments.phase4_tau_sweep.run_one() result dict into a
    full provenance row. Fails loudly (KeyError) if run_result is missing an
    expected field, rather than silently writing a blank -- a schema drift
    in the experiment code should break this, not produce quietly-wrong
    output data."""
    row = {
        "experiment": "phase4_tau_sweep",
        "git_commit": git_commit_hash,
        "run_timestamp_utc": timestamp,
        "symbol": symbol,
        "seed": run_result["seed"],
        "tau": run_result["tau"],
        "relaxation_type": RELAXATION_TYPE,
        "optimizer": OPTIMIZER,
        "n_steps": n_steps,
        "learning_rate": learning_rate,
        "n_snr_subsamples": n_snr_subsamples,
        "snr_window_frac": snr_window_frac,
        "train_start_date": _date_str(train.dates, 0),
        "train_end_date": _date_str(train.dates, -1),
        "train_n_bars": len(train),
        "test_start_date": _date_str(test.dates, 0),
        "test_end_date": _date_str(test.dates, -1),
        "test_n_bars": len(test),
        "regime": "",
        "train_hard_sharpe": run_result["train_hard_sharpe"],
        "train_soft_sharpe": run_result["train_soft_sharpe"],
        "faithfulness_gap": run_result["faithfulness_gap"],
        "test_hard_sharpe": run_result["test_hard_sharpe"],
        "generalization_gap": run_result["generalization_gap"],
        "gradient_snr": run_result["gradient_snr"],
        "gradient_mean_norm": run_result["gradient_mean_norm"],
        "gradient_std_norm": run_result["gradient_std_norm"],
        "seconds": run_result["seconds"],
    }
    missing = set(PHASE4_COLUMNS) - set(row.keys())
    if missing:
        raise KeyError(f"build_phase4_row is missing schema columns: {sorted(missing)}")
    return row


def write_phase4_results(rows: list, path: str) -> pd.DataFrame:
    """Write raw phase4 rows to CSV in schema column order. Overwrites
    `path` -- callers pass a fresh path per run if history should be kept."""
    df = pd.DataFrame(rows, columns=PHASE4_COLUMNS)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Phase 4 mechanism run: the tau sweep plus the boundary/regime instruments.
#
# A separate schema and a separate file, deliberately. The original 105-run
# CSV is the historical baseline for a published claim; adding columns to it
# in place would make "the result at commit X" unrecoverable, and silently
# rewriting a result artifact is exactly the failure this schema module was
# written to prevent. The overlapping columns keep identical names and
# meanings so the two files can be joined on (symbol, seed, tau) and checked
# against each other.
# ---------------------------------------------------------------------------
MECHANISM_EXPERIMENT_VERSION = "phase4_mechanism/1.0"

PHASE4_MECHANISM_COLUMNS = PHASE4_COLUMNS + [
    "experiment_version",
    "baseline_commit",
    "data_sha256",
    "jax_x64_enabled",
    "cost_bps",
    "max_leverage",
    "smooth_abs_eps",
    # Boundary/regime instruments, measured on gradient_snr's own windows so
    # they pair with that row's gradient numbers.
    "mean_sech2",
    "near_boundary_frac",
    "slope_amplification",
    "mean_clip_deriv",
    "mean_abs_slope",
    "mean_abs_position",
    "mean_abs_dposition",
    "frac_turnover_below_cost_eps",
    "signal_abs_median",
    "signal_abs_max",
    "tau_over_signal_median",
    # The same instruments on the whole training series, no resampling. Same
    # bars at every tau, so a scaling fit on these is measuring tau alone.
    "fs_mean_sech2",
    "fs_near_boundary_frac",
    "fs_slope_amplification",
    "fs_mean_clip_deriv",
    "fs_mean_abs_slope",
    "fs_mean_abs_position",
    "fs_mean_abs_dposition",
    "fs_frac_turnover_below_cost_eps",
    "fs_signal_abs_median",
    "fs_signal_abs_max",
    "fs_tau_over_signal_median",
]

BOUNDARY_METRIC_NAMES = (
    "mean_sech2",
    "near_boundary_frac",
    "slope_amplification",
    "mean_clip_deriv",
    "mean_abs_slope",
    "mean_abs_position",
    "mean_abs_dposition",
    "frac_turnover_below_cost_eps",
    "signal_abs_median",
    "signal_abs_max",
    "tau_over_signal_median",
)


def sha256_file(path: str) -> str:
    """SHA-256 of a file, or 'missing' if it is not there.

    This closes the provenance gap this module's own header notes: the
    recorded git commit pins the code, and this pins the data the code
    consumed. Without it, "reproducible" means "reproducible provided
    nobody re-downloaded the cache", which is not a property anyone can
    check after the fact.
    """
    import hashlib

    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "missing"


def git_is_dirty() -> bool:
    """True if the working tree has uncommitted changes. A result recorded
    against a dirty tree names a commit that does not contain the code that
    produced it, so the run function surfaces this rather than recording a
    hash that quietly means nothing."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        )
        return out.returncode == 0 and bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def build_phase4_mechanism_row(run_result: dict, symbol: str, train, test,
                               n_steps: int, learning_rate: float,
                               n_snr_subsamples: int, snr_window_frac: float,
                               git_commit_hash: str, timestamp: str,
                               baseline_commit: str, data_sha256: str,
                               jax_x64_enabled: bool, cost_bps: float,
                               max_leverage: float, smooth_abs_eps: float) -> dict:
    """Expand one mechanism-run result into a full provenance row.

    Reuses build_phase4_row for every column the original sweep already had,
    so the two artifacts cannot drift in the meaning of a shared column, then
    adds the mechanism instruments and the extra provenance fields.
    """
    row = build_phase4_row(
        run_result, symbol, train, test,
        n_steps=n_steps, learning_rate=learning_rate,
        n_snr_subsamples=n_snr_subsamples, snr_window_frac=snr_window_frac,
        git_commit_hash=git_commit_hash, timestamp=timestamp,
    )
    row.update({
        "experiment_version": MECHANISM_EXPERIMENT_VERSION,
        "baseline_commit": baseline_commit,
        "data_sha256": data_sha256,
        "jax_x64_enabled": jax_x64_enabled,
        "cost_bps": cost_bps,
        "max_leverage": max_leverage,
        "smooth_abs_eps": smooth_abs_eps,
    })
    for name in BOUNDARY_METRIC_NAMES:
        row[name] = run_result[name]
        row["fs_" + name] = run_result["fs_" + name]

    missing = set(PHASE4_MECHANISM_COLUMNS) - set(row.keys())
    if missing:
        raise KeyError(
            f"build_phase4_mechanism_row is missing schema columns: {sorted(missing)}"
        )
    return row


def write_phase4_mechanism_results(rows: list, path: str) -> pd.DataFrame:
    """Write mechanism rows to CSV in schema column order.

    Refuses to write over the original sweep's artifact. That file backs a
    reported result; the guard is here rather than in the caller because a
    path typo is exactly how a historical artifact gets destroyed.
    """
    import os

    if os.path.basename(path) == "phase4_tau_sweep.csv":
        raise ValueError(
            "refusing to write mechanism results over the original sweep "
            "artifact results/raw/phase4_tau_sweep.csv -- pass a distinct path"
        )
    df = pd.DataFrame(rows, columns=PHASE4_MECHANISM_COLUMNS)
    df.to_csv(path, index=False)
    return df
