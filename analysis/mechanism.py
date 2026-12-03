# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Quantitative tests of the Phase-4 boundary-slope mechanism.

Everything here reads the stored mechanism CSV and nothing else. Re-running
the experiment is not required to reproduce any number in the investigation
report, which is the whole point: an analysis that can only be reproduced by
re-running a stochastic experiment is not an auditable analysis.

The central methodological point, stated once here because it governs which
functions exist:

    The experiment is deterministic given (symbol, seed, tau), and within a
    fixed (symbol, seed) the ONLY thing that varies across the sweep is tau.
    Every measured quantity is therefore a deterministic function of tau.
    Asking "does boundary occupancy drive gradient magnitude, or do both
    merely co-vary with tau?" cannot be answered by correlation, partial
    correlation, or regression on this data: after conditioning on tau there
    is no residual variation left to correlate. A correlation of 0.99
    between two quantities that are each monotone functions of tau is
    arithmetic, not evidence.

    What CAN be answered is whether the observed scaling matches the
    scaling the mechanism quantitatively predicts. The mechanism is not the
    vague claim "boundary occupancy matters"; it is the specific claim that
    gradient magnitude inherits the local slope factor
    clip' * (1/tau) * sech^2(s/tau). That factor is measured directly, so
    the prediction is a number, and the test is whether the data meets it.

So: no correlation tables. Scaling comparisons, ratio-constancy tests, and
one exact algebraic invariance check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "loglog_slope",
    "fit_scaling",
    "mechanism_prediction_table",
    "ratio_constancy",
    "regime_table",
    "per_group_scaling",
    "snr_scale_invariance_demo",
]


def loglog_slope(x: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least squares of log(y) on log(x).

    Returns the fitted exponent, its standard error, and R^2. Points where
    either value is non-positive or non-finite are dropped, since a log-log
    slope is undefined there -- and the count of what was dropped is
    returned rather than silently absorbed.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    n_dropped = int((~ok).sum())
    lx, ly = np.log(x[ok]), np.log(y[ok])
    n = len(lx)
    if n < 3:
        return {"slope": np.nan, "stderr": np.nan, "r2": np.nan,
                "n": n, "n_dropped": n_dropped}

    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    resid = ly - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # Standard error of the OLS slope.
    sxx = float(np.sum((lx - lx.mean()) ** 2))
    stderr = float(np.sqrt(ss_res / (n - 2) / sxx)) if n > 2 and sxx > 0 else np.nan
    return {"slope": float(slope), "intercept": float(intercept), "stderr": stderr,
            "r2": r2, "n": n, "n_dropped": n_dropped}


def fit_scaling(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    return loglog_slope(df[x_col].to_numpy(), df[y_col].to_numpy())


def regime_table(df: pd.DataFrame, prefix: str = "fs_") -> pd.DataFrame:
    """Where in the relaxation's regime each tau actually sits.

    The question this answers is prior to any mechanism question: a sweep
    described as "tau -> 0" is only sweeping toward the hard limit if tau
    becomes small RELATIVE TO the signal it is sharpening. tau is in signal
    units; on its own the number 0.001 means nothing.
    """
    cols = {
        "tau_over_signal_median": prefix + "tau_over_signal_median",
        "near_boundary_frac": prefix + "near_boundary_frac",
        "mean_sech2": prefix + "mean_sech2",
        "mean_clip_deriv": prefix + "mean_clip_deriv",
        "slope_amplification": prefix + "slope_amplification",
        "mean_abs_position": prefix + "mean_abs_position",
        "frac_turnover_below_cost_eps": prefix + "frac_turnover_below_cost_eps",
        "signal_abs_median": prefix + "signal_abs_median",
    }
    out = df.groupby("tau")[list(cols.values())].mean()
    out.columns = list(cols.keys())
    out["gradient_mean_norm"] = df.groupby("tau")["gradient_mean_norm"].mean()
    out["gradient_std_norm"] = df.groupby("tau")["gradient_std_norm"].mean()
    out["gradient_snr"] = df.groupby("tau")["gradient_snr"].mean()
    return out.sort_index(ascending=False)


def mechanism_prediction_table(df: pd.DataFrame, prefix: str = "fs_") -> pd.DataFrame:
    """Observed gradient magnitude against what the mechanism predicts.

    The boundary-slope mechanism says gradient magnitude inherits the local
    slope factor. If that is the driver, then
    gradient_mean_norm / slope_amplification is a constant in tau, and
    normalising both to their value at the largest tau makes the two curves
    coincide. Anchoring at the largest tau rather than the smallest is
    deliberate: the sweep starts there, and the hypothesis is a claim about
    what happens as tau is REDUCED from that starting point.
    """
    g = df.groupby("tau")
    obs = g["gradient_mean_norm"].mean()
    amp = g[prefix + "slope_amplification"].mean()
    anchor_tau = obs.index.max()
    table = pd.DataFrame({
        "gradient_mean_norm": obs,
        "slope_amplification": amp,
        "observed_growth": obs / obs.loc[anchor_tau],
        "predicted_growth": amp / amp.loc[anchor_tau],
    })
    table["prediction_error_factor"] = (
        table["predicted_growth"] / table["observed_growth"]
    )
    table["ratio_obs_over_amp"] = table["gradient_mean_norm"] / table["slope_amplification"]
    return table.sort_index(ascending=False)


def ratio_constancy(df: pd.DataFrame, y_col: str, x_col: str) -> dict:
    """How far from constant the ratio y/x is across the sweep.

    If x is the mechanism driving y, y/x is a constant and its
    max/min spread is 1. The spread is reported as a plain multiplicative
    factor because that is the quantity a reader can compare against "1",
    unlike a correlation coefficient.
    """
    ratio = (df[y_col] / df[x_col]).replace([np.inf, -np.inf], np.nan).dropna()
    by_tau = df.assign(_r=df[y_col] / df[x_col]).groupby("tau")["_r"].mean()
    by_tau = by_tau.replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "spread_factor": float(by_tau.max() / by_tau.min()) if by_tau.min() > 0 else np.nan,
        "cv": float(ratio.std() / ratio.mean()) if ratio.mean() != 0 else np.nan,
        "by_tau": by_tau,
    }


def per_group_scaling(df: pd.DataFrame, group_col: str, x_col: str, y_col: str
                      ) -> pd.DataFrame:
    """Fit the scaling separately within each group.

    Pooling across assets or seeds can manufacture a clean exponent out of
    heterogeneous ones, or hide that a single group carries the whole
    effect. Every scaling claim in the report is accompanied by this.
    """
    records = []
    for key, group in df.groupby(group_col, sort=True):
        fit = loglog_slope(group[x_col].to_numpy(), group[y_col].to_numpy())
        fit[group_col] = key
        records.append(fit)
    cols = [group_col, "slope", "stderr", "r2", "n", "n_dropped"]
    return pd.DataFrame.from_records(records)[cols]


SNR_DENOM_EPS = 1e-12   # the guard in gradient_snr_components' denominator


def snr_scale_invariance_demo(rng_seed: int = 0, n_samples: int = 10,
                              n_params: int = 3, scale: float = 1e3,
                              base_magnitude: float = 1e-2) -> dict:
    """Demonstrate that the SNR metric cannot see a pure magnitude change.

    gradient_snr is ||mean(grads)|| / (||std(grads)|| + eps). Both norms are
    positively homogeneous of degree 1, so absent the eps the ratio is
    exactly invariant to multiplying every gradient sample by a positive
    constant.

    Why this matters for reading the original Phase-4 result: the hypothesis
    the sweep set out to test was that gradients would die as tau -> 0. If
    they die by shrinking uniformly, this metric reports no change at all.
    It responds only to gradient DIRECTION becoming inconsistent across
    resampled windows. That is a real and interesting quantity -- it just is
    not the one the stated hypothesis was about, so "SNR did not collapse"
    is not by itself evidence that gradients did not collapse.

    The invariance is not quite exact, and the caveat is reported rather
    than glossed: the eps guard breaks it once ||std|| approaches 1e-12.
    `eps_floor_relative_change` quantifies that at a magnitude where the eps
    genuinely bites. In the measured sweep ||std|| never falls below ~5e-3,
    ten orders of magnitude above the guard, so over the actual data the
    invariance holds to ~1e-10 relative and the caveat does not apply.
    """
    rng = np.random.default_rng(rng_seed)
    grads = rng.normal(size=(n_samples, n_params)) * base_magnitude

    def snr(g):
        return float(np.linalg.norm(g.mean(axis=0)) /
                     (np.linalg.norm(g.std(axis=0)) + SNR_DENOM_EPS))

    base = snr(grads)
    shrunk = snr(grads / scale)
    grown = snr(grads * scale)
    at_eps_floor = snr(grads * (SNR_DENOM_EPS / base_magnitude))

    return {
        "base_magnitude": base_magnitude,
        "rescale_factor": scale,
        "snr_baseline": base,
        "snr_shrunk": shrunk,
        "snr_grown": grown,
        "max_relative_change": float(
            max(abs(shrunk - base), abs(grown - base)) / base
        ),
        "eps_floor_relative_change": float(abs(at_eps_floor - base) / base),
    }
