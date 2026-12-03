# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Reproduce every number in docs/MECHANISM_INVESTIGATION.md from the
stored result artifacts.

Reads results/raw/phase4_mechanism_sweep.csv (and the original
results/raw/phase4_tau_sweep.csv for the cross-check) and writes nothing.
Deterministic: no sampling, no fitting that depends on a random seed. A
reader who has the two CSVs can reproduce the entire analysis without
re-running the experiment, which is the property that makes the conclusion
auditable rather than merely asserted.

Run:  python -m scripts.analyze_mechanism
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.mechanism import (
    mechanism_prediction_table,
    per_group_scaling,
    ratio_constancy,
    regime_table,
    snr_scale_invariance_demo,
)

MECHANISM_PATH = "results/raw/phase4_mechanism_sweep.csv"
ORIGINAL_PATH = "results/raw/phase4_tau_sweep.csv"

SHARED_FIELDS = (
    "train_hard_sharpe", "train_soft_sharpe", "faithfulness_gap",
    "test_hard_sharpe", "generalization_gap", "gradient_snr",
    "gradient_mean_norm", "gradient_std_norm",
)


def _hdr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def section_provenance(df: pd.DataFrame) -> None:
    _hdr("0. PROVENANCE")
    for col in ("experiment_version", "git_commit", "baseline_commit",
                "run_timestamp_utc", "jax_x64_enabled", "n_steps",
                "learning_rate", "n_snr_subsamples", "snr_window_frac",
                "cost_bps", "max_leverage", "smooth_abs_eps", "optimizer"):
        vals = df[col].unique()
        print(f"  {col:<22} {vals[0] if len(vals) == 1 else list(vals)}")
    print(f"  {'rows':<22} {len(df)}")
    print(f"  {'symbols':<22} {sorted(df.symbol.unique())}")
    print(f"  {'taus':<22} {sorted(df.tau.unique(), reverse=True)}")
    print(f"  {'seeds':<22} {sorted(df.seed.unique())}")
    print("  data_sha256 per symbol:")
    for sym, h in df.groupby("symbol").data_sha256.first().items():
        print(f"      {sym:<10} {h}")


def section_reproduction(df: pd.DataFrame) -> bool:
    _hdr("1. DOES THE ORIGINAL PHASE-4 RESULT STILL REPRODUCE?")
    try:
        old = pd.read_csv(ORIGINAL_PATH)
    except OSError:
        print("  original artifact not found -- cannot cross-check")
        return False

    key = ["symbol", "seed", "tau"]
    merged = old.merge(df, on=key, suffixes=("_old", "_new"))
    print(f"  matched {len(merged)} of {len(old)} original rows on {key}\n")
    all_ok = True
    print(f"  {'field':<22} {'max |abs diff|':>16} {'max |rel diff|':>16}  verdict")
    for f in SHARED_FIELDS:
        a = merged[f + "_old"].to_numpy(float)
        b = merged[f + "_new"].to_numpy(float)
        abs_d = np.max(np.abs(a - b))
        denom = np.maximum(np.abs(a), 1e-300)
        rel_d = np.max(np.abs(a - b) / denom)
        ok = abs_d == 0.0
        all_ok &= ok
        print(f"  {f:<22} {abs_d:>16.3e} {rel_d:>16.3e}  "
              f"{'IDENTICAL' if ok else 'DIFFERS'}")
    print(f"\n  => original result {'reproduces exactly' if all_ok else 'CHANGED'}")
    return all_ok


def section_regime(df: pd.DataFrame) -> None:
    _hdr("2. WHAT REGIME DID THE SWEEP ACTUALLY EXPLORE?")
    print("  tau is in signal units. The relaxation only approaches a step")
    print("  function when tau is small RELATIVE to |signal|.\n")
    t = regime_table(df)
    show = ["tau_over_signal_median", "near_boundary_frac", "mean_sech2",
            "mean_clip_deriv", "slope_amplification", "mean_abs_position",
            "frac_turnover_below_cost_eps", "gradient_mean_norm",
            "gradient_std_norm", "gradient_snr"]
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", lambda v: f"{v:.4g}"):
        print(t[show].to_string())
    med = df["fs_signal_abs_median"].median()
    print(f"\n  median |signal| across all cells: {med:.3e}")
    print(f"  swept tau range: {df.tau.max()} .. {df.tau.min()}")
    print(f"  => tau/|signal| never falls below {t['tau_over_signal_median'].min():.2f}")


def section_mechanism(df: pd.DataFrame) -> None:
    _hdr("3. THE MECHANISM'S QUANTITATIVE PREDICTION vs THE DATA")
    print("  Hypothesis: gradient magnitude inherits the local slope factor")
    print("  clip' * (1/tau) * sech^2(s/tau), measured here as")
    print("  slope_amplification. If so, growth in the two columns matches\n")
    table = mechanism_prediction_table(df)
    with pd.option_context("display.width", 200, "display.float_format",
                           lambda v: f"{v:.4g}"):
        print(table.to_string())

    smallest = table.loc[table.index.min()]
    print(f"\n  From tau={table.index.max()} to tau={table.index.min()}:")
    print(f"    mechanism predicts gradient growth of {smallest['predicted_growth']:.1f}x")
    print(f"    observed gradient growth is       {smallest['observed_growth']:.2f}x")
    print(f"    mechanism overpredicts by         {smallest['prediction_error_factor']:.1f}x")

    rc = ratio_constancy(df, "gradient_mean_norm", "fs_slope_amplification")
    print(f"\n  If the mechanism drove the gradient, gradient/amplification")
    print(f"  would be constant across tau. Its spread is "
          f"{rc['spread_factor']:.1f}x (1.0 = constant).")


def section_scaling(df: pd.DataFrame) -> None:
    _hdr("4. SCALING ANALYSIS")
    print("  Log-log exponents. The mechanism predicts gradient_mean_norm")
    print("  scales like slope_amplification, i.e. an exponent of +1 when")
    print("  fitted against it, and about -1 when fitted against tau.\n")

    fits = {
        "slope_amplification ~ tau": ("tau", "fs_slope_amplification"),
        "gradient_mean_norm  ~ tau": ("tau", "gradient_mean_norm"),
        "gradient_std_norm   ~ tau": ("tau", "gradient_std_norm"),
        "gradient_snr        ~ tau": ("tau", "gradient_snr"),
        "gradient_mean_norm  ~ slope_amplification":
            ("fs_slope_amplification", "gradient_mean_norm"),
    }
    print(f"  {'fit':<44} {'exponent':>10} {'stderr':>9} {'R^2':>7}")
    from analysis.mechanism import loglog_slope
    for label, (x, y) in fits.items():
        f = loglog_slope(df[x].to_numpy(), df[y].to_numpy())
        print(f"  {label:<44} {f['slope']:>10.3f} {f['stderr']:>9.3f} {f['r2']:>7.3f}")

    print("\n  Excluding tau=1.0, where smooth_clip's own temperature")
    print("  dominates and the configuration is degenerate (see section 5):")
    sub = df[df.tau < 1.0]
    for label, (x, y) in fits.items():
        f = loglog_slope(sub[x].to_numpy(), sub[y].to_numpy())
        print(f"  {label:<44} {f['slope']:>10.3f} {f['stderr']:>9.3f} {f['r2']:>7.3f}")


def section_per_asset(df: pd.DataFrame) -> None:
    _hdr("5. PER-ASSET ANALYSIS")
    print("  Does the pooled picture hide asset-level differences?\n")
    fit = per_group_scaling(df, "symbol", "tau", "gradient_mean_norm")
    print("  gradient_mean_norm ~ tau, fitted within each asset:")
    print(fit.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n  Regime reach per asset (min tau/|signal| attained):")
    g = df.groupby("symbol")
    summary = pd.DataFrame({
        "min_tau_over_signal": g["fs_tau_over_signal_median"].min(),
        "median_abs_signal": g["fs_signal_abs_median"].median(),
        "min_near_boundary_frac": g["fs_near_boundary_frac"].min(),
        "min_mean_sech2": g["fs_mean_sech2"].min(),
    })
    print(summary.to_string(float_format=lambda v: f"{v:.4g}"))

    print("\n  near_boundary_frac by (symbol, tau) -- 1.0 means every bar is")
    print("  inside the boundary region, i.e. no occupancy variation at all:")
    piv = df.pivot_table(index="symbol", columns="tau",
                         values="fs_near_boundary_frac", aggfunc="mean")
    print(piv[sorted(piv.columns, reverse=True)].to_string(
        float_format=lambda v: f"{v:.4f}"))


def section_per_seed(df: pd.DataFrame) -> None:
    _hdr("6. PER-SEED ANALYSIS")
    print("  Is the effect carried by one or two seeds?\n")
    fit = per_group_scaling(df, "seed", "tau", "gradient_mean_norm")
    print("  gradient_mean_norm ~ tau, fitted within each seed:")
    print(fit.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n  gradient_mean_norm by (seed, tau), mean over assets:")
    piv = df.pivot_table(index="seed", columns="tau",
                         values="gradient_mean_norm", aggfunc="mean")
    print(piv[sorted(piv.columns, reverse=True)].to_string(
        float_format=lambda v: f"{v:.4f}"))

    print("\n  Spread across seeds within each tau (max/min of the seed means):")
    for tau in sorted(df.tau.unique(), reverse=True):
        vals = df[df.tau == tau].groupby("seed").gradient_mean_norm.mean()
        print(f"    tau={tau:<7} min={vals.min():.4f} max={vals.max():.4f} "
              f"spread={vals.max() / vals.min():.2f}x")


def section_alternatives(df: pd.DataFrame) -> None:
    _hdr("7. COMPETING EXPLANATIONS")

    print("\n  (E) Is the SNR metric able to detect a magnitude collapse at all?")
    demo = snr_scale_invariance_demo(scale=100.0, base_magnitude=1.0)
    print(f"      SNR at baseline magnitude : {demo['snr_baseline']:.9f}")
    print(f"      SNR after x{demo['rescale_factor']:.0f} rescale    : {demo['snr_grown']:.9f}")
    print(f"      SNR after /{demo['rescale_factor']:.0f} rescale    : {demo['snr_shrunk']:.9f}")
    print(f"      max relative change       : {demo['max_relative_change']:.3e}")
    print("      => the metric is invariant to uniform gradient rescaling, so")
    print("         'SNR did not collapse' is not evidence that gradient")
    print("         magnitude did not collapse.")
    print(f"      (the +1e-12 denominator guard breaks this only once ||std||")
    print(f"       reaches ~1e-12; measured ||std|| here never goes below "
          f"{df.gradient_std_norm.min():.2e})")

    print("\n  (B/D) Cost-model regime: fraction of bars whose turnover falls")
    print("        below smooth_abs's eps, where costs stop being")
    print("        proportional and become quadratic:")
    piv = df.pivot_table(index="tau", values="fs_frac_turnover_below_cost_eps",
                         aggfunc="mean").sort_index(ascending=False)
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n  smooth_clip's Jacobian by tau (1.0 = clip is the identity, so")
    print("  the clip contributes nothing; well below 1.0 = the clip's own")
    print("  temperature is distorting the position map):")
    piv = df.pivot_table(index="tau", values="fs_mean_clip_deriv",
                         aggfunc="mean").sort_index(ascending=False)
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    df = pd.read_csv(MECHANISM_PATH)
    section_provenance(df)
    section_reproduction(df)
    section_regime(df)
    section_mechanism(df)
    section_scaling(df)
    section_per_asset(df)
    section_per_seed(df)
    section_alternatives(df)
    print("\n" + "=" * 78)
    print("End of analysis. See docs/MECHANISM_INVESTIGATION.md for the")
    print("interpretation and the final classification.")
    print("=" * 78)


if __name__ == "__main__":
    main()
