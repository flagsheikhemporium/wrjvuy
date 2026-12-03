"""Tests for the mechanism analysis layer and its result schema.

The analysis functions decide whether a hypothesis lives or dies, so the
ones that produce the headline numbers are pinned against cases with known
answers: a synthetic power law whose exponent is chosen in advance, a ratio
that is constant by construction, and an invariance that holds exactly.

The schema tests exist for a narrower reason -- to make it impossible for a
mechanism run to overwrite the original sweep's artifact, which is the one
irreversible mistake available in this workflow.

Run from the project root:  pytest tests/test_mechanism_analysis.py -q
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from analysis.mechanism import (
    loglog_slope,
    mechanism_prediction_table,
    per_group_scaling,
    ratio_constancy,
    regime_table,
    snr_scale_invariance_demo,
)
from analysis.schema import (
    PHASE4_COLUMNS,
    PHASE4_MECHANISM_COLUMNS,
    sha256_file,
    write_phase4_mechanism_results,
)


# --------------------------------------------------------------------------
# loglog_slope recovers an exponent it was not told
# --------------------------------------------------------------------------
def test_loglog_slope_recovers_known_exponent():
    x = np.array([1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001])
    for true_exponent in (-1.0, -0.5, 0.25, 2.0):
        y = 3.7 * x ** true_exponent
        fit = loglog_slope(x, y)
        np.testing.assert_allclose(fit["slope"], true_exponent, rtol=1e-9)
        np.testing.assert_allclose(fit["r2"], 1.0, atol=1e-12)
        assert fit["n"] == 7


def test_loglog_slope_drops_nonpositive_points_and_says_so():
    x = np.array([1.0, 0.1, 0.01, 0.001])
    y = np.array([1.0, 10.0, 0.0, -5.0])       # two invalid for a log fit
    fit = loglog_slope(x, y)
    assert fit["n"] == 2
    assert fit["n_dropped"] == 2
    assert np.isnan(fit["slope"])              # n < 3 -> refuses to fit


def test_loglog_slope_is_nan_rather_than_wrong_on_too_few_points():
    fit = loglog_slope(np.array([1.0, 0.1]), np.array([1.0, 2.0]))
    assert np.isnan(fit["slope"])


# --------------------------------------------------------------------------
# The SNR metric's blind spot, demonstrated numerically
# --------------------------------------------------------------------------
def test_snr_is_invariant_to_uniform_gradient_rescaling_at_realistic_magnitudes():
    # This is the property that makes gradient_snr unable to detect the
    # "gradients vanish" failure mode the Phase-4 hypothesis was about.
    # The sweep's measured gradient std norms span ~5e-3 to ~2.7e-1, a
    # factor of about 58. Rescaling by 100x from a base of 1.0 covers that
    # span with room to spare while keeping the denominator ten orders of
    # magnitude above the 1e-12 guard, which is the condition under which
    # the invariance is the exact statement the report relies on.
    out = snr_scale_invariance_demo(scale=100.0, base_magnitude=1.0)
    assert out["max_relative_change"] < 1e-9, out
    np.testing.assert_allclose(out["snr_shrunk"], out["snr_baseline"], rtol=1e-9)
    np.testing.assert_allclose(out["snr_grown"], out["snr_baseline"], rtol=1e-9)


def test_snr_invariance_breaks_only_at_the_epsilon_floor():
    # Stated as a test rather than a footnote: the invariance is not
    # unconditional. Once ||std|| is driven down to the 1e-12 guard the
    # ratio is deflated, so a TOTAL gradient collapse would eventually show
    # up in SNR. That floor is ten orders of magnitude below anything the
    # sweep measured, which is why it does not rescue the metric here.
    out = snr_scale_invariance_demo(scale=100.0, base_magnitude=1.0)
    assert out["eps_floor_relative_change"] > 0.1, out


# --------------------------------------------------------------------------
# Prediction/ratio machinery on data with a known answer
# --------------------------------------------------------------------------
def _synthetic_mechanism_frame(gradient_exponent: float) -> pd.DataFrame:
    """A frame where gradient_mean_norm ~ tau**gradient_exponent and the
    slope amplification is exactly 1/tau, so the mechanism's prediction is
    known in closed form."""
    taus = np.array([1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001])
    rows = []
    for symbol in ("A", "B"):
        for seed in range(3):
            for tau in taus:
                rows.append({
                    "symbol": symbol, "seed": seed, "tau": tau,
                    "gradient_mean_norm": 0.5 * tau ** gradient_exponent,
                    "gradient_std_norm": 0.2 * tau ** gradient_exponent,
                    "gradient_snr": 2.5,
                    "fs_slope_amplification": 1.0 / tau,
                    "fs_mean_sech2": 1.0,
                    "fs_near_boundary_frac": 1.0,
                    "fs_mean_clip_deriv": 1.0,
                    "fs_mean_abs_position": 0.01 / tau,
                    "fs_frac_turnover_below_cost_eps": 0.0,
                    "fs_signal_abs_median": 1e-3,
                    "fs_tau_over_signal_median": tau / 1e-3,
                })
    return pd.DataFrame(rows)


def test_prediction_table_reports_no_error_when_mechanism_holds_exactly():
    # gradient ~ 1/tau is exactly what slope amplification predicts.
    df = _synthetic_mechanism_frame(gradient_exponent=-1.0)
    table = mechanism_prediction_table(df)
    np.testing.assert_allclose(table["prediction_error_factor"].to_numpy(),
                               1.0, rtol=1e-9)
    ratio = table["ratio_obs_over_amp"].to_numpy()
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)


def test_prediction_table_exposes_the_gap_when_mechanism_overpredicts():
    # gradient grows only as tau**-0.2 while the mechanism predicts tau**-1,
    # so at tau=0.001 the mechanism should overpredict by 1000**0.8 ~ 251x.
    df = _synthetic_mechanism_frame(gradient_exponent=-0.2)
    table = mechanism_prediction_table(df)
    smallest = table.loc[table.index.min()]
    np.testing.assert_allclose(smallest["prediction_error_factor"],
                               1000.0 ** 0.8, rtol=1e-9)


def test_ratio_constancy_is_one_for_a_constant_ratio():
    df = _synthetic_mechanism_frame(gradient_exponent=-1.0)
    out = ratio_constancy(df, "gradient_mean_norm", "fs_slope_amplification")
    np.testing.assert_allclose(out["spread_factor"], 1.0, rtol=1e-9)


def test_ratio_constancy_detects_a_non_constant_ratio():
    df = _synthetic_mechanism_frame(gradient_exponent=-0.2)
    out = ratio_constancy(df, "gradient_mean_norm", "fs_slope_amplification")
    np.testing.assert_allclose(out["spread_factor"], 1000.0 ** 0.8, rtol=1e-9)


def test_per_group_scaling_reports_each_group_separately():
    df = _synthetic_mechanism_frame(gradient_exponent=-0.5)
    out = per_group_scaling(df, "symbol", "tau", "gradient_mean_norm")
    assert set(out["symbol"]) == {"A", "B"}
    np.testing.assert_allclose(out["slope"].to_numpy(), -0.5, rtol=1e-9)


def test_regime_table_is_ordered_from_large_tau_to_small():
    df = _synthetic_mechanism_frame(gradient_exponent=-0.5)
    table = regime_table(df)
    taus = table.index.to_numpy()
    assert list(taus) == sorted(taus, reverse=True)
    assert "tau_over_signal_median" in table.columns


# --------------------------------------------------------------------------
# Schema: the mechanism artifact cannot clobber the original
# --------------------------------------------------------------------------
def test_mechanism_writer_refuses_to_overwrite_the_original_sweep():
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "phase4_tau_sweep.csv")
        with pytest.raises(ValueError, match="refusing to write"):
            write_phase4_mechanism_results([], bad)
        assert not os.path.exists(bad)


def test_mechanism_schema_is_a_superset_of_the_original_schema():
    # The two artifacts must stay joinable on shared columns; a shared name
    # that stopped meaning the same thing would silently corrupt any
    # comparison between the runs.
    assert set(PHASE4_COLUMNS).issubset(set(PHASE4_MECHANISM_COLUMNS))
    assert PHASE4_MECHANISM_COLUMNS[:len(PHASE4_COLUMNS)] == PHASE4_COLUMNS


def test_mechanism_schema_has_no_duplicate_columns():
    assert len(PHASE4_MECHANISM_COLUMNS) == len(set(PHASE4_MECHANISM_COLUMNS))


def test_sha256_file_matches_hashlib_and_reports_missing_files():
    import hashlib
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.csv")
        payload = b"date,close\n2024-01-01,100\n"
        with open(p, "wb") as fh:
            fh.write(payload)
        assert sha256_file(p) == hashlib.sha256(payload).hexdigest()
        assert sha256_file(os.path.join(d, "nope.csv")) == "missing"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
