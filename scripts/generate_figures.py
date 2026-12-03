# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Regenerate publication figures from stored experiment results.

Never runs an experiment. Reads results/raw/phase4_tau_sweep.csv (or a
path passed via --results) and writes figures/publication/*.pdf. A
reviewer reproducing a figure needs only this script and the results CSV
already in the repository -- not a rerun of the sweep.

Usage (run as a module, same convention as experiments/*.py, so the
repository root is on sys.path for the analysis/visualization imports):

    python -m scripts.generate_figures --all
    python -m scripts.generate_figures --figure figure_01
    python -m scripts.generate_figures --figure figure_01 figure_08
    python -m scripts.generate_figures --list
"""

from __future__ import annotations

import argparse
import sys

from analysis.loaders import load_phase4_results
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

DEFAULT_RESULTS_PATH = "results/raw/phase4_tau_sweep.csv"
DEFAULT_OUT_DIR = "figures/publication"

_GENERATORS = {
    "figure_01": lambda df, out: figure_01_snr_vs_tau(df, f"{out}/figure_01_snr_vs_tau.pdf"),
    "figure_02": lambda df, out: figure_02_gradient_magnitude_vs_tau(df, f"{out}/figure_02_gradient_magnitude.pdf"),
    "figure_03": lambda df, out: figure_03_gradient_variance_vs_tau(df, f"{out}/figure_03_gradient_variance.pdf"),
    "figure_04": lambda df, out: figure_04_gradient_direction_consistency(df, f"{out}/figure_04_direction_consistency.pdf"),
    "figure_05": lambda df, out: figure_05_faithfulness_vs_tau(df, f"{out}/figure_05_faithfulness.pdf"),
    "figure_06": lambda df, out: figure_06_optimization_behavior_vs_tau(df, f"{out}/figure_06_optimization.pdf"),
    "figure_07": lambda df, out: figure_07_temporal_walkforward(df, f"{out}/figure_07_walkforward.pdf"),
    "figure_08": lambda df, out: figure_08_cross_asset_heatmap(df, f"{out}/figure_08_cross_asset_heatmap.pdf"),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=DEFAULT_RESULTS_PATH, help="path to the results CSV")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="directory for output figures")
    parser.add_argument("--figure", nargs="+", metavar="ID", help="one or more figure IDs, e.g. figure_01")
    parser.add_argument("--all", action="store_true", help="generate every reproducible figure")
    parser.add_argument("--list", action="store_true", help="list the figure registry and exit")
    args = parser.parse_args(argv)

    if args.list:
        for fid, desc in FIGURE_REGISTRY.items():
            print(f"{fid:<12} {desc}")
        return 0

    if not args.figure and not args.all:
        parser.error("pass --figure ID [ID ...], --all, or --list")

    figure_ids = list(_GENERATORS.keys()) if args.all else args.figure
    unknown = [f for f in figure_ids if f not in _GENERATORS]
    if unknown:
        parser.error(f"unknown figure id(s): {unknown}. See --list.")

    df = load_phase4_results(args.results)
    print(f"Loaded {len(df)} rows from {args.results}")

    ok, skipped = [], []
    for fid in figure_ids:
        try:
            path = _GENERATORS[fid](df, args.out_dir)
            print(f"  {fid}: wrote {path}")
            ok.append(fid)
        except NotImplementedError as e:
            print(f"  {fid}: SKIPPED -- {e}")
            skipped.append(fid)

    print(f"\n{len(ok)} figure(s) written, {len(skipped)} skipped (not reproducible from current data).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
