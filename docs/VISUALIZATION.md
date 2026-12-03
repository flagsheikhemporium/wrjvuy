# Visualization architecture

This document explains the research visualization pipeline: how results
flow from experiment to figure, how uncertainty is computed, which figures
are currently reproducible, and which ones need experiment changes this
pipeline deliberately did not make on its own.

## Architecture

```
experiments/phase4_tau_sweep.py   (runs the sweep, computes every metric)
        |
        v  analysis.schema.build_phase4_row / write_phase4_results
results/raw/phase4_tau_sweep.csv   (one row per (symbol, tau, seed) run)
        |
        v  analysis.loaders.load_phase4_results
analysis.loaders / .statistics / .aggregations   (load, summarize, group)
        |
        +--> visualization.publication   (matplotlib+seaborn, vector output)
        |         -> figures/publication/*.pdf
        |
        +--> visualization.interactive   (plotly, filterable/zoomable)
                  -> figures/exploratory/*.html
```

A figure script never re-runs the sweep. `scripts/generate_figures.py`
only reads `results/raw/phase4_tau_sweep.csv` — running the actual
experiment is a separate, explicit step (`python -m
experiments.phase4_tau_sweep`), because it costs real compute time and
should not happen as a side effect of wanting a plot.

`results/processed/` exists for a future derived/cached intermediate (e.g.
a pre-melted long-form table) but is empty right now — nothing in this
pipeline currently needs it, since `analysis.loaders.to_long` computes the
long form on demand from the raw CSV, cheaply enough not to need caching.

## Result schema

Defined once, in `analysis/schema.py`, as `PHASE4_COLUMNS` — the single
source of truth both `write_phase4_results` (writing) and
`load_phase4_results` (reading, which validates against this list and
raises on a mismatch) use. Every row carries:

- **Provenance**: `git_commit`, `run_timestamp_utc`, `experiment`.
- **Condition**: `symbol`, `seed`, `tau`, `relaxation_type`, `optimizer`.
- **Configuration**: `n_steps`, `learning_rate`, `n_snr_subsamples`,
  `snr_window_frac`.
- **Data window**: `train_start_date`/`train_end_date`/`train_n_bars`,
  `test_start_date`/`test_end_date`/`test_n_bars`, `regime`.
- **Outcome metrics**: `train_hard_sharpe`, `train_soft_sharpe`,
  `faithfulness_gap`, `test_hard_sharpe`, `generalization_gap`,
  `gradient_snr`, `gradient_mean_norm`, `gradient_std_norm`, `seconds`.

**Known provenance gap, stated rather than hidden**: there is no content
hash of the cached CSVs in `data/`. Date range and bar count are recorded
as a practical (not cryptographic) proxy for "which data produced this
row" — if `data/BTCUSDT_1d.csv` etc. were ever regenerated with different
contents but the same date range, this schema would not detect that.

**`regime` is always empty.** This project has no market-regime labeling
yet. The column stays in the schema (rather than being added later) so a
future experiment that does add regime labels doesn't need a schema
migration, and so the current absence is visible in the data itself.

## Uncertainty: what's computed and why

Each `(symbol, tau)` cell has **n = 5 seeds**. That's the entire reason
this project doesn't default to standard-error bars: SEM assumes a
sampling distribution close to normal, which is not something 5 samples
can establish. `analysis/statistics.py` computes both:

- **SEM** (`std / sqrt(n)`) — returned for reference/comparison, never
  hidden, but not the default band shown in figures.
- **A percentile bootstrap CI** (`bootstrap_ci`, default 2000 resamples,
  95% level) — the default band. Read as indicative, not as a tight,
  well-calibrated interval; with n=5 a bootstrap CI is itself a
  small-sample estimate, not a free pass around the sample-size problem.

Every `_scatter_seeds_with_summary`-based figure (`visualization/
publication.py`) plots **every individual seed point**, not just the
mean/CI band — with n=5, hiding the raw points behind a summary line would
misrepresent how much is actually known about that cell.

## Publication style

`visualization/styles.py`. Colorblind-safe palette (seaborn `"colorblind"`)
**plus** a distinct marker shape per asset, so figures stay legible in
grayscale printing, not only assuming color survives reproduction.

**No LaTeX distribution is installed on this machine** (checked: no
`latex`/`pdflatex` on `PATH`). Consequences, stated rather than worked
around silently:

- Math labels (`$\tau$`, `$\nabla_\theta L$`, etc.) render via
  matplotlib's built-in mathtext with the Computer-Modern font set
  (`mathtext.fontset: cm`) — visually close to LaTeX, but not real TeX
  typesetting.
- Figures save as **PDF and SVG** (true vector, safe to
  `\includegraphics` into a LaTeX document) rather than PGF — matplotlib's
  PGF backend needs a working TeX install to compute text metrics, which
  isn't available here. If a TeX distribution is installed later, PGF
  export is a small addition to `visualization/publication.py`; claiming
  it works now would be a capability this setup doesn't actually have.
- The TikZ diagrams in `paper/tikz/` (`pipeline.tex`,
  `relaxation-comparison.tex`) are **untested** on this machine for the
  same reason — they're plain TikZ source, standard syntax, but have not
  been compiled here to confirm they typeset correctly. Compile with any
  standard TeX distribution (e.g. `pdflatex pipeline.tex`) before trusting
  them in a paper draft.

## Figure registry

| ID | Figure | Reproducible now? |
|----|--------|--------------------|
| `figure_01` | Gradient SNR vs. tau — the central result | Yes |
| `figure_02` | Gradient magnitude (`mean_norm`) vs. tau | Yes |
| `figure_03` | Gradient variance (`std_norm`) vs. tau | Yes |
| `figure_04` | Gradient directional consistency (`cos(g_i, g_j)`) vs. tau | **No** — needs raw per-subsample gradient vectors, which `gradient_snr_components` computes internally but doesn't persist. See the function's docstring in `visualization/publication.py` for the exact experiment change needed. |
| `figure_05` | Soft/hard faithfulness gap vs. tau | Yes |
| `figure_06` | Optimization behavior (train/test hard Sharpe) vs. tau | Yes |
| `figure_07` | Temporal / walk-forward behavior | **No** — no walk-forward experiment exists yet; every phase uses one chronological 70/30 split. |
| `figure_08` | Symbol x tau heatmap, any metric | Yes |

Calling `figure_04_gradient_direction_consistency` or
`figure_07_temporal_walkforward` raises `NotImplementedError` naming
exactly what's missing, rather than silently returning nothing or
fabricating a plot from unrelated data.

## Reproducing every figure

```bash
# 1. Run the experiment once (real compute; only needed if the CSV
#    doesn't already exist or needs refreshing):
python -m experiments.phase4_tau_sweep

# 2. Regenerate figures from the stored CSV (fast; no experiment re-run):
python -m scripts.generate_figures --all
python -m scripts.generate_figures --figure figure_01
python -m scripts.generate_figures --list      # see the full registry
```

Figures land in `figures/publication/`. The interactive exploration tool
is built the same way, from the same CSV:

```python
from analysis.loaders import load_phase4_results
from visualization.interactive import build_interactive_explorer, save_interactive_html

df = load_phase4_results("results/raw/phase4_tau_sweep.csv")
fig = build_interactive_explorer(df)
save_interactive_html(fig, "figures/exploratory/explore.html")
```

## How figures map to the research question

RQ1 (see the companion research vault,
`01-Research/Quant/Jaxbacktest/Research Questions.md`) asks whether the
temperature/gradient-quality tradeoff from continuous-relaxation
literature holds for deterministic relaxations tested against real market
data. The eight figures were scoped directly against the ten sub-questions
that motivate that question:

1. Does SNR collapse as tau -> 0? -> **Figure 1**
2. Does gradient magnitude collapse? -> **Figure 2**
3. Does gradient variance change? -> **Figure 3**
4. Does gradient direction become more/less consistent? -> **Figure 4**
   (infrastructure only — data doesn't exist yet)
5. Does soft/hard faithfulness improve? -> **Figure 5**
6. Does optimization actually improve? -> **Figure 6**
7. Does the behavior survive different assets? -> **Figures 1–3, 5–6, 8**
   (all split by symbol) and **Figure 8** directly
8. Does it survive different temporal regimes? -> **Figure 7**
   (infrastructure only — no walk-forward experiment exists)
9. Does it survive lower temperatures? -> re-run
   `experiments.phase4_tau_sweep` with `TAUS` extended below `0.001`,
   then regenerate figures from the new CSV — no pipeline change needed.
10. Does the behavior differ between stochastic and deterministic
    relaxation? -> not directly plottable (this project has no stochastic
    relaxation implementation to compare against); addressed narratively
    via the literature comparison in `README.md` and the companion
    vault's `Literature/` notes, and conceptually in
    `paper/tikz/relaxation-comparison.tex`.

## What this pipeline explicitly does not claim

Per the scientific-integrity constraint this pipeline was built under: it
never smooths data to strengthen a trend, never drops a seed or asset to
clean up a plot, never rescales an axis to exaggerate an effect, and shows
every raw observation rather than only a summary line. If a figure
generated from a future re-run contradicts the current reading (SNR rises
then plateaus, no interior-optimum tradeoff in `[0.001, 1.0]`), that
figure should be shown as-is, not adjusted — the project's stated value is
falsification and honest reporting, and this pipeline is built to serve
that, not to make the current hypothesis look better than the data
supports.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
