# diffbt — Current State Audit

Reconnaissance only. Written 2026-08-22 against the actual working tree
(not against any prior roadmap's claims). Every factual claim below was
checked directly this session: `git log`/`git status`, filesystem
timestamps, a full read of `paper/main.tex`, `docs/ROADMAP.md`,
`docs/PUBLICATION_ROADMAP.md`, `docs/VISUALIZATION.md`,
`scripts/loss_landscape_3d.py`, `scripts/generate_figures.py`, a live
`pytest tests/ -q` run (152 passed), and a grep for every call site of
`boundary_occupancy_components`. Where a prior document's claim
disagreed with what was actually on disk, the disk wins, and the
disagreement is stated explicitly rather than silently resolved.

No files were created, deleted, or modified by this audit other than
this document.

---

## 1. Executive summary

diffbt is a working, well-tested JAX differentiable backtester (152/152
tests passing, verified live) with one real, honestly-reported empirical
finding: gradient signal-to-noise does **not** collapse as the
relaxation temperature `tau` shrinks toward zero in `[0.001, 1.0]` — it
rises then plateaus, the opposite of what continuous-relaxation
literature (Gumbel-Softmax, Concrete) predicts. That finding rests on
one 105-run sweep (3 assets x 7 tau x 5 seeds), and a plausible
mechanism (`tanh`'s `O(1/tau)` boundary slope) has been proposed but
**not yet verified** — the function that would verify it
(`boundary_occupancy_components`) is written but has zero call sites,
zero test coverage, and is not wired into the results pipeline.

A paper draft (`paper/main.tex`) exists with a real abstract, a stated
central claim, and 7 of 9 figures already embedded — but two Results
subsections are literal unfilled placeholders (direction consistency,
walk-forward), the Discussion and Conclusion sections are empty, the
related-work section doesn't exist as prose (2 bibliography entries
only), and the author fields are placeholder text. `docs/
PUBLICATION_ROADMAP.md`, written a full day after `paper/main.tex`
already existed, asserts "no paper draft exists in any form" — a
concrete, checkable example of a planning document being wrong about
current repository state, which is exactly the failure mode this audit
was commissioned to guard against.

The single most consequential fact for reproducibility and publication
readiness: **the repository has exactly one git commit** (`README.md`
only, 2026-08-06). Every line of the actual framework, every test,
every experiment, every figure, and the paper itself is uncommitted. The
results CSV's `git_commit` provenance column is populated but points at
that same README-only commit for all 105 rows — it cannot actually
identify which version of the code produced which result, because no
version of that code has ever been committed.

---

## 2. Repository state

**Git**: single branch (`main`), single commit
(`91bfb73`, 2026-08-06 18:35 +0530, author
`Saisharathchandranandnetha`, message "Add README", 123 lines of
`README.md` only). No other branches, no remotes beyond `origin/main`
pointing at the same commit, no stash. `git log` on `paper/main.tex` and
`scripts/loss_landscape_3d.py` returns nothing — neither file, nor
anything else in `diffbt/`, `experiments/`, `tests/`, `docs/`,
`analysis/`, `visualization/`, `results/`, or `figures/`, has ever been
committed. `git status` shows `README.md` as modified (in-progress,
uncommitted rewrite — see section 10) and everything else as untracked.

**`.gitignore` is malformed.** Its first block (meant to exclude
`.venv/`, `__pycache__/`, `data/`, editor cruft) is encoded with a
literal space between every character (` V i r t u a l   e n v i r
o n m e n t ...`), which is not valid `.gitignore` syntax. Consistent
with this, a `git status -uall` this session produced dozens of "could
not open directory... Filename too long" warnings while traversing into
`.venv/Lib/site-packages/orbax/...` — meaning git is actually walking
into `.venv` rather than skipping it. Nothing from `.venv` has been
staged or committed (there's only the one commit, and it's just
`README.md`), so no harm has occurred yet, but the ignore file is not
functioning as intended and a future broad `git add -A` would be able to
stage gigabytes of virtualenv binaries. The second block (Ruflo-specific
entries: `.env`, `.claude-flow/data/`, etc.) is plain, correctly-encoded
text — only the original project block is corrupted.

**File chronology** (filesystem mtimes; git provides no history here
since nothing is committed). This is fully consistent with the
narrative `CLAUDE.md` and `docs/ROADMAP.md` already describe, and shows
no evidence of conflicting or overlapping parallel work — each phase's
files land in a clean, non-overlapping time block:

| When | What landed |
|---|---|
| 2026-08-06 | `relaxations.py`, `README.md` (committed), package skeletons |
| 2026-08-17 | `losses.py`, `phase1_ema.py`, `compare_optimizers.py` + tests |
| 2026-08-19 | `data.py`, `backtest.py`, `phase2_portfolio.py`, `phase3_cma_es.py` + tests |
| 2026-08-20 06:16–06:38 | `analysis/`, `visualization/`, `scripts/generate_figures.py`, `docs/VISUALIZATION.md`, `docs/ROADMAP.md`, `paper/tikz/*`, `phase4_tau_sweep.py` + tests |
| 2026-08-20 09:09 | 6 publication figures generated (figures 1,2,3,5,6,8) |
| 2026-08-20 16:07 | `paper/main.tex` (current mtime) |
| 2026-08-20 19:25 | `scripts/loss_landscape_3d.py`, `figure_09_loss_landscape.{pdf,png}` |
| 2026-08-21 16:30 | `docs/PUBLICATION_ROADMAP.md` |

**One unresolved timestamp inconsistency, stated rather than
explained away**: `paper/main.tex`'s own filesystem mtime (16:07) is
*earlier* than `figure_09_loss_landscape.pdf` (19:25), yet the paper's
current content already includes a full "Loss Landscape Visualization"
subsection referencing that exact figure by filename. The file must
therefore have been edited again after 19:25 without its mtime
reflecting that (plausible innocent causes include OneDrive sync
behavior or an editor that preserves mtime on save; this was not
investigated further, per this audit's instruction not to speculate
about authorship or tooling). Whatever the cause, treat the 16:07
timestamp as unreliable for `paper/main.tex` specifically.

**Suspicious root-level files**: 24 zero-byte, untracked files/paths at
repo root (`$(echo`, `'`, `0`, `0)`, `0.0`, `0.0),+,+,+#`, `0.0,`,
`0.0,+,+,+#`, `` 0` ``, `1`, `Next`, `a`, `dict`, `halflife_fast`,
`list[dict]`, `loader`, `long-short`, `not`, `suspicious`, `tau`,
`training`, `use`, `w`, `{d.dates[-1]}`). Every one was checked directly
this session: all are 0 bytes, all untracked, none are directories with
content. These are shell-escaping / heredoc / f-string-fragment
artifacts from prior terminal sessions (e.g. `{d.dates[-1]}` and
`list[dict]` are Python expression fragments that leaked as literal
filenames when a command wasn't quoted correctly). They carry no
content and affect nothing. Safe to delete whenever convenient; this
audit does not delete them.

**`notebooks/`** exists as an empty directory (mentioned nowhere in
`CLAUDE.md`'s architecture list). No content, no significance beyond
"reserved but unused."

**Tool scaffolding** (`.claude/`, `.claude-flow/`, `.agents/`, `.swarm/`,
`agentdb.rvf`, `ruvector.db`): untracked, harness-generated, not project
source — `docs/ROADMAP.md` section 9 already flags these as belonging
in `.gitignore`. Confirmed still untracked and still not ignored
(consistent with the malformed `.gitignore` above).

**No LICENSE, no CI (`.github/` doesn't exist), no packaging metadata**
(`pyproject.toml`/`setup.py`/`setup.cfg` all absent) — all three
confirmed absent by direct filesystem check, all three already correctly
identified as gaps in `docs/PUBLICATION_ROADMAP.md`.

---

## 3. Current capabilities — implemented vs. validated

| Capability | Implemented | Tested | Experimentally validated |
|---|---|---|---|
| Single-asset differentiable backtest (`simulate`, hard/soft) | Yes | Yes | Yes (Phase 1) |
| Multi-asset portfolio backtest (`simulate_portfolio`, sparsemax/softmax) | Yes | Yes | Yes (Phase 2) |
| `jax.lax.scan`-based simulation core | Yes | Yes | Yes |
| Smooth relaxations (`soft_sign`, `smooth_clip`, `smooth_abs`, `smooth_gate`, `smooth_greater`) | Yes | Yes | Yes |
| Sparsemax portfolio allocation | Yes | Yes, incl. direct Jacobian test | Yes — dead zone at `\|S\|=1` empirically hit in ~35-37% of training bars |
| Temperature/tau sweep protocol | Yes | Yes | Yes — 105 runs, 3 assets x 7 tau x 5 seeds |
| Gradient computation end-to-end | Yes | Yes (integration test) | Yes |
| Gradient SNR / magnitude / variance measurement | Yes, incl. decomposition | Yes | Yes — central finding |
| Boundary-occupancy mechanism check (`mean_sech2`, `near_boundary_frac`) | Written | **No test references it** | **No — never called, never run, not in results CSV** |
| CMA-ES baseline (`evosax`) | Yes | Yes | Yes — bimodal result vs. GD |
| Bayesian optimization / PPO-RL baselines | **No** | — | — |
| Long-short portfolios | **No** (explicitly scoped out) | — | — |
| Walk-forward validation | **No** — every phase uses one chronological 70/30 split | — | — |
| Real Binance data ingestion, paginated | Yes | Yes (mocked network) | Yes — 3 real symbols, 1000 bars each |
| Persisted, reproducible experiment results | Only Phase 4 (`results/raw/phase4_tau_sweep.csv`) | — | Phases 1-3 print to stdout only, no stored artifact |
| Automated publication figure generation | Yes, for 6 of 8 registered figures | Yes | Yes |
| Figure 9 (loss landscape) | Yes, standalone script | **No test** | Real data (BTC), narrow scope — see section 8 |
| Interactive exploratory figure (Plotly) | Yes | Yes | Yes |
| Experiment provenance (git commit, timestamp) | Schema field exists | — | **Non-functional** — every row records the same README-only commit (see section 9) |
| Reproducibility from stored CSV alone (no re-run) | Yes, for figures 1,2,3,5,6,8 | Yes | Yes |

---

## 4. Experiment inventory

```
Experiment: Milestone 1.3 — phase1_ema.py
Purpose: prove gradients can train a real strategy end-to-end
Hypothesis: trained EMA crossover beats its own random init OOS
Implementation: continuous half-life reparameterization, Adam, negative Sharpe loss
Dataset: BTCUSDT, 1000 daily bars
Split: single chronological 70/30
Tau: fixed (not swept)
Optimizer: gradient descent (Adam)
Seeds: 5
Metrics: train/test/hard-mode Sharpe
Output artifacts: none persisted (stdout table only)
Result: 0/5 seeds beat random init OOS
Scientific interpretation: root-caused to a train-bull/test-bear regime flip in the single split, not a code defect
Current confidence: high (mechanism confirmed by directly measuring the split's buy-and-hold Sharpe)
Paper relevance: motivates the walk-forward gap flagged as a Limitation

Experiment: Milestone 1.4 — compare_optimizers.py
Purpose: does differentiability buy anything vs. derivative-free search?
Hypothesis: none stated as falsifiable in advance; exploratory comparison
Implementation: GD vs. random search vs. grid, equal evaluation-unit budget
Dataset: BTCUSDT
Split: same single 70/30
Tau: fixed
Optimizer: GD (soft Sharpe) vs. random/grid (hard Sharpe directly)
Seeds: 5
Metrics: train/test/hard-mode Sharpe, wall-clock
Output artifacts: none persisted
Result: no method cleanly wins; GD tightest spread but mediocre; random search widest spread; grid posts best single result this run
Scientific interpretation: no optimizer gets a fair shake from one adverse chronological split
Current confidence: high, but conclusion is scoped to "no clean winner under this split," not a general claim
Paper relevance: not yet cited in paper/main.tex

Experiment: Phase 2 — phase2_portfolio.py
Purpose: multi-asset generalization of Phase 1 under sparsemax allocation
Hypothesis: none pre-registered; extends Phase 1 to a portfolio setting
Implementation: per-asset EMA crossover (vmapped), simulate_portfolio, sparsemax
Dataset: BTCUSDT + ETHUSDT + SOLUSDT, 988 common bars
Split: single chronological 70/30
Tau: n/a (sparsemax has no tau)
Optimizer: GD
Seeds: 5
Metrics: train/test Sharpe, sparsemax dead-zone occupancy
Output artifacts: none persisted
Result: 5/5 beat random init (low bar — random init is catastrophic); test Sharpe still solidly negative; dead zone (|S|=1) hit in 35-37% of training bars every seed
Scientific interpretation: same regime shift as Milestone 1.3, now hitting all 3 assets at once because they moved together in this window
Current confidence: high for the regime-shift explanation; unresolved whether the dead zone independently worsens learning (needs a softmax ablation, not done)
Paper relevance: not yet cited in paper/main.tex; the sparsemax dead-zone finding is a candidate Discussion point

Experiment: Phase 3 — phase3_cma_es.py
Purpose: derivative-free baseline (CMA-ES) vs. gradient descent
Hypothesis: CMA-ES should win on this low-dimensional (3-param) problem
Implementation: evosax CMA_ES ask/tell, same evaluation-unit budget as Milestone 1.4
Dataset: BTCUSDT
Split: single 70/30
Tau: n/a (CMA-ES trains hard-mode directly)
Optimizer: CMA-ES, unbounded then bounded to GD's box
Seeds: 5
Metrics: hard-mode test Sharpe
Output artifacts: none persisted
Result: unbounded run's apparent win was an exploit (near-static position from an absurd half-life, minimizing cost drag); bounded re-run is bimodal (3/5 seeds -> +0.842, 2/5 -> -0.172) vs. GD's single consistent optimum every seed
Scientific interpretation: CMA-ES explores more of the landscape (for better or worse); "CMA-ES wins" is too simple a summary
Current confidence: high for the exploit diagnosis (verified by inspecting actual position series); open whether the two CMA-ES optima are both genuine or a 5-seed artifact
Paper relevance: not yet cited in paper/main.tex

Experiment: Phase 4 — phase4_tau_sweep.py (the centerpiece)
Purpose: test whether faithfulness/gradient-SNR trade off, producing an interior-optimum tau
Hypothesis: SNR collapses as tau -> 0 (from stochastic-relaxation literature); faithfulness improves as tau -> 0; the two should conflict
Implementation: EMA crossover x simulate(), gradient SNR via block-resampled contiguous sub-windows
Dataset: BTCUSDT, ETHUSDT, SOLUSDT
Split: single chronological 70/30, each asset independently
Tau values: 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001 (log-spaced)
Optimizer: Adam, 250 steps
Seeds: 5 (0-4)
Metrics: faithfulness gap, gradient SNR (+ magnitude/variance decomposition), train/test hard Sharpe, generalization gap
Output artifacts: results/raw/phase4_tau_sweep.csv (105 rows) — the only phase with a persisted artifact
Result: faithfulness gap shrinks (not monotonically) as tau->0; gradient SNR does NOT collapse — rises 1.72 to a 2.9-3.6 plateau; optimization success improves monotonically; generalization gap small on average but BTC alone reproduces Milestone 1.3's poor result while ETH/SOL generalize much better at identical tau
Scientific interpretation: the roadmap's own central hypothesis is falsified within [0.001, 1.0] — none of the four quantities gets worse as tau shrinks
Current confidence: high for the falsification itself (bit-exact reproduction of Milestone 1.3's BTC numbers at tau=0.1 checked before trusting anything else); the proposed O(1/tau) boundary-slope mechanism is a hypothesis "consistent with" the numbers, not independently verified (see section 6)
Paper relevance: this IS the paper's central claim (Figures 1,2,3,5,6,8)

Experiment: Loss landscape visualization — scripts/loss_landscape_3d.py
Purpose: illustrate why hard-mode is unoptimizable and soft-mode isn't
Hypothesis: none — a visualization, not a hypothesis test
Implementation: 100x100 grid over (raw_gap, raw_scale) at fixed log_hl_fast=log(15), evaluated under hard/tau=1.0/tau=0.01
Dataset: BTCUSDT train split only
Split: train only (no test-set use)
Tau values: 2 of the 7 swept (1.0, 0.01)
Optimizer: none (grid evaluation, not training)
Seeds: n/a (deterministic grid)
Metrics: Sharpe surface (visual only, no summary statistic extracted)
Output artifacts: figure_09_loss_landscape.{pdf,png}
Result: hard surface is visibly piecewise-constant/flat; soft surfaces show a smooth gradient path
Scientific interpretation: qualitative confirmation of the framework's founding premise, on real (not synthetic) data — but single-asset, single 2D slice of a 3D parameter space, no new quantitative claim
Current confidence: high for what it shows (a real, non-cherry-picked grid evaluation); low relevance as independent evidence beyond what Figures 1-3 already establish numerically
Paper relevance: already embedded in paper/main.tex's Results section, but generated by a script outside the tracked figure registry (see section 8)
```

---

## 5. Evidence map

| Question / Claim | Current status | Evidence | Confidence | Missing evidence |
|---|---|---|---|---|
| Gradient SNR collapses as tau→0 (literature default) | Falsified in [0.001, 1.0] | Phase 4, 105 runs, bit-exact sanity check against Milestone 1.3 | High, within tested range | tau below 0.001; a second dataset/strategy family |
| Faithfulness gap shrinks as tau→0 | Supported, non-monotonic | Phase 4 per-tau table | High | — |
| Optimization success improves as tau→0 | Supported | Phase 4 per-tau table | High | — |
| Boundary-slope (`O(1/tau)`) mechanism explains SNR growth | Proposed, plausible | Consistent with `tanh` derivative math and observed magnitude/variance growth | **Hypothesis only** | `boundary_occupancy_components` has never been run, tested, or persisted |
| BTC generalizes worse than ETH/SOL at same tau | Observed, unexplained | Phase 4 per-asset breakdown | Medium (real effect, no mechanism) | Position-sign investigation during test period — not done |
| Sparsemax dead zone is real | Confirmed | Direct Jacobian test (`1e-10` exact zero at `|S|=1`); hit in 35-37% of Phase 2 training bars | High | Whether it independently harms generalization vs. regime shift alone — needs a softmax ablation, not done |
| tau acts as an implicit regularizer against overfitting | Not testable in this run | Cross-asset average launders BTC's overfitting against ETH/SOL's non-overfitting | Low / inconclusive | Per-asset regularization test, or a strategy family that overfits more uniformly |
| Framework generalizes beyond EMA crossover | Untested | All 4 phases use the same EMA-crossover signal family | Unknown | A second strategy family (e.g. a small neural signal generator, already flagged in `docs/ROADMAP.md` section 5 as needed for the CMA-ES `O(n^2)` argument too) |
| Results hold beyond one chronological split | Untested | Every phase uses one 70/30 split | Low | Walk-forward protocol — explicitly not built anywhere in the repo |
| Loss landscape (Figure 9) supports the paper's premise | Supported, qualitatively | Real BTC-train grid evaluation, hard vs. soft | Medium (illustrative, single asset/slice) | Not generalized across assets or the full tau sweep |

---

## 6. Scientific findings, stated at the right confidence level

**Falsified**: the textbook stochastic-relaxation tradeoff (SNR collapses
as tau→0) does not hold for this deterministic-relaxation, real-market-
data setup, anywhere in `[0.001, 1.0]`. This is the paper's one solid,
falsifiable, already-collected result.

**Proposed mechanism, not yet confirmed**: `tanh(x/tau)`'s derivative is
`(1/tau)*sech^2(x/tau)`, `O(1/tau)` near the decision boundary. The
hypothesis is that enough EMA-crossover signal mass sits near zero for
this amplification to dominate the narrowing boundary region, growing
both gradient mean-norm (~100x) and std-norm (~57x) together as tau
shrinks from 1.0 to 0.001. This is consistent with the observed
decomposition but **the direct test — measuring `mean_sech2` /
`near_boundary_frac` per tau and correlating against the recorded
gradient norms — has never been executed.** The function exists
(`experiments/phase4_tau_sweep.py:155`, `boundary_occupancy_components`)
but has no call site anywhere in the repository, no test in
`tests/test_phase4_tau_sweep.py`, and no column in `results/raw/
phase4_tau_sweep.csv`'s schema. This is currently a narrative fitted to
the numbers after the fact, not an independently verified mechanism —
and both `docs/ROADMAP.md` and `docs/PUBLICATION_ROADMAP.md` already say
this plainly; this audit confirms it is still true today.

**Open, not investigated**: why BTC's trained strategy generalizes far
worse than ETH/SOL's at identical tau, despite all three assets
individually showing the same bull-train/bear-test regime flip. A
plausible mechanism (BTC collapses toward the same long-biased momentum
pattern Milestone 1.3 found; ETH/SOL don't) is stated in `docs/
ROADMAP.md` section 6 as "plausible... not verified," and no code
anywhere checks trained position signs during the test window per
asset.

**Illustrative, not additional quantitative evidence**: Figure 9 (loss
landscape) shows real gradient behavior on real data, but at one asset,
one 2D slice of a 3-parameter space, and 2 of 7 tau values. It supports
the intuition Figures 1-3 already establish numerically; it does not
extend or independently test that finding.

---

## 7. Open scientific questions (ranked by how much they block the paper)

1. Is the `O(1/tau)` boundary-slope mechanism actually what's happening?
   (`boundary_occupancy_components` needs to be wired into the sweep,
   run, and its output correlated against `gradient_mean_norm`.)
2. Why does BTC generalize worse than ETH/SOL at identical tau?
3. Does the SNR plateau eventually turn over below `tau=0.001`, or is
   the growth unbounded?
4. Does any of this hold under a walk-forward protocol instead of one
   chronological split — the single most likely reviewer objection at
   any venue above a workshop, per `docs/PUBLICATION_ROADMAP.md`.
5. Does the sparsemax dead zone independently degrade Phase 2
   generalization, separate from the shared regime-shift effect?
6. Does any of this generalize beyond the EMA-crossover signal family?

---

## 8. Figure inventory

| Figure | Exists | Generated from real data | Registered in `scripts/generate_figures.py` | In `docs/VISUALIZATION.md` registry | Used in paper | Status |
|---|---|---|---|---|---|---|
| figure_01 (SNR vs tau) | Yes | Yes | Yes | Yes | Yes | Reproducible from stored CSV |
| figure_02 (gradient magnitude) | Yes | Yes | Yes | Yes | Yes | Reproducible |
| figure_03 (gradient variance) | Yes | Yes | Yes | Yes | Yes | Reproducible |
| figure_04 (direction consistency) | **No** | — | Yes (raises `NotImplementedError`) | Yes, marked "No" | Placeholder text only | Correctly refuses — needs per-subsample gradient vectors not currently persisted |
| figure_05 (faithfulness gap) | Yes | Yes | Yes | Yes | Yes | Reproducible |
| figure_06 (optimization behavior) | Yes | Yes | Yes | Yes | Yes | Reproducible |
| figure_07 (walk-forward) | **No** | — | Yes (raises `NotImplementedError`) | Yes, marked "No" | Placeholder text only | Correctly refuses — no walk-forward experiment exists |
| figure_08 (cross-asset heatmap) | Yes | Yes | Yes | Yes | Yes | Reproducible |
| figure_09 (loss landscape) | Yes (PDF+PNG) | Yes (BTC train grid) | **No** — generated by standalone `scripts/loss_landscape_3d.py`, not in `_GENERATORS`/`FIGURE_REGISTRY` | **No** — absent from the registry table entirely | Yes | Exists and is used, but sits **outside** the documented reproducibility pipeline; `docs/VISUALIZATION.md`'s "a reviewer needs only this script and the CSV" claim does not currently cover it |
| exploratory `explore.html` | Yes | Yes | n/a (separate interactive path) | Documented separately | No | Working, real data |

Figure 9's exclusion from the registry is not necessarily a defect —
it's a different kind of figure (a grid evaluation, not a statistic
over the sweep's stored rows) — but it means the paper currently
contains one figure whose regeneration path is undocumented and
untested, alongside six that are fully reproducible and two that
correctly refuse.

---

## 9. Test and reproducibility state

**Verified live this session**: `pytest tests/ -q` → **152 passed, 0
failed**, 85 seconds, 7 warnings (all `scienceplots`/matplotlib
deprecation notices, not failures). This confirms the number both
`CLAUDE.md` and `docs/PUBLICATION_ROADMAP.md` already claimed — it was
checked directly rather than taken on faith.

**"152 tests pass" is not the same as "the scientific conclusions are
validated."** Reading the actual test files (per `docs/ROADMAP.md`'s own
descriptions, confirmed by their content): the suite checks shape
correctness, known-value cases, gradient finiteness/non-zero-ness,
degenerate-input handling, and `tau→0` convergence of relaxations — all
software-correctness properties. The scientific claims (SNR does not
collapse; faithfulness improves; BTC generalizes worse than ETH/SOL) rest
entirely on the single 105-run Phase 4 sweep's numbers, with n=5 seeds
per cell and a percentile bootstrap CI that `docs/VISUALIZATION.md`
itself describes as "indicative, not tight." No test asserts anything
about the sweep's scientific conclusions — nor should one; that's not
what unit tests are for. The distinction is worth holding precisely: 152
tests validate that the code computes what it claims to compute, not
that the one experiment it was run on generalizes.

**Reproducibility, checked point by point:**
- Dataset acquisition: documented and real (Binance, no API key,
  paginated download); 3 real CSVs cached (`data/{BTC,ETH,SOL}USDT_1d.csv`,
  1000 bars each) — confirmed present.
- Seeds: fixed and reported (0-4) for every phase.
- Environment: `requirements.txt` pins `jax==0.10.2`, documents a
  Windows-specific `evosax`/`flax` install workaround.
- Figure regeneration: `scripts/generate_figures.py` reads only the
  stored CSV, never re-runs the sweep — confirmed by reading the script
  directly (no experiment import, no training call).
- **Git-commit provenance is broken in practice.** `results/raw/
  phase4_tau_sweep.csv`'s schema includes a `git_commit` column by
  design (`analysis/schema.py`), and it is populated — but every one of
  the 105 rows records the same value, `91bfb730...`, which is the
  commit that added only `README.md`. Since none of `diffbt/`,
  `experiments/`, or `analysis/` has ever been committed, this field
  cannot actually answer "which version of the code produced this row"
  — it currently just says "whatever HEAD was, which never changed."
  This is a real, concrete reproducibility gap, not a hypothetical one.
- **Phases 1-3 have no persisted artifacts at all.** Only Phase 4 writes
  to `results/raw/`; the EMA, portfolio, and CMA-ES experiments print
  their tables to stdout and nothing is saved. Reproducing their exact
  reported numbers requires re-running the scripts (they are
  deterministic given the fixed seeds, so this should work, but there is
  currently no stored artifact to check a re-run against).
- No CI exists to catch a regression before it's noticed by hand.

**What would block a fresh researcher from a clean end-to-end
reproduction today**: nothing structural — the data, code, and one
persisted CSV are all present and the figure-generation path is
genuinely re-runnable from that CSV alone. The blockers are (a) no
public repo to clone from (single local commit, never pushed beyond
`Add README`, per `docs/PUBLICATION_ROADMAP.md`'s own note about
`Saisharathchandranandnetha/QuantFlow`), and (b) the commit-provenance
field being non-functional, so "reproduce exactly this row" can't be
tied to a specific code version even locally.

---

## 10. Paper state

**Status: experimental / partial draft — well past outline stage, not
close to submission-ready.**

Reading `paper/main.tex` directly (219 lines):

**Correctly supported by current evidence:**
- Abstract's central claim (SNR does not collapse, rises and plateaus) —
  matches Phase 4's numbers exactly.
- Introduction's framing of the textbook tradeoff and the gap being
  tested.
- Framework section's description of `jax.lax.scan` and shared
  hard/soft accounting — matches `diffbt/backtest.py`'s actual design
  invariant.
- Relaxations section's deterministic-vs-stochastic distinction —
  accurate; the repo genuinely has no stochastic relaxation to compare
  against (correctly not overclaimed).
- Results section for Figures 1, 2, 3, 5, 6, 8 — all reproducible from
  stored data, captions match what the figures actually show.

**Explicit unfilled placeholders (verbatim in the source, not summarized):**
- Experimental Setup: `[SPACE LEFT INTENTIONALLY BLANK: We will detail
  the exact hyperparameters, block-resampling methodology, and the
  CMA-ES baseline configuration here in the final draft.]`
- §4.2 Directional Gradient Consistency: `[PLACEHOLDER FOR FIGURE 4...]`
  — matches Figure 4's genuine non-existence (section 8).
- §4.4 (unlabeled) Temporal Walk-Forward Validation:
  `[PLACEHOLDER FOR FIGURE 7...]` — matches Figure 7's genuine
  non-existence.
- Discussion: entirely `[SPACE LEFT INTENTIONALLY BLANK]` — no
  discussion of deterministic-vs-stochastic implications, the sparsemax
  dead zone, or the BTC/ETH/SOL asymmetry exists yet, despite all three
  being documented findings elsewhere in the repo.
- Conclusion: entirely `[SPACE LEFT INTENTIONALLY BLANK]`.
- Author block: literal `Author Name` / `author@example.com` / `Co-Author
  Name` — not filled in.
- Bibliography: 2 entries only (Jang 2017, Paulus 2020) — no related-work
  prose section exists; `docs/PUBLICATION_ROADMAP.md` already flags this
  as needed before Tier 2 submission.

**Missing entirely, not just unfilled:**
- Any mention of Phases 1-3's findings (regime-shift generalization
  gap, sparsemax dead zone, CMA-ES bimodality) — the paper as it stands
  is scoped only to the Phase 4 tau-sweep result.
- A reproducibility / limitations statement (single chronological
  split, 3 assets, one strategy family) as explicit prose, though it is
  well-documented elsewhere in the repo.
- Any citation of `docs/PUBLICATION_ROADMAP.md`'s planned related-work
  expansion (differentiable simulation/robotics literature).

**A documented inconsistency worth flagging on its own**:
`docs/PUBLICATION_ROADMAP.md` (written 2026-08-21, a full day after
`paper/main.tex` first appeared) states plainly: *"No paper draft exists
in any form — abstract, intro, methodology, results write-up,
figures-in-context. Everything so far is code, experiment output, and
planning documents."* This is factually incorrect against the repo as
it stood at the time that document was written — `paper/main.tex`
already had an abstract, four populated sections, and 6 embedded
figures. Whether this reflects the writing session not checking
`paper/` before writing that line, or some other cause, is not
something this audit speculates about — but the disagreement itself is
worth carrying forward: **treat `docs/PUBLICATION_ROADMAP.md`'s
"current state" section as unverified against the paper specifically,
even though its release-checklist content (LICENSE, CI, PyPI, JOSS) is
independently confirmed accurate by this audit.**

**Likely reviewer attacks, if submitted as-is**: the two placeholder
figures, the empty Discussion/Conclusion, the single chronological
split (already self-identified as the top risk in `docs/
PUBLICATION_ROADMAP.md`), the thin related-work section, and the lack
of any second strategy family to check the finding isn't EMA-crossover-
specific.

---

## 11. Framework state

```
Core scientific engine       diffbt/{relaxations,data,backtest,losses}.py
  Maturity: stable, complete for its current scope, 100% test-covered
  Debt: precision policy (jax_enable_x64) is per-file, not centralized
  (docs/ROADMAP.md section 7, confirmed still true — no diffbt/__init__.py
  precision handling exists in the current package)

Research experiment layer    experiments/*.py
  Maturity: 4 complete phases, one shared strategy family (EMA crossover)
  Debt: no persisted output for phases 1-3; long-short, Bayesian
  optimization, PPO/RL all absent as designed gaps, not oversights

Analysis layer                analysis/{schema,loaders,statistics,aggregations}.py
  Maturity: complete for its one consumer (Phase 4's CSV)
  Debt: schema has a `regime` column that is always empty (by design,
  reserved for a future feature); `git_commit` column present but
  non-functional given the empty commit history (section 9)

Visualization layer            visualization/{styles,publication,interactive}.py
  Maturity: 6 of 8 registered figures reproducible; 2 correctly refuse
  Debt: no LaTeX on this machine, so math labels use matplotlib
  mathtext rather than real TeX (documented honestly in
  docs/VISUALIZATION.md, not hidden)

Publication layer              paper/main.tex, paper/tikz/*.tex
  Maturity: partial draft (section 10)
  Debt: TikZ diagrams are untested — never compiled on this machine
  (no LaTeX installed, per docs/VISUALIZATION.md, confirmed)

Packaging/public release layer  (does not exist)
  Maturity: none — no LICENSE, no pyproject.toml, no CI, not pushed
  publicly beyond the one README commit
```

**Is diffbt currently a research prototype, a reusable framework, or
between the two?** A research prototype with a clean, well-factored
core library (`diffbt/__init__.py` exports a genuinely minimal, sane
public API — relaxations, both backtest configs/simulators, all six
loss metrics, both data loaders). The core (`diffbt/`) is close to
framework-quality already; the research layers around it
(`experiments/`, `analysis/`, `visualization/`) are correctly
application-specific and not designed for reuse. `docs/
PUBLICATION_ROADMAP.md`'s own packaging plan (ship only `diffbt/` to
PyPI, not the research layers) matches what's actually in the code —
this is a case where a planning document's judgment is well-calibrated
to the repo's real structure.

---

## 12. Publication readiness

Not close to submission-ready at any tier. Against `docs/
PUBLICATION_ROADMAP.md`'s own three-tier plan (arXiv floor / workshop /
stretch conference), current position:

- **Tier 1 (arXiv floor)**: boundary-occupancy verification not done;
  paper draft has 2 empty major sections (Discussion, Conclusion) and 2
  placeholder figures; no LICENSE.
- **Tier 2 (workshop/ICAIF)**: additionally needs the BTC/ETH/SOL
  investigation and a real related-work section — neither started.
- **Tier 3 (stretch)**: walk-forward, long-short, a second optimizer
  baseline, more assets, sub-0.001 tau — none started, and per `docs/
  PUBLICATION_ROADMAP.md`'s own honest assessment, this is "a second
  paper's worth of work."

The repo also isn't public (one local commit), which blocks the
code-availability link any of these tiers would want at submission
time, independent of the paper's own completeness.

---

## 13. Risks

- **The mechanism story (boundary-slope / `O(1/tau)`) could be wrong.**
  It is currently a narrative fitted to observed numbers after the
  fact. If `boundary_occupancy_components` is finally run and doesn't
  correlate with the gradient-norm growth, the paper's explanatory
  section has nothing to fall back on except "we observed X and don't
  know why."
- **Single chronological split is the paper's most exposed surface.**
  Every phase depends on it; walk-forward doesn't exist anywhere in the
  codebase yet, and it's explicitly the top concern in `docs/
  PUBLICATION_ROADMAP.md`.
- **Single strategy family (EMA crossover) across all 4 phases.** The
  central falsification could be specific to this signal's boundary-mass
  distribution near zero, not a general property of deterministic
  relaxations.
- **`.gitignore` is broken and nothing is committed.** Low current
  harm (only a README is committed), but a careless `git add -A` before
  this is fixed risks staging the entire `.venv`.
- **Documentation drift is already observed, not just a theoretical
  risk** — `docs/PUBLICATION_ROADMAP.md`'s "no paper draft exists"
  claim (section 10) and the in-progress `README.md` rewrite's "125
  tests passing" claim (actual, verified: 152) are both concrete,
  already-occurred instances. Any future planning built on top of
  either document without re-verification would inherit stale numbers.
- **Provenance can't currently distinguish experiment versions.** If
  the sweep is re-run after any code change, the new CSV's
  `git_commit` column will still just say `91bfb73` unless the code
  gets committed first.

---

## 14. Next actions

```
Priority: P0
Action: Fix the .gitignore encoding and commit a real baseline
  (diffbt/, experiments/, tests/, analysis/, visualization/, docs/,
  paper/, results/, figures/, data/ as appropriate).
Why: everything downstream of "reproducible" and "citable commit
  provenance" depends on this existing; currently even the CSV's own
  provenance field is meaningless.
Depends on: nothing.
Expected scientific value: none directly.
Expected engineering value: high — unblocks provenance, CI, and any
  public push.
Blocks publication?: yes, indirectly (code-availability link, honest
  provenance).
Estimated difficulty: low.

Priority: P0
Action: Run boundary_occupancy_components across the existing tau
  sweep, persist mean_sech2/near_boundary_frac per (symbol, tau, seed),
  and check the correlation against gradient_mean_norm.
Why: this is the difference between "plausible narrative" and
  "verified mechanism" for the paper's one explanatory section.
Depends on: nothing (function already exists).
Expected scientific value: high — either confirms the mechanism or
  forces an honest "mechanism unknown" framing, both real outcomes.
Expected engineering value: low.
Blocks publication?: yes, for any tier above arXiv-floor-with-caveats.
Estimated difficulty: low-medium (wiring + one re-run of the sweep).

Priority: P0
Action: Write the paper's Discussion and Conclusion sections from
  material that already exists in docs/ROADMAP.md (sparsemax dead zone,
  CMA-ES bimodality, BTC/ETH/SOL asymmetry) rather than leaving them
  blank.
Why: these findings are already collected and confirmed; the paper is
  the only place they're missing.
Depends on: nothing.
Expected scientific value: none new (synthesis, not new evidence).
Expected engineering value: none.
Blocks publication?: yes — a paper cannot submit with empty sections.
Estimated difficulty: low.

Priority: P1
Action: Investigate why BTC generalizes worse than ETH/SOL at
  identical tau (position-sign check during the test window).
Why: it's an open, flagged question in three separate documents
  already; leaving it unexplained is a likely reviewer question.
Depends on: nothing new to build — needs analysis of already-trained
  parameters' sign behavior.
Expected scientific value: medium-high.
Expected engineering value: low.
Blocks publication?: yes, for Tier 2.
Estimated difficulty: medium.

Priority: P1
Action: Decide figure_09's status explicitly — either fold
  loss_landscape_3d.py into the tracked figure registry/pipeline (with
  a schema/loader for grid data) or document in docs/VISUALIZATION.md
  why it's intentionally outside it.
Why: right now it's used in the paper but undocumented in the registry
  — an inconsistency between what the paper cites and what the
  pipeline promises to reproduce.
Depends on: nothing.
Expected scientific value: none.
Expected engineering value: medium (closes a documentation gap).
Blocks publication?: no, but a reviewer or JOSS assessor could flag it.
Estimated difficulty: low.

Priority: P1
Action: Reconcile docs/PUBLICATION_ROADMAP.md's "no paper draft
  exists" line and README.md's in-progress "125 tests passing" claim
  against actual repo state (152 tests, existing paper draft).
Why: both are now-confirmed-stale claims sitting in checked-in-style
  planning docs; leaving them will mislead the next session that trusts
  them without re-verifying.
Depends on: nothing.
Expected scientific value: none.
Expected engineering value: low, but prevents compounding drift.
Blocks publication?: no.
Estimated difficulty: low.

Priority: P2
Action: Add a LICENSE (MIT, per docs/PUBLICATION_ROADMAP.md's own
  reasoning) and push the repo publicly.
Why: needed for JOSS and for a code-availability link at any
  submission tier, but not needed before the scientific gaps above are
  closed.
Depends on: the P0 commit-baseline action above.
Expected scientific value: none.
Expected engineering value: medium.
Blocks publication?: yes, eventually, but not urgently.
Estimated difficulty: low.

Priority: P2
Action: Persist Phases 1-3's results to results/raw/ the same way
  Phase 4 already does, for consistency and so re-runs can be checked
  against a stored baseline.
Why: currently only Phase 4 has a stored artifact; the others rely on
  stdout and re-running to reproduce exact numbers.
Depends on: nothing.
Expected scientific value: low (numbers are already known and
  documented).
Expected engineering value: medium.
Blocks publication?: no.
Estimated difficulty: low.

Priority: DEFER
Action: Walk-forward validation across all phases.
Why: correctly identified everywhere already as the top Tier 3 item —
  real, necessary work, but it is a second experimental campaign, not a
  quick fix, and shouldn't be started before the P0 mechanism
  verification and paper-completion items above.
Depends on: deciding the paper's actual target tier first.
Expected scientific value: high, eventually.
Blocks publication?: only for Tier 3.
Estimated difficulty: high.

Priority: DEFER
Action: Long-short portfolios, Bayesian optimization / PPO-RL
  baselines, more than 3 assets, tau below 0.001.
Why: all four are explicitly Tier-3/second-paper scope per docs/
  PUBLICATION_ROADMAP.md's own recommendation; none blocks the paper
  this repo is actually positioned to write now.
Depends on: Tier 2 submission decision.
Blocks publication?: no, at the recommended target tier.
Estimated difficulty: high (each is a real sub-project).
```

---

## 15. Do-not-do-yet list

- **Do not generalize the framework's public API or packaging beyond
  `diffbt/` yet** (e.g. don't start designing a plugin system for
  strategies/relaxations). The core is stable at its current scope;
  premature generalization before the mechanism question is resolved
  risks locking in abstractions around a finding that might still
  change shape.
- **Do not add Bayesian optimization, PPO/RL, or more optimizer
  baselines yet.** Correctly scoped as Tier 3 already; none of them
  affects whether the Phase 4 falsification holds up.
- **Do not expand past 3 assets yet.** Adding assets before the
  BTC/ETH/SOL asymmetry is understood just adds more unexplained
  heterogeneity to average over.
- **Do not implement long-short portfolios yet.** Explicitly scoped out
  twice already (Phase 2 and the publication roadmap) for the same good
  reason: no specified projection exists, and inventing one now would
  ship an untested economic model under time pressure.
- **Do not polish the paper's prose, formatting, or venue-specific
  template yet.** The Discussion/Conclusion are empty and two figures
  don't exist — formatting a draft that's still missing sections is
  wasted motion.
- **Do not set up CI, PyPI packaging, or JOSS materials yet.** All are
  correctly sequenced in `docs/PUBLICATION_ROADMAP.md` as coming after
  a real paper draft and a public repo, neither of which is ready.
- **Do not delete the 24 zero-byte junk files or the malformed
  `.gitignore` as part of unrelated work** — harmless either way, but
  fixing `.gitignore` is bundled with the P0 commit-baseline action
  above, not a standalone cleanup task to do in passing.
- **Do not treat `docs/PUBLICATION_ROADMAP.md`'s "current state"
  section (§1) as authoritative for the paper's existence going
  forward** — it's demonstrably stale on that one point; its checklist
  content is otherwise sound and still useful.

---

## 16. Recommended next milestone

Close the loop on Phase 4's mechanism before writing another word of
paper prose: wire `boundary_occupancy_components` into a real re-run of
the tau sweep, persist `mean_sech2`/`near_boundary_frac` per row, and
look at whether they actually track `gradient_mean_norm` the way the
hypothesis predicts. That result — confirmed or refuted — is what turns
Figure 1-3's falsification from "an anomaly we have a story about" into
"an anomaly we understand," and it's the one piece of work that both the
Discussion section and any reviewer's first question depend on. Commit
a real git baseline before or alongside this, since the next
experiment's provenance should actually mean something this time.

---

## 17. Final checkpoint

**If we stopped coding today, what is diffbt already capable of
demonstrating scientifically, and what single piece of evidence would
most increase the strength of the project next?**

Today, diffbt can demonstrate — with real market data, a tested
codebase, and a 105-run sweep that already survived one bit-exact
sanity check against an earlier independent result — that gradient
signal-to-noise does not collapse as a deterministic relaxation's
temperature shrinks toward zero, contradicting the standard intuition
carried over from stochastic relaxation literature; that is a genuine,
falsifiable, already-collected finding, not a promise. What it cannot
yet demonstrate is *why*: the one piece of evidence that would most
increase the project's strength is running the already-written
boundary-occupancy measurement against the already-collected sweep data
and seeing whether `mean_sech2` actually tracks the observed gradient-
norm growth — a small amount of work standing between a plausible story
and a verified mechanism.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
