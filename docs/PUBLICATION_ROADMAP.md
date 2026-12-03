# diffbt — Publication Roadmap

Tracks two related but distinct tracks: **publishing the research paper**
and **releasing the framework as usable software**. Both are checklists
against real, current state — nothing here is checked off until it's
actually true. See `docs/ROADMAP.md` for the experimental/technical
roadmap this depends on; this file doesn't duplicate that detail, only
tracks what each publication tier needs from it.

Last updated: 2026-08-20.

---

## 1. Current state, stated plainly

**What's real and done:**
- Phases 1-4 complete: single-asset EMA (Phase 1), multi-asset portfolio
  with sparsemax (Phase 2), CMA-ES baseline (Phase 3), the tau sweep
  (Phase 4) — 152/152 tests passing, all on real Binance BTC/ETH/SOL data.
- One genuine, falsifying finding: the roadmap's own central hypothesis
  (faithfulness/gradient-SNR tradeoff producing an interior-optimum tau)
  does not hold in `[0.001, 1.0]`.
- A mechanistic explanation in progress: gradient magnitude and variance
  both *grow* as tau shrinks (not shrink, as the literature's default
  intuition predicts for saturating relaxations) — traced to
  `tanh(x/tau)`'s `O(1/tau)` local slope near the decision boundary. The
  boundary-occupancy measurement that would confirm this directly is
  started but not yet finished (see `docs/ROADMAP.md` section 6).
- A full research visualization pipeline (`analysis/`, `visualization/`,
  `scripts/generate_figures.py`) producing 6 of 8 registry figures from
  real data, with the other 2 correctly refusing rather than faking
  (see `docs/VISUALIZATION.md`).
- A companion research vault tracking the research question, hypotheses,
  and decisions (`01-Research/Quant/Jaxbacktest/` in the Obsidian vault).

**What's honestly NOT done, that a reviewer would ask about:**
- Walk-forward validation — every phase uses one chronological 70/30
  split. This is the single most likely reviewer objection at any venue
  above a workshop.
- The boundary-occupancy verification itself isn't finished — the
  mechanism is a documented hypothesis, not a confirmed result yet.
- Why BTC generalizes worse than ETH/SOL at identical tau — open.
- Long-short portfolios, Bayesian optimization / PPO-RL baselines — not
  built (Phase 2/3 gaps, orthogonal to the tau-sweep finding).
- No related-work section exists yet beyond the literature notes in the
  vault (Jang et al. 2017, Paulus et al. 2020, the `jaxbt`/DiffQuant prior-
  art check). A real submission needs a proper related-work section
  covering differentiable simulation more broadly (robotics, differentiable
  physics), not just the two papers checked so far.
- No LICENSE file (blocks JOSS; also just good practice before any public
  release).
- No paper draft exists in any form — abstract, intro, methodology,
  results write-up, figures-in-context. Everything so far is code,
  experiment output, and planning documents.

---

## 2. Research completion checklist, by venue tier

Each tier lists only what's *additionally* needed beyond the tier below it.

### Tier 1 — arXiv-ready (the floor; do this regardless of eventual venue)
- [ ] Finish the boundary-occupancy verification (`mean_sech2` /
  `near_boundary_frac` vs. tau, correlated against the recorded
  `gradient_mean_norm`) — confirms or refutes the mechanistic story rather
  than leaving it as a plausible-sounding narrative.
- [ ] Write a first full paper draft (see section 3's structure).
- [ ] Add a LICENSE (blocks nothing at this tier, but do it now — see
  section 4).
- [ ] Self-review against arXiv's moderation norms (see section 3) —
  arXiv doesn't peer-review, but does moderate for category fit and
  baseline quality.

### Tier 2 — workshop-ready (NeurIPS/ICML differentiable-programming
workshop, or ACM ICAIF)
Everything in Tier 1, plus:
- [ ] The BTC-vs-ETH/SOL generalization asymmetry investigated at least at
  the position-sign level — reviewers will ask why one asset in a 3-asset
  study behaves differently and "we didn't check" is a weak answer.
- [ ] A real related-work section — differentiable simulation broadly
  (differentiable physics/robotics use temperature-based relaxations too;
  the paper's claim is sharper if it's explicitly positioned against that
  literature, not just the two categorical-relaxation papers found so far).
- [ ] Reproducibility checklist filled in honestly (most workshops require
  one) — this project's is in unusually good shape already (seeds fixed,
  results persisted with git-commit provenance, figures regenerate from
  stored CSVs) but the checklist itself hasn't been filled out as a
  document.

### Tier 3 — stretch: full conference track or a quant/finance journal
Everything in Tier 2, plus:
- [ ] Walk-forward validation across all phases — realistically a hard
  requirement at this tier, not optional polish.
- [ ] Long-short portfolios (Phase 2's scoped-out gap) — needed if the
  paper claims general applicability beyond long-only.
- [ ] At least one more optimizer baseline (Bayesian optimization is the
  more standard reviewer expectation than PPO/RL for this kind of claim).
- [ ] More than 3 assets, or an argument for why 3 is sufficient — reviewer
  pushback on generalizability is likely otherwise.
- [ ] tau values below 0.001, to check whether the observed growth in
  gradient magnitude eventually turns over or is unbounded in the limit.

**Recommendation, stated directly:** aim for Tier 2 as the real target for
a first paper. Tier 3 is a second paper's worth of work, not a stretch
goal to bolt onto this one — trying to hit it for v1 risks neither paper
shipping.

---

## 3. Paper submission tracker

### 3.1 Venue plan (staged, not a single bet)

| Stage | Venue | Why | Status |
|-------|-------|-----|--------|
| 1 | arXiv | Fastest path, establishes priority/timestamp, where most of the target audience actually reads new work regardless of formal venue | Not submitted |
| 2 | Workshop (NeurIPS/ICML differentiable-programming, or ACM ICAIF) | Peer-reviewed, realistic bar for a first paper with one solid mechanistic finding | Not submitted |
| 3 (stretch) | Full conference track / quant journal | Needs Tier 3 research completion first | Not started |

**On "recognized"/"paper of the year" caliber, honestly:** that tier
(NeurIPS/ICML main track, or a flagship quant journal) needs
comprehensiveness this project doesn't have yet (Tier 3 above). Framing
this as a staged ladder isn't a downgrade of ambition — arXiv + a workshop
acceptance is a real, citable, recognized outcome for a first paper, and
it's the platform a Tier-3 follow-up paper would build on and reference.

**Workshop CFPs change every year** — do not treat any specific 2026/2027
workshop name as confirmed without checking that year's actual call for
papers close to submission time. ACM ICAIF is a stable, recurring annual
conference (unlike a workshop, which may not run every year) and is worth
checking first for that reason.

### 3.2 arXiv submission format

- **Categories**: primary `cs.LG` (Machine Learning), cross-list
  `q-fin.CP` (Quantitative Finance — Computational Finance). Possibly also
  cross-list `stat.ML`.
- **Format**: PDF plus source (LaTeX preferred; arXiv accepts a `.tex` +
  figures + `.bib` submission, or a single PDF with embedded fonts as a
  fallback — LaTeX source is strongly preferred for accessibility and is
  what most readers expect).
- **No page limit**, no formal peer review — moderators check category fit
  and that it isn't spam/non-scholarly. A first-time submitter needs an
  "endorsement" in some categories; check arXiv's current endorsement
  policy for `cs.LG` before assuming direct submission access.
- **License**: arXiv asks the author to choose a distribution license at
  submission (e.g., CC BY 4.0) — separate from the *code's* license
  (MIT, see section 4). Decide this at submission time, not now.

### 3.3 Workshop / ACM ICAIF submission format (once a specific CFP is found)

- Typically: a short paper (4-8 pages, workshop) or full paper (8-10 pages,
  ICAIF), in the venue's LaTeX template (usually a variant of the
  ACM or NeurIPS style file), double-blind (author names/affiliations
  removed from the submitted PDF), supplementary material for extra
  detail/proofs/additional figures. **Confirm the exact page limit and
  template from that year's actual CFP** — do not assume these are stable
  year to year.

### 3.4 Paper structure (draft outline, to fill in as Tier 1/2 work completes)

1. **Abstract** — the one finding, stated precisely (not "we falsify a
   hypothesis" vaguely — the actual SNR-vs-tau result, in one sentence).
2. **Introduction** — differentiable backtesting motivation, the
   temperature/gradient-quality tradeoff as commonly assumed, the gap
   (nobody has tested it against real financial data with deterministic
   relaxations).
3. **Related work** — continuous relaxations (Gumbel-Softmax, Concrete,
   STE), differentiable simulation more broadly, prior differentiable
   backtesting attempts (`jaxbt`, DiffQuant) — needs expansion beyond
   current vault notes (Tier 2 item).
4. **Method** — the relaxation design (`soft_sign`, `smooth_clip`,
   `sparsemax`), the `jax.lax.scan` simulator, the tau sweep protocol,
   the gradient-SNR metric and its decomposition.
5. **Results** — Figures 1-3, 5-6, 8 (from `figures/publication/`), the
   per-tau table, the falsification stated plainly.
6. **Mechanism** — the boundary-slope hypothesis, the occupancy
   verification once finished.
7. **Limitations** — single chronological split (stated as a limitation,
   not hidden), 3 assets, no stochastic-relaxation direct comparison.
8. **Conclusion**.

### 3.5 Author / affiliation

Placeholder — fill in before any real submission:
- Author name(s):
- Affiliation (if any) / independent researcher:
- Contact email: (per project memory, `hg621434@wne.edu` is on file for
  this user — confirm this is the address to use before it goes on a
  public preprint)
- ORCID (recommended for arXiv and most venues; free to register at
  orcid.org if not already held):

---

## 4. Framework release checklist

### 4.1 GitHub (baseline — do this first)

- [ ] Add a `LICENSE` file — **MIT recommended** (see rationale below).
- [ ] Push the current work — repo (`Saisharathchandranandnetha/QuantFlow`
  on GitHub) has only one commit (`Add README`) and everything from this
  session is local and uncommitted. Nothing is actually public yet.
- [ ] Tag a release (e.g. `v0.1.0`) once pushed — gives PyPI and JOSS
  something concrete to point at.
- [ ] Add a `CONTRIBUTING.md` if outside contributions are wanted (optional
  for a research-code repo, expected for a JOSS submission's community
  standards).
- [ ] Set up CI (currently none — `docs/VISUALIZATION.md` and `README.md`
  both already flag this gap). At minimum: run `pytest tests/ -q` on push,
  via GitHub Actions.

### 4.2 PyPI package

- [ ] **Name availability confirmed**: `diffbt` is unclaimed on PyPI
  (checked directly against PyPI's JSON API, 2026-08-20 — returns 404,
  not an assumption).
- [ ] Add packaging metadata — a `pyproject.toml` (modern standard,
  preferred over `setup.py`) declaring the package name, version,
  dependencies (from `requirements.txt`), and build backend.
- [ ] Decide what's actually part of the installable package — likely just
  `diffbt/` (the core library: `relaxations.py`, `data.py`, `backtest.py`,
  `losses.py`), **not** `experiments/`, `analysis/`, or `visualization/`,
  which are research-specific and would drag seaborn/plotly/scienceplots
  into every install. This needs an explicit decision, not a default —
  bundling everything is the easy path but the wrong one for a
  general-purpose library release matching the project's own stated
  "ultimate goal" of a reusable JAX ecosystem.
- [ ] Build and test-upload to **TestPyPI** first (test.pypi.org) before a
  real PyPI upload — standard practice, catches packaging mistakes without
  burning the real package name/version on a broken first upload.
- [ ] Register a PyPI account and API token (needed regardless of the
  above).

### 4.3 JOSS (Journal of Open Source Software)

JOSS reviews the *software*, not the research findings — a separate,
short paper from the arXiv/workshop submission. Requirements, checked
against this project's actual current state:

- [ ] **OSI-approved license** — MIT satisfies this once added (currently
  missing — same LICENSE file as section 4.1 covers this).
- [ ] **Open repository** — satisfied once pushed publicly (currently not
  pushed beyond the initial commit).
- [ ] **Has tests** — satisfied (152 passing tests).
- [ ] **Has documentation** — partially satisfied (`README.md`,
  `docs/ROADMAP.md`, `docs/VISUALIZATION.md` exist); JOSS specifically
  wants installation instructions and API-level usage examples, which the
  current README has for install but not a dedicated API-usage walkthrough
  — worth adding before submitting.
- [ ] **"Statement of need"** — a short, explicit paragraph on why this
  software is needed and who it's for (distinct from the research paper's
  motivation) — not yet written.
- [ ] **`paper.md` + `paper.bib`** — JOSS's own short-paper format
  (Markdown, roughly 250-1000 words, specific required sections: Summary,
  Statement of Need, references). Not yet started.
- [ ] **Substantial scholarly effort** — JOSS reviewers assess this
  qualitatively; a 4-phase framework with a real research finding behind
  it is a reasonable case, but this is a review-time judgment call, not
  something to assume in advance.

### 4.4 License recommendation

**MIT.** Reasoning: permissive (almost no adoption friction for other
researchers), satisfies JOSS's OSI-license requirement, is the de facto
default for research code in the JAX/ML ecosystem (matches what most
comparable projects use, so it's not a surprising choice to anyone
evaluating whether to depend on it). Apache 2.0 is a reasonable
alternative if patent-grant language matters, but nothing about this
project's current scope suggests that's a real concern.

---

## 5. Master timeline

Sequenced by dependency, not by calendar date (no deadline has been set
yet — fill in dates once real submission targets are chosen):

```
now
 |
 +-- finish boundary-occupancy verification (docs/ROADMAP.md section 6)
 |
 +-- add LICENSE (MIT) -----------------------------+
 |                                                    |
 +-- push repo publicly, tag v0.1.0                   |
 |                                                    |
 +-- write first paper draft (Tier 1 content)          |
 |         |                                            |
 |         v                                            v
 |   submit to arXiv                          package for PyPI
 |         |                                            |
 |         |                                    test-upload to TestPyPI
 |         |                                            |
 |         |                                     real PyPI upload
 |         |
 +-- position-sign investigation (BTC vs ETH/SOL)
 |
 +-- related-work section expanded
 |
 +-- reproducibility checklist filled in
 |
 v
submit to workshop / ACM ICAIF (Tier 2)
 |
 +-- write paper.md/paper.bib, submit to JOSS (can run in parallel with
 |    the above once LICENSE + public repo + tests are in place)
 |
 v
[stretch] Tier 3 research items, second paper
```

The two tracks (paper, framework) share the LICENSE and public-repo
prerequisites but are otherwise independent after that — the framework
can go to PyPI/JOSS without waiting on the paper's peer review, and the
paper doesn't need PyPI to exist to be submitted (only the public GitHub
repo, for a reproducibility/code-availability link).


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
