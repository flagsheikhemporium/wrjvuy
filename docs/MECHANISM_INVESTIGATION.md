# Mechanism investigation: does boundary-slope amplification explain the Phase-4 result?

**Status: REFUTED**, and the falsification exposed a prior problem that
matters more than the mechanism question itself: the tau grid the Phase-4
sweep used never entered the regime the experiment was designed to study.

| | |
|---|---|
| Baseline commit | `6f7c85fe647a25454699f07c55d7424e2f644816` (parent of the experiment commit) |
| Experiment commit | `97feaee8960b3479ff0bd366a81738567dc0eb87` |
| Run timestamp (UTC) | 2026-08-23T11:19:26 |
| New artifact | `results/raw/phase4_mechanism_sweep.csv` (105 rows) |
| Original artifact | `results/raw/phase4_tau_sweep.csv` — unchanged, byte-identical |
| Reproduce this analysis | `python -m scripts.analyze_mechanism` |
| Reproduce the probes | `python -m experiments.phase4_falsification_probes` |
| Float precision | float32 (`jax_enable_x64=False`) — see §14 |

> Note on the baseline hash: the baseline commit was amended twice while
> being written, so an earlier hash (`251d621e…`) appears in this session's
> history. Both point at the identical tree `6cc239a3…`; `6f7c85fe…` is the
> one actually in the ancestry of the experiment commit and is the one to
> check out.

---

## 1. Research question

The Phase-4 tau sweep reported that gradient signal-to-noise does not
collapse as `tau` decreases across `[1.0, 0.001]`; it rises and then
plateaus. That is the opposite of what the roadmap predicted. A mechanism
was proposed to explain it. This investigation asks whether that mechanism
is true, and was run as an attempt to kill it rather than to confirm it.

## 2. Existing hypothesis

> As `tau` decreases, `tanh(x/tau)` produces increasingly strong local
> gradients near the decision boundary, because its derivative is
> `(1/tau) * sech^2(x/tau)`. Sufficient signal mass near the boundary may
> cause gradient magnitude and variance to increase together rather than
> SNR collapsing.

## 3. Mathematical basis

The position the backtest actually forms is not `tanh` alone. It is

```
w(s) = smooth_clip(tanh(s / tau), -1, 1, tau)
```

so **`tau` enters twice** — once as the tanh temperature and once as the
clip temperature. By the chain rule,

```
dw/ds = clip'(tanh(s/tau); tau) * (1/tau) * sech^2(s/tau)
```

Two consequences shaped the instrumentation:

1. The pre-existing `boundary_occupancy_components` returned `mean_sech2`
   and `near_boundary_frac`. Both are correct as computed — `1 - tanh^2`
   is exactly `sech^2`, verified against `1/cosh^2` in
   `tests/test_boundary_metrics.py` — but neither is the quantity the
   hypothesis names. The hypothesis is about *slope*, and slope carries the
   `1/tau` prefactor plus the clip's Jacobian. Reporting `mean_sech2` alone
   understates the predicted effect by a factor of `tau`, and omits `clip'`
   entirely. `slope_amplification = mean_sech2 / tau` and `mean_clip_deriv`
   were added, along with `mean_abs_slope` computed by autodiff and checked
   against the hand-derived product above.

2. The naive reading "the derivative grows as `1/tau`, therefore the
   gradient grows as `1/tau`" is wrong, and the data confirms it is wrong
   for a reason the hypothesis did not anticipate — see §9.

## 4. Experimental protocol

Unchanged from the original sweep in every respect: 3 assets
(BTC/ETH/SOL) x 7 tau (`1.0 … 0.001`) x 5 seeds = 105 runs, Adam, 250
steps, lr 0.05, single chronological 70/30 split, 10 block-resampled
contiguous windows at 80% length, identical SNR key derivation. SNR and all
boundary metrics are measured at each run's **random initial** theta, which
does not depend on `tau` — so within a fixed `(symbol, seed)` the signal
series is identical at every `tau`, and `tau` is the only varying input.

`run_mechanism_sweep` re-checks all eight previously reported fields
against the original artifact on every cell and refuses to write output if
any moved.

**Verification:** all 8 fields x 105 cells are bit-identical
(`max |abs diff| = 0.000e+00` for every field). The instrumentation did not
change the experiment.

## 5. New measurements

Per `(symbol, seed, tau)`, both on `gradient_snr`'s own windows and on the
full training series (`fs_` prefix, deterministic, identical bars at every
tau — the resampled windows are drawn from a key containing `tau`, which is
right for pairing with gradients and wrong for scaling analysis):

`mean_sech2`, `near_boundary_frac`, `slope_amplification`,
`mean_clip_deriv`, `mean_abs_slope`, `mean_abs_position`,
`mean_abs_dposition`, `frac_turnover_below_cost_eps`, `signal_abs_median`,
`signal_abs_max`, `tau_over_signal_median`.

Plus provenance: `data_sha256` per symbol, `jax_x64_enabled`, `cost_bps`,
`max_leverage`, `smooth_abs_eps`, `baseline_commit`, `experiment_version`.

## 6. Results

### 6.1 The regime the sweep actually explored

Pooled means over symbols x seeds:

| tau | tau/median\|s\| | near_bnd | sech² | clip' | slope_amp | E\|w\| | grad_mean | grad_std | SNR |
|---|---|---|---|---|---|---|---|---|---|
| 1.0   | 664   | 1.000 | 1.000 | 0.486 | 1.0  | 0.094 | 0.0070 | 0.0047 | 1.72 |
| 0.3   | 199   | 1.000 | 1.000 | 0.931 | 3.3  | 0.008 | 0.278  | 0.118  | 3.20 |
| 0.1   | 66.4  | 1.000 | 0.999 | 1.000 | 10.0 | 0.027 | 0.282  | 0.126  | 2.85 |
| 0.03  | 19.9  | 1.000 | 0.984 | 1.000 | 32.8 | 0.088 | 0.291  | 0.136  | 2.86 |
| 0.01  | 6.64  | 0.964 | 0.897 | 1.000 | 89.7 | 0.238 | 0.332  | 0.128  | 3.55 |
| 0.003 | 1.99  | 0.694 | 0.622 | 0.980 | 207  | 0.526 | 0.479  | 0.156  | 3.61 |
| 0.001 | 0.664 | 0.329 | 0.310 | 0.886 | 310  | 0.779 | 0.758  | 0.271  | 3.09 |

**The single most important row in this document is the second column.**
`tau` is measured in signal units, and the EMA crossover signal here has
median magnitude `1.67e-3`. The relaxation only approaches a step function
when `tau` is small *relative to the signal*. Across the swept range,
`tau/|s|` runs from 664 down to 0.66 — it barely crosses 1 at the very
last point.

Concretely: **69 of 105 cells (66%) have `near_boundary_frac` exactly
1.0000** — every bar is inside the boundary region. That is 15/15 cells at
every tau from 1.0 down to 0.03, and 9/15 at tau=0.01. The hypothesis's
independent variable has *no variation at all* over most of the grid.

### 6.2 The mechanism's quantitative prediction against the data

Anchored at tau=1.0:

| tau | observed growth | predicted growth | overprediction |
|---|---|---|---|
| 0.001 | 107.9x | 309.6x | 2.9x |

Anchored at tau=0.3, excluding tau=1.0 as degenerate (§7):

| tau | observed growth | predicted growth | overprediction |
|---|---|---|---|
| 0.1   | 1.02x | 3.00x  | 3.0x  |
| 0.03  | 1.05x | 9.84x  | 9.4x  |
| 0.01  | 1.19x | 26.9x  | 22.6x |
| 0.003 | 1.72x | 62.2x  | 36.1x |
| 0.001 | 2.72x | 92.9x  | 34.1x |

The mechanism overpredicts gradient growth by **34x** across the
non-degenerate range. If it were the driver,
`gradient_mean_norm / slope_amplification` would be constant; its spread
across tau is **27.2x**.

### 6.3 Scaling exponents

The mechanism predicts an exponent of **+1.0** for
`gradient_mean_norm ~ slope_amplification`.

| fit | all tau | excluding tau=1.0 |
|---|---|---|
| `slope_amplification ~ tau` | −0.840 ± 0.016 (R²=0.96) | −0.793 ± 0.021 (R²=0.94) |
| `gradient_mean_norm ~ tau`  | −0.466 ± 0.054 (R²=0.42) | −0.155 ± 0.047 (R²=0.11) |
| `gradient_std_norm ~ tau`   | −0.393 ± 0.043 (R²=0.44) | −0.101 ± 0.028 (R²=0.13) |
| `gradient_snr ~ tau`        | −0.073 ± 0.040 (R²=0.03) | −0.054 ± 0.054 (R²=0.01) |
| **`gradient_mean_norm ~ slope_amplification`** | **+0.552 ± 0.062 (R²=0.44)** | **+0.158 ± 0.059 (R²=0.08)** |

Observed exponent `+0.158` against a predicted `+1.0`, explaining 8% of the
variance. This is the decisive number.

Note also that `slope_amplification ~ tau` has exponent −0.84, not −1.0.
The shrinking support of the boundary region does partially offset the
`1/tau` growth, exactly as §11 of the task anticipated — but that
correction is small and does not rescue the prediction.

## 7. Per-asset analysis

`gradient_mean_norm ~ tau`, fitted within each asset:

| symbol | exponent | stderr | R² | min tau/\|s\| | min near_bnd |
|---|---|---|---|---|---|
| BTCUSDT | −0.429 | 0.113 | 0.30 | 0.391 | 0.210 |
| ETHUSDT | −0.396 | 0.093 | 0.36 | 0.250 | 0.137 |
| SOLUSDT | −0.573 | 0.061 | 0.73 | 0.195 | 0.092 |

`near_boundary_frac` by (symbol, tau):

| symbol | 1.0 | 0.3 | 0.1 | 0.03 | 0.01 | 0.003 | 0.001 |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 1.000 | 1.000 | 1.000 | 1.000 | 0.989 | 0.811 | 0.450 |
| ETHUSDT | 1.000 | 1.000 | 1.000 | 1.000 | 0.951 | 0.661 | 0.311 |
| SOLUSDT | 1.000 | 1.000 | 1.000 | 1.000 | 0.952 | 0.611 | 0.225 |

The mechanism fails on all three assets; pooling is not hiding a
heterogeneous result. The one systematic difference supports the
alternative explanation rather than the mechanism: SOL has the largest
signal, therefore reaches the smallest `tau/|s|`, therefore penetrates
furthest into the nonlinear regime — and has both the steepest exponent and
by far the best fit (R²=0.73 vs 0.30). The effect tracks *how far into
nonlinearity an asset gets*, not boundary occupancy as such.

## 8. Per-seed analysis

`gradient_mean_norm` by (seed, tau), mean over assets:

| seed | 1.0 | 0.3 | 0.1 | 0.03 | 0.01 | 0.003 | 0.001 |
|---|---|---|---|---|---|---|---|
| 0 | 0.0043 | 0.179 | 0.181 | 0.189 | 0.228 | 0.426 | 0.742 |
| 1 | 0.0043 | 0.262 | 0.289 | 0.261 | 0.292 | 0.482 | 0.760 |
| 2 | 0.0097 | 0.287 | 0.291 | 0.340 | 0.387 | 0.553 | 1.242 |
| 3 | 0.0067 | 0.339 | 0.334 | 0.361 | 0.328 | 0.458 | 0.612 |
| 4 | 0.0101 | 0.325 | 0.317 | 0.304 | 0.424 | 0.476 | 0.433 |

Seed-to-seed spread within a tau is 1.3x–2.9x. Every seed shows the same
flat-then-rising shape. No seed carries the result, and no seed contradicts
it. Seed 4 is the weakest case for any rise at all (0.325 → 0.433 across
the whole non-degenerate range, 1.3x).

## 9. Scaling analysis: why the `1/tau` slope does not reach the gradient

The task's §11 asked whether the observed scaling matches the full
interaction of *local slope amplification x probability mass near the
boundary*, rather than local slope alone. It does not, and the reason is a
third factor neither term accounts for.

**Sharpe is invariant to a uniform rescaling of the position.** With
proportional costs, `net_return = w·r − c·|Δw|` is homogeneous of degree 1
in `w`, and Sharpe is a ratio of mean to standard deviation, so scaling `w`
by any constant leaves the loss exactly unchanged.

In the regime `tau >> |s|`, `tanh(s/tau) ≈ s/tau` and `clip' ≈ 1`, so the
position map is affine and **the position scales as `1/tau`**. Measured:

| tau | E\|w\| | E\|w\|·tau |
|---|---|---|
| 0.3  | 0.00829 | 0.002486 |
| 0.1  | 0.02680 | 0.002680 |
| 0.03 | 0.08793 | 0.002638 |

`E|w|·tau` is constant to 8% across a 10x change in tau. The `1/tau`
amplification is entirely real — and it goes into position *size*, which
the loss cannot see.

Two independent probes confirm this directly
(`experiments/phase4_falsification_probes.py`, BTC seed 0):

**Probe 1 — the tau axis is a gain axis.** `tanh(scale·g/tau)` depends on
`scale` and `tau` only through their ratio. Comparing `w(g, tau)` against
`w(10g, 10·tau)`:

| tau | relative difference |
|---|---|
| 1.0   | 3.7e+1 |
| 0.3   | 2.8e+2 |
| 0.1   | 1.0e+1 |
| 0.03  | 7.4e−2 |
| 0.01  | 1.6e−4 |
| 0.003 | 6.5e−6 |
| 0.001 | 5.4e−4 |

For `tau ≤ 0.01` the two are the same function to ~1e-4. Over that part of
the range, changing the relaxation temperature and changing the signal gain
are **the same operation**. Above `tau ≈ 0.03` they differ, but only
because `smooth_clip`'s own temperature is distorting the map (see §10 G).

**Probe 2 — the loss barely moves.** With `cost_bps = 0`, making Sharpe
exactly scale-invariant:

| tau | loss (zero cost) | ‖grad‖ |
|---|---|---|
| 1.0   | +1.204 | 1.02e−3 |
| 0.3   | −0.200 | 1.76e−1 |
| 0.1   | −0.2907 | 1.82e−1 |
| 0.03  | −0.2904 | 1.83e−1 |
| 0.01  | −0.2879 | 1.90e−1 |
| 0.003 | −0.256  | 2.58e−1 |
| 0.001 | −0.120  | 2.40e−1 |

Across tau ∈ [0.1, 0.01] — a 10x change in temperature — the loss is
constant to **0.3%**. There is almost nothing for the gradient to respond
to. The rise at tau ≤ 0.003 appears exactly where `sech²` finally departs
from 1 and the map stops being affine.

## 10. Alternative explanations, ranked

**1. Scale-invariance under an affine position map (STRONGEST).** Over most
of the swept range the relaxation is in its linear regime, the position
scales as `1/tau`, and Sharpe is invariant to position scale, so the `1/tau`
slope amplification cancels in the loss. Supported by: constant `E|w|·tau`
(§9), loss constant to 0.3% across a decade of tau (probe 2), exact
gain/temperature equivalence for `tau ≤ 0.01` (probe 1). This is not a
competing hypothesis so much as the reason the proposed one cannot work.

**2. (E) SNR-metric artifact (CONFIRMED, and independently serious).**
`gradient_snr = ‖mean grad‖ / (‖std grad‖ + 1e-12)`. Both norms are
homogeneous of degree 1, so the ratio is invariant to multiplying every
gradient sample by any positive constant — measured relative change under a
100x rescale: **7.1e−11**. The metric therefore *cannot detect a uniform
gradient magnitude collapse at all.* It responds only to gradient direction
becoming inconsistent across windows. The original result "SNR did not
collapse" is not evidence that gradients did not collapse. (The `+1e-12`
guard breaks the invariance once `‖std‖` nears 1e-12; measured `‖std‖` here
never falls below 1.29e-3, ten orders of magnitude above it, so the guard
does not rescue the metric.)

**3. (C) Signal-distribution / grid-selection artifact (CONFIRMED).** The
signal's median magnitude is 1.67e-3 while the tau grid was chosen on a
scale of 1. Nothing about the signal's *shape* near zero is unusual; its
*scale* was simply never consulted when the grid was picked. This is the
root cause of §6.1.

**4. (B) Parameterization artifact (PARTIALLY CONFIRMED).** True in a
precise sense: `raw_scale` and `tau` are degenerate in the affine regime
(probe 1), so the sweep varies a quantity the parameterization already
contains.

**5. (G) Numerical / implementation artifact (PARTIAL, at tau=1.0 only).**
`clip'` is 0.486 at tau=1.0 and 0.931 at tau=0.3, versus 1.000 in the
middle of the range: `smooth_clip`'s own temperature severely distorts the
position map at large tau. Meanwhile 47.6% of turnover at tau=1.0 falls
below `smooth_abs`'s `eps=1e-4`, where costs are quadratic rather than
proportional. **tau=1.0 is a degenerate configuration, not a data point**,
and it inflates every pooled statistic anchored on it — which is why §6.2
and §6.3 report both with and without it. Separately: the run was in
float32 (`jax_x64_enabled=False`), which is a caveat on all gradient
figures though not a driver of the result.

**6. (H) Asset-specific behaviour (RULED OUT as an explanation).** All
three assets fail the mechanism similarly (§7). The asset ordering that
does appear tracks depth into the nonlinear regime, supporting
explanation 1.

**7. (F) Optimization artifact (RULED OUT).** SNR and all boundary metrics
are measured at the random *initial* theta, which does not depend on tau.
Within a `(symbol, seed)` the signal is identical at every tau. This was a
genuine design strength of the original experiment and it is what makes the
controlled comparison possible at all.

**8. (D) Gradient-aggregation artifact (NOT RULED OUT, minor).** The
resampled windows differ across tau because the SNR key includes
`hash(tau)`, so some across-tau variation is window-sampling noise. The
`fs_` full-series metrics are immune to this and show the same picture, so
this is not driving the conclusion — but it does add noise to the paired
comparison and should be fixed if the sweep is re-run.

## 11. Falsification attempts

The task asked (§12) to distinguish a direct relationship from common
dependence on tau. **On this experiment that question cannot be answered by
correlation, and it would have been misleading to try.** The experiment is
deterministic given `(symbol, seed, tau)`, and within a fixed
`(symbol, seed)` the only varying input is `tau`. Every measured quantity
is therefore a deterministic function of `tau`; after conditioning on `tau`
there is no residual variation left to correlate. A correlation of 0.99
between two monotone functions of `tau` would be arithmetic, not evidence.
`analysis/mechanism.py` deliberately contains no correlation analysis for
this reason.

What is answerable is whether the observed scaling meets the mechanism's
*quantitative* prediction, since `slope_amplification` is measured directly
and the prediction is a number. That test was run three ways — growth
ratios (§6.2), log-log exponents (§6.3), and ratio constancy (§6.2) — and
the mechanism fails all three by more than an order of magnitude.

Attempts made to save the mechanism, and their outcomes:

- *Maybe `mean_sech2` was the wrong measure and the `1/tau` prefactor
  rescues it.* Added the prefactor and the clip Jacobian; the prediction
  got **worse**, not better, because the full amplification grows faster
  than the observed gradient.
- *Maybe tau=1.0 is dragging the fit.* Removed it; the mechanism's fitted
  exponent fell from +0.55 to **+0.16** against a predicted +1.0.
- *Maybe it holds within a single asset.* Fitted per asset; fails on all
  three (§7).
- *Maybe it holds in the bottom of the range where occupancy actually
  varies.* This is the one place the mechanism is not cleanly excluded —
  see §12.

## 12. Final classification

### REFUTED

Over the swept range as a whole, boundary-slope amplification does not
explain the observed gradient behaviour. It overpredicts growth by 34x, its
fitted exponent is +0.158 against a predicted +1.0 with R²=0.08, and for 66%
of cells its independent variable has no variation whatsoever.

**One qualification, stated rather than buried.** At `tau ≤ 0.003` — the
bottom two grid points — occupancy does finally vary, and gradient
magnitude does rise faster there. In that sub-range the boundary mechanism
cannot be cleanly separated from the alternative (loss of affine
invariance), because both switch on at the same place for the same reason:
`sech²` departing from 1. Two grid points, three assets, five seeds is not
enough to separate them. The honest classification for `tau ≤ 0.003` taken
alone is **INCONCLUSIVE**; for the swept range as a whole it is REFUTED.

## 13. What this changes about the paper

**The paper cannot currently claim what it claims.** Not because the
mechanism failed — a failed mechanism is a fine result — but because the
headline empirical finding it rests on is a measurement artifact.

1. **"Gradient SNR does not collapse as tau → 0" is not supported by this
   experiment.** Two independent reasons: the sweep never reached small
   `tau/|signal|` (§6.1), and the SNR metric is invariant to uniform
   magnitude collapse by construction (§10.2). Both must be stated. The
   sentence that survives is narrower: *"across `tau/|signal| ∈ [664, 0.66]`,
   the directional consistency of block-resampled gradients is
   approximately flat (exponent −0.07 ± 0.04, R²=0.03)."*

2. **The roadmap's central hypothesis was not falsified — it was tested
   outside its domain.** The current CLAUDE.md and ROADMAP text
   ("falsifies the roadmap's own central hypothesis", "smaller tau looks
   better on nearly every axis") should not stand as written.

3. **`tau` should be reported as `tau/|signal|` throughout.** Raw `tau` is
   dimensional and, on its own, uninterpretable. This is the single change
   that would have prevented the whole error.

4. **`tau = 1.0` should be dropped or flagged as degenerate** wherever it
   appears in a figure or pooled statistic (§10.5).

5. **There is a real, publishable finding here**, and it is more useful
   than the one it replaces: *in a Sharpe-optimised differentiable
   backtest, the relaxation temperature is confounded with position scale,
   and over the affine regime the objective is invariant to it — so a
   temperature sweep in that regime measures nothing about faithfulness.*
   That is a methodological trap any future differentiable-backtesting work
   would fall into, and it comes with a diagnostic (`tau/|signal|`,
   `near_boundary_frac`) that costs nothing to compute.

Per the task's §19, no paper text has been modified.

## 14. What remains unknown

- **Whether SNR collapses in the real regime.** An exploratory probe (one
  asset, one seed, *not* a confirmatory result) extending to `tau = 1e-6`
  shows SNR falling from 1.41 to 0.43, with `std_norm` growing 67x against
  `mean_norm`'s 20x — the predicted failure mode. This is suggestive and
  nothing more. It has not been run across assets or seeds.
- **Whether the mechanism operates at `tau ≤ 0.003`** (§12).
- **The float32 question.** The sweep ran with `jax_enable_x64=False` while
  the test suite enables x64. No evidence this drives anything, but the
  headline numbers have not been reproduced in float64.
- **Everything the original sweep left open** is untouched here: no
  walk-forward, single chronological split, and the unexplained per-asset
  generalization difference.

## 15. Recommended next experiment

**Re-run the sweep on a `tau/|signal|` grid, not a `tau` grid.** Choose
seven points log-spaced over `tau/median|s| ∈ [10, 0.01]`, which given a
signal of ~1.7e-3 means roughly `tau ∈ [1.7e-2, 1.7e-5]`. Normalize per
`(symbol, seed)` so every cell sits at the same relative temperature.
Keep everything else identical. This is the same cost as the original sweep
(~30 min).

Two changes worth making at the same time, both cheap:

- Derive the SNR window key from `(symbol, seed)` only, not `tau`, so the
  same windows are used at every temperature and the comparison is paired
  (§10.8).
- Report `‖mean grad‖` and `‖std grad‖` as headline quantities alongside
  their ratio. The ratio alone cannot see the failure mode the experiment
  exists to detect (§10.2).

Explicitly **not** recommended next: adding assets, adding optimizers,
adding walk-forward, or writing paper text. None of those are informative
until the temperature axis is fixed.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
