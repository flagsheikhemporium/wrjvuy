# diffbt Roadmap

Working plan for the JAX-native differentiable backtester. Written 2026-08-17
against commit `91bfb73` plus the uncommitted working tree.

This document is the build order, the acceptance criteria for each step, and
the list of things known to be wrong or missing. It is meant to be edited as
work lands, not left as a historical artifact.

---

## 1. Verified state

Everything below was checked directly, not read off a status note.

| Component | File | Lines | State |
|---|---|---|---|
| Smooth relaxations | `diffbt/relaxations.py` | 158 | Complete, 7 ops exported |
| Data loading | `diffbt/data.py` | 262 | Complete; single + multi-asset, real data cached |
| Simulation core | `diffbt/backtest.py` | 245 | Complete; scalar + portfolio simulators |
| Metrics / losses | `diffbt/losses.py` | 102 | Complete, 6 metrics exported |
| Phase 1 experiment | `experiments/phase1_ema.py` | 172 | Complete, trainable EMA crossover |
| Optimizer comparison | `experiments/compare_optimizers.py` | 221 | Complete, GD vs. random vs. grid |
| Phase 2 experiment | `experiments/phase2_portfolio.py` | 183 | Complete, multi-asset EMA portfolio |
| Phase 3 CMA-ES baseline | `experiments/phase3_cma_es.py` | 192 | Complete, unbounded + bounded vs. GD |
| Phase 4 tau sweep | `experiments/phase4_tau_sweep.py` | 185 | Complete, 3 assets x 7 tau x 5 seeds |
| Relaxation tests | `tests/test_gradients.py` | 181 | 17 tests, passing |
| Data tests | `tests/test_data.py` | 269 | 13 tests, passing |
| Backtest tests | `tests/test_backtest.py` | 341 | 20 tests, passing |
| Loss tests | `tests/test_losses.py` | 115 | 15 tests, passing |
| Integration test | `tests/test_integration.py` | 57 | 1 test, passing |
| EMA experiment tests | `tests/test_phase1_ema.py` | 129 | 13 tests, passing |
| Optimizer comparison tests | `tests/test_compare_optimizers.py` | 121 | 9 tests, passing |
| Portfolio experiment tests | `tests/test_phase2_portfolio.py` | 121 | 8 tests, passing |
| CMA-ES tests | `tests/test_phase3_cma_es.py` | 122 | 7 tests, passing |
| Tau sweep tests | `tests/test_phase4_tau_sweep.py` | 128 | 9 tests, passing |

`pytest tests/ -q` -> 123 passed in ~1 min on the project `.venv`. **Phase 1
is complete as of 2026-08-17**; **Phase 2's core capability plus a real
multi-asset experiment are complete as of 2026-08-19** (long-short still
scoped out — see section 4); **Phase 3's CMA-ES baseline is built and run
as of 2026-08-19** (Bayesian optimization and PPO/RL remain unbuilt — see
section 5); **Phase 4's tau sweep is built and run as of 2026-08-19**, and
falsifies the roadmap's own central hypothesis within the tested range —
see section 6 for the full result, not just this summary line. The honest
empirical results (Milestones 1.3, 1.4, the Phase 2 portfolio experiment,
the Phase 3 CMA-ES comparison, and the Phase 4 tau sweep) are documented in
place rather than summarized away here.

`data/` now caches three real symbols at 1000 daily bars each: `BTCUSDT`,
`ETHUSDT`, `SOLUSDT` (downloaded 2026-08-19 for the Phase 2 experiment).

Milestone 1.1 (`diffbt/backtest.py`) landed on 2026-08-17. Both `BacktestConfig`
and `BacktestResult` are registered as JAX pytrees (config as an aux-only
static node, result as an array container), which is what makes a bare
`jax.jit(simulate)` work without `static_argnames` — worth knowing before
copying the pattern elsewhere, since it is not the default behavior for a
plain dataclass. One implementation note surfaced by the tests, not by the
roadmap when it was written: `smooth_clip`'s softplus construction has an
`O(tau)` residual at the exact boundary (`softplus(0) = log(2)`, so a
saturated position never quite reaches `+/-max_leverage`) and `soft_sign`'s
convergence to hard `sign` is pointwise, not uniform, so it converges
arbitrarily slowly for a signal sampled near an exact zero crossing. Neither
is a bug; both are properties of the relaxations that any tau-sweep code in
Phase 4 needs to know about, since a test point unlucky enough to land near
zero will look like non-convergence when it is really a sampling artifact.

`data/BTCUSDT_1d.csv` holds 1000 real Binance daily bars covering 2023-11-11
through 2026-08-06. The one-time download is done; the synthetic fallback is
now only used when the cache is deleted or the network is unavailable.

Relaxations available: `soft_sign`, `smooth_gate`, `smooth_abs`, `smooth_clip`,
`smooth_greater`, `softmax_weights`, `sparsemax`.

---

## 2. Design invariants

These constrain every file that follows. Violating one is a bug, not a
trade-off.

**One simulator, two modes.** `simulate()` takes a flag that swaps every
relaxation for its hard counterpart. Soft and hard paths must share the same
accounting code, the same cost model, and the same timing convention. If they
diverge, the temperature study measures the difference between two
implementations rather than the effect of `tau`, and the central result of the
paper becomes meaningless.

**No look-ahead.** A position formed from information available at bar `t`
earns the return of bar `t+1`. Any indexing that lets `r_t` influence `w_t` is
a defect. This gets its own test, and that test should fail loudly if someone
"fixes" an off-by-one to make the equity curve look better.

**Gradients flow or the build is broken.** Every new module ships a test that
asserts `jax.grad` of the final scalar with respect to every parameter is
finite and non-zero. Silent zero gradients are the failure mode this whole
project exists to avoid, and they do not announce themselves.

**Float64 during research.** Sharpe ratio gradients involve differences of
similar-magnitude sums. `tests/test_gradients.py` already sets
`jax_enable_x64`, but the library does not. Precision policy needs to be
explicit and centralized rather than set per test file.

**Faithfulness is reported, never assumed.** Any parameter set found by
gradient descent under a soft simulator is re-scored under the hard simulator
before it is quoted anywhere. Soft-only numbers are not results.

---

## 3. Phase 1 — single asset, prove gradients optimize a real strategy

### Milestone 1.1 — `diffbt/backtest.py`

The `lax.scan` core. Carries position through time so gradients propagate
backward across every bar.

Intended surface:

```python
@dataclass(frozen=True)
class BacktestConfig:
    tau: float = 0.1          # relaxation temperature
    cost_bps: float = 10.0    # proportional cost, basis points of turnover
    slippage_bps: float = 0.0
    max_leverage: float = 1.0
    hard: bool = False        # swap every relaxation for its exact op

@dataclass
class BacktestResult:
    positions: jnp.ndarray     # (T,) weight held into each bar
    net_returns: jnp.ndarray   # (T,) log return after costs
    turnover: jnp.ndarray      # (T,) |w_t - w_{t-1}|
    equity: jnp.ndarray        # (T,) cumulative product

def simulate(signals, log_returns, config) -> BacktestResult
```

Per-step accounting inside the scan:

```
w_t      = smooth_clip(soft_sign(signal_t, tau), -lev, lev, tau)
turn_t   = smooth_abs(w_t - w_prev)
cost_t   = (cost_bps + slippage_bps) * 1e-4 * turn_t
ret_t    = w_prev * r_t - cost_t
```

`w_prev` multiplies `r_t`, which is what enforces the no-look-ahead invariant.
The carry is `w_prev` alone; everything else is per-step output.

The `hard=True` path substitutes `jnp.sign`, `jnp.abs`, `jnp.clip`. It exists
to score results, not to be differentiated.

Tests (`tests/test_backtest.py`):

- Zero signal produces zero position, zero turnover, zero cost, flat equity.
- Constant positive signal produces buy-and-hold minus one entry cost.
- A known 5-bar toy case matches a hand-computed equity curve exactly.
- Shifting returns forward by one bar changes the result, proving the timing
  convention is actually load-bearing.
- `jax.grad` of terminal equity with respect to a signal vector is finite and
  non-zero.
- Raising `cost_bps` monotonically decreases terminal equity for a fixed
  signal that actually trades.
- Soft output converges to hard output as `tau -> 0` (assert the gap shrinks
  monotonically over `tau` in `[1.0, 0.1, 0.01, 1e-3]`).

Done when: all pass, and `jax.jit(simulate)` compiles and runs on the full
1000-bar series.

### Milestone 1.2 — `diffbt/losses.py`

Differentiable risk and return metrics.

```python
def sharpe(returns, periods_per_year=365, eps=1e-8) -> float
def sortino(returns, periods_per_year=365, eps=1e-8) -> float
def max_drawdown(returns, tau=0.05) -> float
def calmar(returns, periods_per_year=365) -> float
def total_log_return(returns) -> float
def negative_sharpe(returns, **kw) -> float     # the default training loss
```

Two things need care.

`sharpe` divides by a standard deviation. When a strategy stops trading the
denominator collapses toward zero and the gradient explodes. The `eps` floor
is required, and the tests need a degenerate-input case that asserts the
result stays finite.

`max_drawdown` needs a running maximum. A hard `cummax` is piecewise constant
and gives zero gradient almost everywhere, which defeats the purpose. Use a
soft running maximum built from `logsumexp` inside a scan, with `tau`
controlling sharpness, and verify it converges to the exact drawdown as
`tau -> 0` the same way every other relaxation does. `logsumexp_tau(u) = tau *
logsumexp(u / tau)` is bounded between `max(u)` and `max(u) + tau * log(M)` for
`M` elements, which is why it converges; use the standard subtract-the-max
trick before exponentiating for numerical stability, same as `jax`'s own
`logsumexp` does internally.

One caveat specific to drawdown, not shared by the single-step relaxations:
applying `soft_max(running_max, x_t)` repeatedly inside a scan compounds the
smoothing bias at every step, up to roughly `tau * log(2)` per pairwise
soft-max. Over a full backtest this can drift the soft running max noticeably
above the true one even at small `tau`, in a way the textbook single-shot
`logsumexp` error bound does not capture. Test this empirically — compare soft
vs. hard drawdown at the end of a full 1000-bar series across the `tau` sweep
values — rather than assuming the single-step bound carries over.

Tests (`tests/test_losses.py`): known-value cases against hand-computed
numbers, gradient finiteness on all four metrics, degenerate inputs
(all-zero returns, single bar, constant returns), and `tau -> 0` convergence
for `max_drawdown`.

Annualization uses 365 rather than 252 because the underlying market trades
every day. Worth a comment in the code, since the constant will look wrong to
anyone arriving from equities.

### Milestone 1.3 — `experiments/phase1_ema.py`

The first end-to-end result: a trainable EMA crossover.

The interesting move is that EMA span is expressed as a decay coefficient,
`alpha = 1 - exp(-1 / halflife)`, which is continuous. A classical crossover
has integer window lengths and therefore no gradient at all with respect to
its most important hyperparameter. Making the half-life a trained float is
what turns "grid search over windows" into "descend on windows", and it is a
cleaner example of the project's thesis than the position relaxation is.

Parameters, all unconstrained reals mapped through transforms:

```
log_hl_fast, log_hl_slow   ->  halflife = exp(.)      keeps them positive
raw_scale                  ->  scale = softplus(.)    signal gain
```

The signal is `scale * (ema_fast - ema_slow) / close`, normalized by price so
the gain is scale-free across the sample.

Training loop: `optax.adam`, `negative_sharpe` on the training split, roughly
500 steps, fixed seed. Report train Sharpe, test Sharpe, and hard-mode test
Sharpe for the learned parameters. Guard against the degenerate optimum where
the two half-lives collapse onto each other and the signal dies, either with a
soft penalty or by parameterizing the slow half-life as fast plus a positive
offset. The second option is cleaner and cannot be tuned away.

Done when: the learned strategy beats its own random initialization on the
held-out split, under hard-mode scoring, across at least five seeds. Beating
buy-and-hold is not required at this stage and should not be claimed.

**Built and tested on 2026-08-17 (`experiments/phase1_ema.py`,
`tests/test_phase1_ema.py`); this specific acceptance bar does not hold on
the real BTC series, and the reason is a genuine finding, not a bug.**
Mechanically everything works: gradients reach all three parameters every
step (tested), training is reproducible from a seed (tested), and the
anti-collapse reparameterization holds over any range training actually
visits (tested, with its float64 floor at `raw_gap ~= -36` also documented
and tested). But run across five seeds, 0/5 beat their own random
initialization out of hard-mode test Sharpe. Root cause, confirmed by
measuring the split itself: the chronological 70/30 split puts a strong bull
market in train (total log return +111%, buy-and-hold Sharpe ~1.2) against a
strong bear market in test (total log return -54%, buy-and-hold Sharpe
~-1.5). Training consistently converges — regardless of the random seed's
starting point, within the first ~10-25 steps — toward a near-collapsed
fast/slow gap that behaves like a smoothed momentum indicator; that shape
fits the training-period uptrend well and transfers badly to a period moving
the opposite direction. This is exactly the generalization-gap phenomenon
Phase 4 exists to study, showing up three milestones early. It is not being
patched around here by cherry-picking a different split or seed — this
project's own stated position is that best-of-N reporting is what Phase 4
criticizes, and a favorable split chosen after seeing this result would be
the same move. The honest state of Milestone 1.3: code correct and tested,
reproducible table produced (below), stated acceptance bar not met on this
data, real cause identified rather than assumed. Revisit once Phase 2's
walk-forward protocol is in place, since a single chronological split was
already a known limitation (see section 6's protocol requirements) rather
than a design goal of Phase 1.

### Milestone 1.4 — `experiments/compare_optimizers.py`

Gradient descent against random search and a grid, on an equal budget of
simulator evaluations. This is the first honest evidence that differentiability
buys anything.

Budget parity matters and is easy to get wrong: one gradient step costs roughly
a forward plus a backward pass, so a fair comparison gives the derivative-free
baselines about twice the step count, not the same. State the accounting in the
script and in the writeup.

Report a table of train Sharpe, test Sharpe, hard-mode test Sharpe, and
wall-clock, across seeds, with the spread rather than the best run. Best-of-N
across seeds is exactly the reporting practice the Phase 4 chapter criticizes.

**Built and tested on 2026-08-17 (`experiments/compare_optimizers.py`,
`tests/test_compare_optimizers.py`).** One methodological call made during
implementation, worth recording since the roadmap didn't specify it:
gradient descent can only follow the soft surrogate, so its training
criterion is soft train Sharpe; random search and the grid need no gradient
at all, so they train against the real hard-mode Sharpe directly rather than
being handicapped with an unneeded relaxation. Budget: 250 gradient steps
(500 forward+backward units) against 500 random-search evaluations and a
512-point grid (8 per dimension), all forward-pass-only.

Result on the real BTC series, 5 seeds, reproducible from a fixed seed: no
method cleanly wins. Gradient descent has the tightest spread but is
mediocre-to-flat out of sample (hard-mode test Sharpe in
`[-0.028, +0.033]`), consistent with the near-collapse-to-momentum failure
mode found in Milestone 1.3 under the same train-bull/test-bear regime
shift. Random search has by far the widest spread (`[-0.172, +0.842]`) —
some seeds land a lucky region of the 3-D space that happens to generalize,
others don't, and 500 samples over a continuous space is not enough to make
that reliable either way. The (seed-independent) grid actually posts the
best single result (`+0.388`) this run. This is not being reported as
"gradient descent loses" any more than Milestone 1.3's result was reported
as "the strategy doesn't work" — both experiments ran correctly and
produced their required reproducible tables, and the honest reading is that
neither the strategy nor the optimizer comparison get a fair shake from a
single adverse chronological split. That is precisely the walk-forward gap
already on the books for Phase 2, not a new problem this milestone created.

**Phase 1 exit criteria:** files 3 and 4 complete with tests green; both
experiments produce a reproducible table from a fixed seed; the gradient path
is confirmed to reach every parameter. **All three are met as of
2026-08-17** — `backtest.py` and `losses.py` are complete with 68 combined
tests green (77 total across the whole suite), both experiments produce
real, reproducible tables from the cached BTC series, and the gradient path
is confirmed reaching every parameter in three independent places: the
integration test, `phase1_ema.py`'s training loop, and
`compare_optimizers.py`'s gradient-descent method. Milestone 1.3's own
stricter inline bar (beats random init OOS) is *not* met, and is reported
above rather than glossed over — the formal exit criteria and that one
milestone's aspirational target are different bars, and only the former is
what Phase 1 is scoped to require.

---

## 4. Phase 2 — multi-asset

Extends the state from a scalar to a weight vector.

- `PriceData` gains an asset axis; `load_prices` accepts a symbol list and
  aligns timestamps across them, since crypto pairs list at different dates.
- The scan carry becomes `(N,)` weights.
- Allocation uses `sparsemax` so the portfolio can hold exact zeros, which
  softmax cannot express. This is the single clearest place where the choice of
  relaxation changes the economics rather than just the smoothness.
- Costs become per-asset with an `L1` turnover term across the vector.
- Long-only versus long-short becomes a config flag, since sparsemax outputs
  the simplex and shorting needs a different projection.

**Core capability built and tested on 2026-08-19** (`diffbt/data.py`'s
`MultiPriceData` + `load_prices_multi`; `diffbt/backtest.py`'s
`PortfolioBacktestConfig` + `simulate_portfolio`; 22 new tests across
`tests/test_data.py` and `tests/test_backtest.py`, 97/97 total suite green).
Implemented additively — `PriceData`/`load_prices` and
`BacktestConfig`/`simulate` are untouched, so every Phase 1 test still
exercises exactly the code it always did. Three decisions made during
implementation, worth recording since the bullets above didn't pin them
down:

1. **No hard/soft duality for the portfolio allocator, unlike the scalar
   `BacktestConfig`.** Sparsemax is already an exact simplex projection, not
   a temperature-relaxed proxy for some other "true" allocator the way
   `soft_sign` is a proxy for `sign` — there's no `tau -> 0` limit that turns
   it into a different, harder operation. So `PortfolioBacktestConfig` has an
   `allocator: "sparsemax" | "softmax"` choice instead of a `hard` flag; `tau`
   only applies when `allocator="softmax"`.
2. **Equal scores mean uniform allocation, not "no position."** This is the
   opposite of `simulate()`'s zero-signal behavior and worth stating plainly
   so the Phase 1 intuition doesn't get carried over by habit:
   `sparsemax(zeros(N))` and `softmax_weights(zeros(N), tau)` both return
   `1/N` per asset, verified directly before any test was written
   (`sparsemax([0,0,0,0]) == [0.25, 0.25, 0.25, 0.25]`), and locked down as
   its own test (`test_equal_scores_give_uniform_allocation_not_flat`).
3. **Long-short is scoped out, not guessed at.** "A different projection"
   for negative weights isn't specified anywhere in this document, and
   inventing one (some ad hoc split of positive/negative scores through
   sparsemax) would ship an untested, possibly-wrong economic model under
   the guise of completing the bullet list. `simulate_portfolio` is
   long-only for now; long-short is a real known gap, not a silent omission
   — see section 7.

**Real multi-asset experiment — run on 2026-08-19**
(`experiments/phase2_portfolio.py`, `tests/test_phase2_portfolio.py`).
`ETHUSDT` and `SOLUSDT` downloaded and cached alongside `BTCUSDT` (1000 real
bars each, aligned to 988 common bars). A trainable EMA crossover
generalized to per-asset parameters (`experiments/phase1_ema.py`'s
reparameterization, vmapped across the asset axis) trains all three assets'
half-lives and scales jointly against `simulate_portfolio`'s sparsemax
allocator.

Result, 5 seeds, reproducible: **5/5 beat their own random initialization**
on the held-out split — the opposite outcome from Milestone 1.3's single-
asset case. Read that plainly, not triumphantly: random-init test Sharpe
here is catastrophically bad (~-1.77, an untrained portfolio flailing
between three assets at real transaction cost), so "beating" it is a low
bar, and trained test Sharpe is still solidly negative (~-1.6 to -1.64).
This is the same train-bull/test-bear regime shift as Milestone 1.3 —
confirmed the same way, by measuring the split, not assumed — except now it
hits all three legs at once: every one of BTC/ETH/SOL individually has
buy-and-hold Sharpe roughly +0.55 to +1.24 in train and roughly -1.5 to
-1.96 in test, because the three assets move together in this window and a
correlated multi-asset momentum bet doesn't diversify away a shared
directional regime flip. Train Sharpe (~+1.52) vs. test Sharpe (~-1.6) is
consequently a *wider* gap than Phase 1's single-asset result, not a
smaller one, despite having three assets to allocate across.

**The sparsemax dead zone from section 4's Jacobian finding is not a
corner case — it was hit in ~35-37% of training bars, every seed,
consistently.** That means over a third of the training series contributed
exactly zero gradient to every parameter on every step it occurred. Given
the finding above, it's worth being precise about what this does and
doesn't explain: the regime shift alone plausibly accounts for the
generalization gap, so the dead zone isn't shown to be *the* cause of poor
test performance — but losing gradient signal from over a third of training
bars is a real cost to how efficiently the model can learn from whatever
signal is there, independent of whether generalization ultimately succeeds.
Disentangling "regime shift" from "dead-zone-throttled learning" as
separate contributors is unresolved and would need an ablation (e.g. same
run under softmax, which cannot hit this particular dead zone, holding
everything else fixed) rather than a guess.

One allocator-comparison result, on the same trained parameters: sparsemax
test Sharpe (~-1.6 to -1.64) consistently beat softmax test Sharpe (~-1.7
to -1.73) at the same parameters, every seed. Sparsemax's ability to hold
exact zeros — walk away from a losing asset entirely rather than being
forced to hold a diversified floor of it — helped here, a concrete instance
of the roadmap's claim that this choice "changes the economics rather than
just the smoothness."

Open question worth an experiment rather than a guess: whether sparsemax
gradients are stable enough for end-to-end training when many weights sit at
exactly zero and their gradient is exactly zero. If they are not, the fallback
is a softmax with annealed temperature, and the comparison between the two is
itself a result worth reporting.

Sparsemax's own paper (Martins & Astudillo, ICML 2016) derives the Jacobian in
closed form over the support set, so a small support (many exact zeros) is
cheap to differentiate, not unstable in the exploding-gradient sense. The real
caveat: the Jacobian is piecewise-linear and non-smooth exactly where the
support set changes, i.e. where a weight crosses between zero and nonzero, so
optimization can behave less smoothly near those transitions than under
softmax. If that turns out to matter in practice, `entmax` (Peters, Niculae &
Martins, ACL 2019) is the better fallback to try before dropping to plain
softmax — it continuously interpolates between softmax (`alpha -> 1`) and
sparsemax (`alpha = 2`), giving a tunable middle ground rather than an
all-or-nothing choice.

**This open question now has a concrete, tested answer (2026-08-19,
`tests/test_gradients.py`), and it's a real limitation, not just a
hypothetical one flagged for later.** The closed-form Jacobian is
`J = diag(s) - (1/|S|) s s^T` over the support `S`. When the support has more
than one element, differentiating `sum(sparsemax(scores)**2)` gives a finite,
nonzero gradient, exactly as the paper implies. But when the support
collapses to exactly one asset — a decisive, one-hot-like allocation, which
is precisely what a confident strategy signal produces — `|S|=1` makes
`diag(s)` and `s @ s.T` numerically identical on that one coordinate, so `J`
is **exactly zero**, verified to `1e-10`, not merely small. This is a genuine
dead zone: the same "signal dies" failure mode `relaxations.py`'s whole
design exists to avoid, reappearing one level up in the portfolio allocator,
triggered by the strategy being *confident* rather than by any bug. It means
a sparsemax-allocated portfolio strategy that trains toward high-conviction
single-asset bets will silently stop receiving gradient right as it gets
there. Softmax does not have this exact problem — its Jacobian
`diag(p) - p p^T` only vanishes in the `tau -> 0` limit, not at any finite
concentration — which is a real, concrete reason `entmax` or an
annealed-temperature softmax may be worth trying over sparsemax for training,
not just a theoretical fallback. Not yet resolved: whether this dead zone is
reached in practice during real training (needs the not-yet-run multi-asset
experiment noted above), or is rare enough at realistic score scales to not
matter.

---

## 5. Phase 3 — baselines

Nothing about Phase 1 or 2 shows that gradients are *better*, only that they
work. Phase 3 supplies the comparison.

- **CMA-ES** via `evosax` (`RobertTLange/evosax`; Lange, GECCO 2023 Companion,
  arXiv:2212.04180). Current API (v0.2.0+, under `evosax.algorithms`) is the
  standard `ask`/`tell` ES loop, fully `jit`/`vmap`/`scan`-compatible:
  `es = CMA_ES(population_size=..., solution=...)`, then
  `population, state = es.ask(key, state, params)` and
  `state, metrics = es.tell(key, population, fitness, state, params)`. The
  closest competitor: derivative-free, handles the hard non-differentiable
  objective directly, strong on low-dimensional problems. Expect it to win on
  the EMA strategy, which has three parameters. Say so if it does.
- **Bayesian optimization** for the low-budget regime. JAX-native options
  (`bayex`, `boax`) exist but their own docs describe them as minimal,
  personally-maintained implementations not meant for production use. For
  ~3-10 continuous dims against a Sharpe objective on a tight budget
  (~50-200 evals), the better-supported choice is **BoTorch** run directly, or
  **Ax** (Meta's wrapper around it) if a higher-level interface is preferred;
  **Optuna** with its BoTorch sampler is a lighter middle option. All three
  treat the JAX objective as an opaque black box, which is fine here since
  Phase 3's whole point is comparing gradient-based against gradient-free
  methods on equal footing.
- **PPO / RL**, framing the backtest as an environment. The most work, and the
  weakest fit; sequence it last and cut it if the paper does not need it.
  **PureJaxRL** (`luchris429/purejaxrl`) paired with **Gymnax** is the current
  JAX-native citation pair for this — end-to-end JAX training loops reporting
  large speedups over CPU-GPU-transfer RL setups. Backtest-as-MDP is
  well-trodden in the trading-RL literature; the standard formulation is a
  continuous action bounded to `[-1, 1]` for target position weight, state as a
  window of recent prices/returns/indicators, and reward as **log return minus
  a turnover penalty** rather than raw P&L, since raw P&L as reward is known to
  induce variance-seeking, overfit-prone policies.

The honest hypothesis to test: gradient methods should pull ahead as parameter
count grows, since CMA-ES's full covariance matrix costs `O(n^2)` per
iteration, becoming impractical somewhere around a hundred to a few hundred
parameters (Hansen's CMA-ES tutorials, arXiv:1604.00772, put its normal
domain of application at 5 to a few hundred dimensions) — not "a few dozen"
as earlier drafts of this document claimed. That means the decisive experiment
is a neural signal generator with hundreds of parameters, not the
three-parameter EMA. Plan the compute for that.

**CMA-ES baseline — built and run on 2026-08-19**
(`experiments/phase3_cma_es.py`, `tests/test_phase3_cma_es.py`). `evosax`
0.3.1 installed; its `evosax.algorithms.CMA_ES` ask/tell API matches what
was researched, unchanged from the v0.2.0+ description above. (Windows
note: a plain `pip install evosax` pulls in `flax` -> `orbax-checkpoint`,
whose wheel has test-fixture paths deep enough to exceed Windows'
`MAX_PATH` when combined with this project's already-long path, and aborts
the install with `WinError 206`. `pip install evosax --no-deps` +
`pip install flax --no-deps` sidesteps it — core CMA-ES doesn't touch
`orbax-checkpoint` at import time. Documented in `requirements.txt`.)

Result, same problem and evaluation-unit budget as Milestone 1.4's
`compare_optimizers.py` (500 units; CMA-ES spends `population_size=8` units
per generation, 62 generations): **the roadmap's own prediction came true,
but not for the reason expected, and not fairly against gradient descent as
first run.** Unbounded CMA-ES's hard-mode test Sharpe spread
(`[+0.144, +1.477]`) looked like a clean win over gradient descent's
(`[-0.028, +0.033]`) — until inspecting *why*. Every seed converged to an
astronomical half-life (94 to 10,638 days, against a 297-bar test window),
which freezes the EMA gap to a near-zero signal (`~1e-6` to `~1e-8`) for
the entire test period. Under hard-mode's `sign()`, even a microscopic
nonzero value still discretizes into a full `+/-1` bet — so the "strategy"
takes at most 1-7 trades across the whole test window (checked directly:
`positions` are `[-1, 0]` or `[0, 1]`, not a real crossover series) and pays
almost no transaction cost. That is not a trading strategy CMA-ES
discovered; it is CMA-ES exploiting a blind spot in the hard-mode
objective — a near-static position minimizes cost drag and still banks
whatever a single, largely arbitrary directional bet happens to net. The
soft surrogate gradient descent is stuck with is naturally immune to this
exact exploit: `tanh(signal / tau)` maps a `~1e-6` signal to a `~1e-6`
position, not a saturated `+/-1` one, so there is no gradient incentive to
find this degenerate region in the first place. A real, on-thesis
illustration of how smoothing changes not just differentiability but what
counts as "confident enough to bet everything."

It also exposed a real asymmetry in the experimental design, not just in
the strategy: `compare_optimizers.py`'s random search and grid are confined
to `log_hl_fast in [log 2, log 30]` by construction, so they were never
able to wander into this region — CMA-ES, unconstrained, could. Re-run with
CMA-ES clipped ("bounded", both before scoring and before feeding candidates
back to `tell`) to that identical box for a genuinely fair comparison:
`test_hard` spread `[-0.172, +0.842]`, and — this is the more interesting
result — **bimodal by seed**, not a clean win. Three seeds converged tightly
to `hl_fast ~= 7` and identical `test_hard = +0.842`; two converged to
`hl_fast ~= 27.4-27.5` and identical `test_hard = -0.172`, a *worse* result
than gradient descent's best seed. Gradient descent, by contrast, converged
to essentially the same `hl_fast ~= 17.5-17.7` and a narrow `test_hard`
band every single seed, regardless of random init. Read plainly: bounded
CMA-ES explores more of the landscape and can find a better optimum than
gradient descent's single, highly consistent local optimum — but it can
just as easily find a worse one, and "expect it to win" is too simple a
summary for what actually happened across three separate runs of the same
comparison.

Not yet resolved, flagged rather than guessed at: whether the two bounded
CMA-ES optima (`hl_fast ~= 7` vs. `~= 27`) are both genuine local optima of
the true hard-mode landscape or an artifact of only 5 seeds and 62
generations; and Bayesian optimization / PPO-RL baselines (both bulleted
above) remain unbuilt.

---

## 6. Phase 4 — the temperature study and the paper

The centerpiece. `tau` controls a trade-off that, as far as I can tell, nobody
has characterized quantitatively for backtesting.

Quantities to measure across a `tau` sweep:

1. **Faithfulness gap** — `|Sharpe_hard(theta) - Sharpe_soft(theta, tau)|` at
   the same parameters. Should go to zero as `tau -> 0`.
2. **Gradient signal-to-noise** — magnitude of the gradient relative to its
   variance across data subsamples. Should collapse as `tau -> 0`, because the
   soft strategy becomes a step function again.
3. **Optimization success** — final hard-mode training Sharpe after a fixed
   budget.
4. **Generalization gap** — train minus test Sharpe, both hard-mode.

The claim to test: (1) and (2) pull in opposite directions, so there is an
interior optimum, and the practitioner's instinct to anneal `tau` toward zero
is wrong past some point.

A second, more interesting hypothesis concerns overfitting. A soft simulator
cannot express strategies that depend on knife-edge threshold crossings, which
is precisely the class of strategy that overfits a backtest most severely.
If that holds, `tau` acts as a regularizer, and moderate `tau` should show a
*smaller* generalization gap than small `tau` even after accounting for the
lower training score. That would be a genuinely useful finding, and it is
falsifiable, which is the main thing.

Protocol requirements, all of which exist to keep the result from being an
artifact of the experimental setup:

- Multiple assets and multiple time windows. One BTC series is an anecdote.
- Fixed seeds, reported, with the full sweep runnable from one script.
- Walk-forward rather than a single chronological split, once Phase 2 makes it
  affordable.
- Every headline number hard-mode. Soft-mode numbers appear only in the
  faithfulness plot, where they are the subject.

Prior art to position against: DiffQuant (`YuriyKolesnikov/diffquant`,
PyTorch) is the closest thing found, and it does match the description closely
— gradients flow from Sharpe ratio back through PnL and position via a
smoothed absolute value for transaction costs, the same non-differentiability
problem this project solves for `smooth_abs`. But it is a small, recent
(2026), single-author open-source project (14 stars, MIT license, README
states "This is research, not a production-ready system"), not a
peer-reviewed paper. Cite it as a GitHub project, not as established academic
prior art, and treat its low visibility as a reason the gap this project fills
is still open rather than as a reason to lean on it for validation. The
contribution here is the JAX-native `lax.scan` formulation, the systematic
relaxation library, and the temperature analysis. The framework alone is not a
paper.

**Tau sweep — built and run on 2026-08-19**
(`experiments/phase4_tau_sweep.py`, `tests/test_phase4_tau_sweep.py`, 9
tests). 3 assets (BTC/ETH/SOL) x 7 tau values
(`1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001`, log-spaced across three orders
of magnitude) x 5 seeds = 105 independent 250-step training runs, all four
protocol quantities measured, every headline number hard-mode. A built-in
consistency check paid off before trusting anything else: BTC alone at
`tau=0.1` reproduced Milestone 1.3's exact `test_hard_sharpe` values
(`-0.028, +0.033, +0.033, +0.033, +0.033`) bit-for-bit, confirming the
reused code paths (`ema_crossover_signal`, `BacktestConfig`, `simulate`)
behave identically here as they did there.

**Per-tau summary (mean across the 3 assets x 5 seeds = 15 runs per row):**

```
tau      faithfulness_gap   grad_snr   train_hard   test_hard   gen_gap
1.0      0.897              1.72       +0.172       +0.317      -0.145
0.3      0.262              3.20       +0.119       +0.328      -0.209
0.1      0.245              2.85       +0.121       +0.273      -0.152
0.03     0.260              2.86       +0.202       +0.243      -0.041
0.01     0.262              3.55       +0.208       +0.208      -0.000
0.003    0.202              3.61       +0.326       +0.360      -0.034
0.001    0.123              3.09       +0.449       +0.489      -0.040
```

Taking each of the roadmap's four quantities in turn, honestly:

1. **Faithfulness gap does shrink as `tau -> 0`, roughly as predicted** —
   from `0.897` at `tau=1.0` down to `0.123` at `tau=0.001` — but not
   monotonically. It plateaus around `0.24-0.26` for the middle three tau
   values (`0.1, 0.03, 0.01`) before the real drop-off below `tau=0.01`.
   The overall direction is confirmed; the smooth textbook curve is not.

2. **Gradient signal-to-noise does NOT collapse as `tau -> 0` anywhere in
   this tested range — the opposite of the roadmap's own stated
   hypothesis.** SNR rises from `1.72` at `tau=1.0` to a plateau around
   `2.9-3.6` for every smaller tau tested, staying elevated even at the
   smallest value tried (`3.09` at `tau=0.001`). This is reported as a
   genuine, falsifying result within the tested range, not explained away:
   either the predicted collapse only appears at tau smaller than `0.001`
   (not yet tested — a natural next step, not assumed), or the specific
   operationalization here (`||mean grad|| / ||std grad||` across
   contiguous block-resampled sub-windows of the training series, measured
   at each run's random initial theta) doesn't capture whatever the
   original intuition had in mind, or the hypothesis is simply wrong for
   this problem. All three are live possibilities; none is assumed.

3. **Optimization success (hard-mode train Sharpe) improves as `tau`
   shrinks** — `+0.172` at `tau=1.0` up to `+0.449` at `tau=0.001`,
   essentially monotonic. Consistent with (1) and (2): if the soft
   surrogate gets more faithful to the true objective *and* the gradient
   doesn't degrade as tau shrinks, there is no mechanism here for smaller
   tau to hurt optimization, and it doesn't.

4. **Generalization gap is small and mostly negative throughout (test
   Sharpe matching or beating train Sharpe), but the average conceals
   sharp asset-level heterogeneity.** BTC alone reproduces Milestone 1.3's
   poor generalization exactly (confirmed above) — but ETH and SOL,
   trained the same way at the same tau, generalize far better: at
   `tau=0.1`, BTC's `test_hard` sits at `~0.03` while ETH's is `~0.2-0.5`
   and SOL's is `~0.1-0.7`, despite section 4's finding that *all three*
   assets individually flip from a bullish buy-and-hold Sharpe in train to
   a bearish one in test. That means BTC's trained strategy and ETH/SOL's
   trained strategies are behaving differently under the same regime
   shift — plausibly BTC's collapses toward the same long-biased momentum
   pattern Milestone 1.3 found, while ETH/SOL's don't, but this is a
   plausible mechanism, not a verified one; checking the actual position
   signs during test for each asset would confirm or refute it, and hasn't
   been done. Flagged as the one loose thread in this run most worth
   pulling before treating the generalization numbers as settled.

**Verdict on the central claims, stated plainly: neither is supported by
this run.** The roadmap's central hypothesis — that faithfulness and
gradient SNR pull in opposite directions, producing an interior optimum
tau where annealing further hurts — predicts a tradeoff that would show up
as one of the four quantities getting worse as tau shrinks. None of them
do, anywhere in `[0.001, 1.0]`: faithfulness improves, SNR does not
degrade, optimization improves, and the (heterogeneous) generalization
picture doesn't show a clear worst point at small tau either. The simplest
honest reading of this data is "smaller tau looks better on every axis
measured, at least down to 0.001" — not the interior-optimum story the
roadmap set out to find. That is a legitimate, falsifiable result and is
reported as one, not smoothed over to match the hypothesis. The second
hypothesis (tau as an implicit regularizer against overfitting) isn't
cleanly testable in this run either, because there usually isn't much
overfitting to regularize against in the cross-asset average — BTC alone
overfits (matching Milestone 1.3), but ETH/SOL mostly don't, and averaging
across three assets with genuinely different generalization behavior
launders that heterogeneity into a misleadingly small mean gap.

**SNR decomposition (2026-08-20) — the working hypothesis this motivated
was wrong, corrected here rather than left standing.** `gradient_snr` was
split into its numerator and denominator (`gradient_mean_norm`,
`gradient_std_norm`; see `experiments/phase4_tau_sweep.py`'s
`gradient_snr_components`), and the sweep re-run to log both. The working
hypothesis going in (recorded in the companion research vault,
`Hypotheses/boundary-density-explains-snr-result.md`) was that real market
signals avoid clustering near the decision boundary, so neither classical
low-tau failure mode — shrinking gradient magnitude, or amplified
injected-noise variance — would actually trigger. **The decomposed numbers
say otherwise.** Per-tau summary, mean across symbols x seeds:

| tau | mean_norm | std_norm | grad_snr |
|-----|-----------|----------|----------|
| 1.0 | 0.0070 | 0.0047 | 1.72 |
| 0.3 | 0.278 | 0.118 | 3.20 |
| 0.1 | 0.282 | 0.126 | 2.85 |
| 0.03 | 0.291 | 0.136 | 2.86 |
| 0.01 | 0.332 | 0.128 | 3.55 |
| 0.003 | 0.479 | 0.156 | 3.61 |
| 0.001 | 0.758 | 0.271 | 3.09 |

Both `mean_norm` and `std_norm` **grow** as tau shrinks from 1.0 to 0.001 —
roughly 100x and 57x respectively — not shrink, and not stay flat. The
"avoids the boundary" framing predicted flat-or-shrinking magnitude; that
isn't what happened. The more precise mechanism, not yet directly verified
but consistent with `soft_sign`'s own math: `tanh(x/tau)`'s derivative
w.r.t. `x` is `(1/tau)*sech^2(x/tau)`, which is `O(1/tau)` for points near
the decision boundary (`|x|` of order `tau`) and exponentially small
elsewhere. As tau shrinks, the boundary region narrows in absolute signal
units, but any timestep that does fall inside it contributes a term
scaling like `1/tau` — so whether the aggregate gradient grows depends on
how much signal density sits near zero, not on whether real data avoids
the boundary altogether. The EMA-crossover signal apparently has enough
mass near zero for the `1/tau` amplification to dominate the narrowing
region, growing both the mean and the variance together — which is also
the more direct reason SNR doesn't collapse: it isn't that noise stays
low, it's that signal and noise grow together, with signal growing
somewhat faster in the `tau <= 0.3` range where SNR is flat-to-rising.
This is a **hypothesis about the mechanism**, built from the shape of
`tanh`'s derivative and consistent with the observed numbers, not yet
independently confirmed by directly measuring the boundary-region
occupancy fraction per tau. That measurement is the next concrete step,
not another framing exercise.

**Not yet done:** walk-forward validation (same gap as sections 4 and 5 —
still a single chronological split per asset); tau values below `0.001`,
to check whether mean_norm keeps growing without bound or eventually turns
over; the position-sign investigation into why BTC generalizes so much
worse than ETH/SOL at identical tau; and directly measuring, per tau, what
fraction of resampled-window timesteps have `|signal|` within `O(tau)` of
zero, to confirm or refute the boundary-occupancy mechanism above rather
than leaving it as a plausible story fitted after the fact.

---

## 7. Known gaps

Specific, found by reading the code. Each needs an owner and a milestone.

**Binance pagination — done (2026-08-18).** `download_binance` now loops
backward via `endTime` in 1000-bar batches until `limit` bars are collected
or a batch comes back short (start of history reached). The existing cache
at `data/BTCUSDT_1d.csv` still holds only 1000 bars — pagination unblocks a
*longer* download, it doesn't retroactively backfill the current cache — so
a fresh download with `limit` > 1000 is still needed before Phase 4's
multi-window protocol can use more history. Tested against a mocked
`requests.get` (`tests/test_data.py`), matching this project's existing
no-real-network testing convention: pagination across multiple batches,
early termination on a short batch, and the single-request path staying a
single request when `limit <= 1000`.

**Precision policy is per-file.** `jax_enable_x64` is set in
`tests/test_gradients.py` and nowhere else. Experiments will silently run in
float32 with different numerics than the tests that validate them. Centralize
it, ideally in `diffbt/__init__.py` behind an environment override.

**`smooth_clip` overshoots its bounds.** The test allows a 10% margin, which is
correct behavior for a softplus-based clip, but it means `max_leverage` is a
soft constraint. Anywhere leverage must hold exactly, the hard path has to be
used and the difference reported.

**Integration test — done.** `tests/test_integration.py` runs
data -> signal -> simulate -> loss -> `jax.grad` and asserts a finite,
non-zero gradient reaches the strategy parameters.

**`train_test_split` recomputes returns per slice.** Deliberate, and correct
for making each slice self-contained, but it means the first return of the test
split is zero rather than the true overnight move. Harmless at `T ~ 1000`,
worth a comment so nobody rediscovers it as a bug. `MultiPriceData` inherits
the same convention for the same reason (section 4).

**`sparsemax` gradients — tested, and the result matters.** No longer just
forward-property tests: `tests/test_gradients.py` now differentiates it
directly and found a real dead zone at full concentration (`|S|=1`), not
just a hypothetical one. Full writeup in section 4, since it surfaced during
Phase 2's portfolio work rather than as a standalone gap.

**Long-short portfolios are not implemented.** Phase 2's bullet list calls
for "a different projection" for long-short without specifying one.
`simulate_portfolio` is long-only (sparsemax/softmax onto the simplex) for
now; inventing an unspecified signed-allocation projection risked shipping
an untested, possibly-wrong economic model just to check a box. Needs an
owner and an actual design, not a guess.

**Real multi-asset experiment — done (2026-08-19).** `experiments/phase2_portfolio.py`
runs the trainable multi-asset EMA crossover against real `BTCUSDT`,
`ETHUSDT`, and `SOLUSDT` data. Full result in section 4: 5/5 seeds beat
random init, but the same regime shift as Milestone 1.3 hits all three
assets at once, and the sparsemax dead zone was empirically reached in
~35-37% of training bars — confirmed, not merely theoretical. Disentangling
how much of the generalization gap is the regime shift versus dead-zone-
throttled learning is unresolved and would need a controlled ablation, not
a guess (see section 4).

---

## 8. Sequencing

```
done ->  backtest.py + tests          Milestone 1.1
done ->  losses.py + tests            Milestone 1.2
done ->  integration test             closed the gap above
done ->  phase1_ema.py                Milestone 1.3   first real result (regime-shift finding)
done ->  compare_optimizers.py        Milestone 1.4   first comparison (no clean winner, honestly reported)
done ->  binance pagination           unblocks Phase 4 (fresh download still needed to use it)
done ->  multi-asset (long-only)      Phase 2   real 3-asset result, sparsemax dead zone confirmed
done ->  CMA-ES baseline              Phase 3   bimodal vs. GD's single optimum; unbounded exploit found + fixed
done ->  tau sweep                    Phase 4   central hypothesis falsified within [0.001, 1.0] -- see section 6
now  ->  long-short, Bayesian opt / PPO-RL baselines, walk-forward, or the tau<0.001 / position-sign follow-ups
```

Build one file at a time, tests green before moving on. That rule has worked
for the first two files and there is no reason to abandon it now.

---

## 9. Housekeeping

`CLAUDE.md` said the Binance download was outstanding and that two of six
files were done; both were stale as of this document and are now updated
alongside this section, since Milestone 1.1 has landed.

The working tree is entirely uncommitted apart from the README. Committing
`relaxations.py`, `data.py`, and their tests as a green baseline should happen
before `backtest.py` starts, so there is something to bisect back to.

`.claude/`, `.claude-flow/`, `.agents/`, `.swarm/`, and `ruvector.db` are tool
scaffolding from the harness, not project source. They belong in `.gitignore`.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
