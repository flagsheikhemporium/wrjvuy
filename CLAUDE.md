# diffbt — Project Memory

> This file is read at the start of every session. It holds the project's
> vision, architecture, and current progress so context is never lost.

## Vision (one sentence)

A JAX-native research framework that makes financial backtesting fully
differentiable, enabling end-to-end optimization and systematic research in
quantitative trading.

## What we are building

A JAX-native differentiable backtesting framework that transforms the entire
trading pipeline into a differentiable computational graph. Unlike traditional
backtesting engines that only evaluate a strategy after simulation, this
framework enables end-to-end gradient-based optimization by letting gradients
flow through every stage: signal generation, portfolio allocation, transaction
costs, execution approximations, and risk metrics such as the Sharpe ratio.

To do this, the framework replaces non-differentiable operations
(threshold-based trade execution, argmax portfolio selection, indicator
functions) with mathematically sound smooth relaxations, while staying faithful
to realistic trading constraints.

It is modular and research-oriented: it supports both rule-based and neural
strategies, multiple optimizers (gradient descent, CMA-ES, Bayesian
optimization, RL), and interchangeable execution and transaction-cost models.

## The ultimate goal

A reusable JAX ecosystem for differentiable quantitative research — analogous
to how PyTorch is a general framework for deep learning — rather than a single
application or trading strategy.

## Research questions this platform is meant to study

- Gradient-based strategy optimization
- Differentiable market simulation
- Portfolio optimization
- Execution modeling
- Risk-aware learning
- The effects of smooth approximations on optimization performance and
  backtest overfitting

## Novelty

No JAX-native, end-to-end differentiable backtester exists. The closest thing
found is DiffQuant (PyTorch, `YuriyKolesnikov/diffquant`) — a small,
single-author 2026 open-source project, not a peer-reviewed paper, so treat it
as a GitHub reference point rather than established prior art. The core
contribution here: assembling the smooth relaxations rigorously in JAX with
`jax.lax.scan`, plus a systematic study of how the relaxation temperature
`tau` trades gradient flow against faithfulness to the real (hard) strategy.

## The one idea that makes it work

A hard rule like `position = sign(signal)` has zero gradient almost everywhere.
Replace it with a smooth proxy, e.g. `position = tanh(signal / tau)`. As
`tau -> 0` this recovers the hard rule; for `tau > 0` gradients flow.
`jax.lax.scan` threads those gradients backward through every timestep.

## Architecture and build order

    diffbt/
      relaxations.py   File 1  smooth proxy ops         [DONE, tested]
      data.py          File 2  load/download OHLCV      [DONE, tested]
      backtest.py      File 3  lax.scan simulation core  [DONE, tested]
      losses.py        File 4  Sharpe / return metrics   [DONE, tested]
    experiments/
      phase1_ema.py            trainable EMA-crossover strategy  [DONE, tested]
      compare_optimizers.py    gradient descent vs random search [DONE, tested]
    tests/
      test_gradients.py        relaxations   [DONE]
      test_data.py             data          [DONE]
      test_backtest.py         backtest      [DONE]
      test_losses.py           losses        [DONE]
      test_integration.py      full pipeline [DONE]
      test_phase1_ema.py       EMA strategy  [DONE]
      test_compare_optimizers.py  search comparison [DONE]

Rule: build ONE file at a time, write tests, confirm green, then move on.
Phase 1 is complete as of 2026-08-17 — 77/77 tests passing. See
docs/ROADMAP.md section 3 for the honest empirical results (Milestone 1.3's
own "beats random init" bar was not met, root-caused to a train-bull/test-bear
regime shift in the single chronological split; Milestone 1.4 found no clean
winner among gradient descent, random search, and grid search). Both are
real findings, not bugs, and both point at the same known gap: a single
chronological split, already flagged as provisional pending Phase 2's
walk-forward protocol.

## Roadmap

- Phase 1 — single-asset EMA crossover; prove gradients optimize a real
  strategy. **Complete** (6 of 6 files done, 77 tests green). Binance
  pagination also done.
- Phase 2 — multi-asset; sparsemax portfolio weights; proportional costs.
  **Core capability built and tested, plus a real 3-asset experiment run**
  (`MultiPriceData`/`load_prices_multi`, `PortfolioBacktestConfig`/
  `simulate_portfolio`, `experiments/phase2_portfolio.py`; long-only).
  Not yet done: long-short (unspecified projection, scoped out rather than
  guessed at).
- Phase 3 — baselines: CMA-ES (evosax), PPO / RL, Bayesian optimization.
  **CMA-ES done** (`experiments/phase3_cma_es.py`). Bimodal vs. gradient
  descent's single consistent optimum on the bounded (fair) comparison; an
  unbounded run's apparent win turned out to be an exploit of hard-mode
  discretization, found and diagnosed before being reported as a real
  result. Not yet done: Bayesian optimization, PPO/RL.
- Phase 4 — the paper: theory of why gradient methods do / don't overfit,
  with the temperature (`tau`) analysis as the centerpiece. **Tau sweep
  done** (`experiments/phase4_tau_sweep.py`, 3 assets x 7 tau x 5 seeds).
  Result falsifies the roadmap's own central hypothesis within
  `[0.001, 1.0]`: faithfulness gap shrinks as expected, but gradient SNR
  does *not* collapse as tau shrinks (rises then plateaus instead) — the
  opposite of what was predicted — so no interior-optimum tradeoff shows
  up; smaller tau looks better on nearly every axis measured in this range.
  Reported as a real finding, not smoothed over. Not yet done: walk-forward,
  tau below 0.001, and a position-sign investigation into why BTC
  generalizes far worse than ETH/SOL at identical tau.

## Environment

- Windows, Python 3.11.9, JAX 0.10.2 in `.venv` (works).
- Data source: Binance BTC/USDT daily candles (free, no API key), cached to
  `data/`. Offline synthetic fallback exists for CI / no-network.

## Current status (2026-08-17)

Phase 1 is complete: all 6 files built and tested, 77/77 tests passing.
`backtest.py` implements `simulate()` with a `hard`/`soft` switch on
`BacktestConfig`, sharing all accounting between the two modes as the design
invariants require; both `BacktestConfig` and `BacktestResult` are
registered as JAX pytrees so `jax.jit(simulate)` works with no
`static_argnames`. `losses.py` adds Sharpe, Sortino, Calmar, and a soft
max-drawdown built from `logsumexp`. `phase1_ema.py` trains a real EMA
crossover (half-lives as continuous decay coefficients, not integer
windows) and `compare_optimizers.py` runs it against random search and a
grid on an equal evaluation budget.

Both experiments produced real, honestly-reported results rather than
clean wins: the chronological 70/30 split puts a strong bull market in
train and a strong bear market in test, so the trained strategy's own
"beats random init out-of-sample" bar was not met (root cause confirmed,
not assumed), and the optimizer comparison found no method cleanly ahead.
Neither is a defect — both are the same known limitation (a single
chronological split) already flagged as provisional pending Phase 2's
walk-forward protocol, and Phase 4's tau sweep is designed to study exactly
this kind of generalization gap. Full detail, including the numerical
caveats the tests surfaced along the way (`smooth_clip`'s `O(tau)` boundary
residual, `soft_sign`'s pointwise-not-uniform convergence, and the anti-
collapse guard's float64 addition-absorption floor around `raw_gap ~= -36`),
is in `docs/ROADMAP.md`.

`download_binance` now paginates past the API's 1000-bar single-request cap
via `endTime` looping (tested against a mocked `requests.get`, no real
network call in the suite). The current cache at `data/BTCUSDT_1d.csv`
still holds only 1000 bars — pagination unblocks a longer download, it
doesn't retroactively backfill what's already cached — so a fresh download
with a larger `limit` is still needed before Phase 4's multi-window
protocol has more history to work with.

Phase 2's core capability is built and tested on top of that (2026-08-19):
`MultiPriceData` and `load_prices_multi` (`diffbt/data.py`) reuse
`load_prices` per symbol and inner-join on dates; `PortfolioBacktestConfig`
and `simulate_portfolio` (`diffbt/backtest.py`) generalize the scan carry
from a scalar position to an `(N,)` weight vector on the simplex, with an
`allocator: "sparsemax" | "softmax"` choice instead of a `hard` flag, since
sparsemax is already an exact projection rather than a temperature-relaxed
proxy. 22 new tests, 99/99 total suite green. Both additive — Phase 1's
`PriceData`/`load_prices` and `BacktestConfig`/`simulate` are untouched.

One real finding surfaced while testing sparsemax's gradient directly for
the first time: its closed-form Jacobian is **exactly zero**, not just
small, whenever the allocation fully concentrates onto one asset
(`|S|=1`) — a genuine dead zone matching the same "signal dies" failure
mode the whole relaxations library exists to avoid, now confirmed one level
up in the portfolio allocator. Full mechanism and implications in
`docs/ROADMAP.md` section 4.

That finding was then tested for real, not left as a lab curiosity:
`ETHUSDT` and `SOLUSDT` were downloaded and cached alongside `BTCUSDT`
(1000 bars each), and `experiments/phase2_portfolio.py` trains a
per-asset EMA crossover against `simulate_portfolio` across 5 seeds. Result:
5/5 seeds beat their own random init (the opposite of Milestone 1.3), but
that's a low bar here — random-init test Sharpe is catastrophically bad
(~-1.77) — and trained test Sharpe stays solidly negative (~-1.6). Same
root cause as Milestone 1.3, confirmed by measuring the split: all three
assets individually flip from strongly positive buy-and-hold Sharpe in
train to strongly negative in test, since BTC/ETH/SOL move together in this
window and a correlated multi-asset bet doesn't diversify away a shared
regime flip — which is why the train/test gap here is *wider* than the
single-asset case, not narrower. And the sparsemax dead zone wasn't
theoretical: it was hit in ~35-37% of training bars, every seed. Whether
that dead zone actually worsened generalization (versus the regime shift
alone explaining everything) is unresolved — would need a controlled
ablation. 30 more tests added (107/107 suite green).

Scoped out rather than guessed at: long-short portfolios (the roadmap calls
for "a different projection" without specifying one).

Phase 3's CMA-ES baseline followed the same day (`experiments/phase3_cma_es.py`,
`evosax` 0.3.1 — installed via `pip install evosax --no-deps` +
`pip install flax --no-deps`, since a plain install hits a Windows
`MAX_PATH` failure through `orbax-checkpoint`'s deeply-nested test
fixtures; see `requirements.txt`). Same problem, budget, and reporting
conventions as Milestone 1.4. First run (unconstrained CMA-ES) looked like
a clean win over gradient descent — until inspection showed every seed had
converged to an absurd half-life (thousands of days against a 297-bar test
window), freezing the signal near zero and producing 1-7 trades total: not
a strategy, an exploit of hard-mode's `sign()` discretizing even a
microscopic value into a full bet while paying almost no turnover cost.
Re-run with CMA-ES clipped to the same bounded box `compare_optimizers.py`'s
random search and grid already use (they could never reach that region;
CMA-ES could, which was itself a fairness gap in the first comparison) —
bimodal result: 3/5 seeds converge to one optimum (`test_hard = +0.842`),
2/5 to a distinctly worse one (`-0.172`), while gradient descent converges
to essentially the same mediocre optimum every single seed. Read as "CMA-ES
explores more of the landscape, for better or worse," not "CMA-ES wins."
7 more tests, 114/114 suite green.

Phase 4's tau sweep followed the same day (`experiments/phase4_tau_sweep.py`):
105 runs (3 assets x 7 log-spaced tau from 1.0 to 0.001 x 5 seeds), all four
protocol quantities measured, every headline number hard-mode. A built-in
sanity check paid off before trusting anything else: BTC alone at `tau=0.1`
reproduced Milestone 1.3's exact `test_hard_sharpe` values bit-for-bit,
confirming the reused code behaves identically here. The result: **the
roadmap's own central hypothesis does not hold in the tested range.**
Faithfulness gap shrinks as `tau -> 0`, as expected. Gradient
signal-to-noise does not collapse — it rises then plateaus, the opposite of
the prediction that motivated the whole sweep. Optimization success
improves as tau shrinks. None of the four quantities gets worse at small
tau, so there is no interior-optimum tradeoff to find in `[0.001, 1.0]` —
"smaller tau looks better on every axis measured" is the honest reading,
not the tradeoff the roadmap set out to demonstrate. Generalization is the
one genuinely open thread: BTC alone reproduces Milestone 1.3's poor
out-of-sample result, but ETH and SOL generalize much better at the same
tau despite all three assets sharing the same bull-train/bear-test regime
flip (section 4) — a real, unexplained asset-level difference, not yet
investigated by checking what each asset's trained strategy is actually
doing during test. 9 more tests, 123/123 suite green.

Binance download is done: `data/BTCUSDT_1d.csv`, `ETHUSDT_1d.csv`, and
`SOLUSDT_1d.csv` each hold 1000 real daily bars.

A research visualization pipeline followed (2026-08-20): `analysis/`
(schema, loaders, statistics, aggregations), `visualization/` (publication
figures, Plotly interactive explorer, centralized style), `scripts/
generate_figures.py`, and `paper/tikz/` conceptual diagrams. Full
architecture, uncertainty methodology, and the figure registry are in
`docs/VISUALIZATION.md` — not duplicated here. `experiments/
phase4_tau_sweep.py` now also persists every run to `results/raw/
phase4_tau_sweep.csv` (it previously only printed to stdout); this was a
prerequisite for any figure pipeline, not a side effect of wanting plots.
`gradient_snr` was decomposed the same day into `gradient_snr_components`
(returning `mean_norm`/`std_norm` separately, not just the ratio) so
Figures 2 and 3 can check whether the numerator or denominator explains
Figure 1's behavior. Two of the eight required figures (direction
consistency, walk-forward) are infrastructure-only — the data they need
doesn't exist in any current experiment, and generating a plausible-
looking figure without it would misrepresent the evidence; both raise
`NotImplementedError` naming exactly what's missing rather than being
silently skipped.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
