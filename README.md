> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# diffbt

**A JAX-native differentiable backtester built to answer one question: when you replace injected sampling noise with real, non-stationary market data, does the textbook temperature/gradient-quality tradeoff from continuous-relaxation research still hold?**

188 tests passing · 4 research phases complete · one working hypothesis falsified by its own experiment

---

## The finding this project exists to explain

Continuous-relaxation research — Gumbel-Softmax, the Concrete distribution, straight-through estimators — comes with a familiar rule of thumb: push the relaxation temperature `tau` toward zero to recover exact discrete behavior, and gradient quality gets worse along the way. Low `tau` means high variance (injected sampling noise gets divided by `tau`) or a vanishing gradient magnitude (the relaxation saturates). Either way, `tau -> 0` is something you pay for.

This project built a differentiable backtester specifically to test that rule against real financial time series. It ran a 105-run sweep (3 assets x 7 `tau` values spanning `[0.001, 1.0]` x 5 seeds) to measure the effect directly. The result contradicts the premise the sweep was designed around: **gradient signal-to-noise does not collapse as `tau` shrinks — it rises, then plateaus.** Every quantity measured (faithfulness, gradient SNR, optimization success, generalization) gets better or stays flat as `tau` shrinks within the tested range. There is no interior-optimum tradeoff to find here.

That is not a bug in the sweep. Before the result was trusted, it was checked against a bit-exact reproduction of an earlier single-asset result (see `docs/ROADMAP.md` section 6). It is a real anomaly, and the current, active line of work is finding out why. Our recent SNR decomposition shows that as `tau` shrinks, both the gradient mean norm and standard deviation norm *grow* massively (by ~100x and ~57x respectively), driven by signal density near the decision boundary. Signal and noise grow together, preventing the SNR collapse.

## The one idea that makes gradient-based backtesting possible at all

A hard trading rule like

```python
position = sign(signal)          # +1 long, -1 short
```

has **zero gradient almost everywhere** — gradient descent has nothing to follow. `diffbt` replaces each such rule with a smooth proxy controlled by a temperature `tau`:

```python
position = tanh(signal / tau)    # differentiable everywhere
```

As `tau -> 0` this recovers the exact hard rule; for `tau > 0` gradients flow. `jax.lax.scan` threads those gradients backward through every timestep of the simulation, sharing one accounting path between the `hard` (real) and `soft` (trainable) mode so the two are always measuring the same strategy. The same principle covers every non-differentiable operation in a backtest: thresholds, `abs()` in transaction costs, `argmax` portfolio selection, and indicator functions all get a smooth relaxation instead of being approximated away.

![3D Loss Landscape of the Differentiable Surrogate](figures/publication/figure_09_loss_landscape.png)

## Why this is novel

No JAX-native, end-to-end differentiable backtester with a systematic temperature study exists. This was checked directly, not assumed:

- **DiffQuant** (PyTorch, `YuriyKolesnikov/diffquant`) is the closest prior art — a small, single-author, unreviewed repository, not a peer-reviewed result.
- **`richwomanbtc/jaxbt`** is a JAX differentiable backtester, but on inspection it has no smooth relaxations, no temperature parameter, and no gradient analysis — an early WIP, not a study of the same question.
- The temperature/gradient-quality tradeoff itself is well established for *stochastic* relaxations (Jang et al. 2017; Paulus et al., NeurIPS 2020), but that mechanism — noise injected into the reparameterization, then divided by `tau` — doesn't exist in `diffbt`'s deterministic relaxations. Whether the literature's intuition transfers anyway is exactly what this project tests, and so far, in the tested range, it doesn't.

## Architecture

```
diffbt/
  relaxations.py   158 lines   smooth proxy ops: soft_sign, smooth_gate,
                                smooth_abs, smooth_clip, sparsemax
  data.py          262 lines   Binance OHLCV download + cache, single- and
                                multi-asset containers, chronological split
  backtest.py      245 lines   jax.lax.scan simulation core; hard/soft share
                                one accounting path; single- and multi-asset
  losses.py        102 lines   Sharpe, Sortino, Calmar, soft max-drawdown
experiments/
  phase1_ema.py            172 lines   trainable EMA-crossover strategy
  compare_optimizers.py    221 lines   gradient descent vs. random/grid search
  phase2_portfolio.py      183 lines   multi-asset, sparsemax allocation
  phase3_cma_es.py         192 lines   CMA-ES (evosax) vs. gradient descent
  phase4_tau_sweep.py      212 lines   the temperature sweep (see above)
tests/
  10 files, 188 tests, all green
data/
  BTCUSDT_1d.csv, ETHUSDT_1d.csv, SOLUSDT_1d.csv — 1000 real daily bars each,
  free Binance public API, no key required
```

## Empirical results, reported honestly

Every result below is what the experiment actually produced — including the ones that didn't confirm what they set out to test. Full mechanism and numbers in `docs/ROADMAP.md`.

| Phase | What was tested | Result |
|-------|------------------|--------|
| 1 — single-asset EMA | Do gradients optimize a real strategy? | Yes, but the trained strategy did not beat its own random init out-of-sample — root-caused to a chronological split that puts a bull market in train and a bear market in test, not a bug. |
| 1 — optimizer comparison | Gradient descent vs. random search vs. grid | No method cleanly ahead on an equal evaluation budget. |
| 2 — multi-asset portfolio | Sparsemax allocation, long-only, 3 real assets | Sparsemax's gradient is **exactly zero**, not approximately, whenever allocation fully concentrates on one asset — confirmed analytically and hit in 35-37% of training bars in a real run, every seed. |
| 3 — CMA-ES baseline | Derivative-free vs. gradient-based, fair (bounded) comparison | CMA-ES is bimodal — 3/5 seeds reach one optimum, 2/5 a distinctly worse one — while gradient descent converges to the same mediocre optimum every seed. An earlier *unbounded* CMA-ES "win" was found to be exploiting hard-mode discretization (near-zero-turnover, 1-7 trades total) rather than real skill. |
| 4 — temperature sweep | Does gradient SNR collapse as `tau -> 0`, as the literature's stochastic-relaxation tradeoff predicts? | **No**, in `[0.001, 1.0]`. SNR rises then plateaus. Furthermore, SNR decomposition reveals that both mean gradient norm and standard deviation *grow* as tau shrinks, avoiding collapse. |

## Current research question

> Does the temperature/gradient-quality tradeoff assumed throughout continuous-relaxation literature hold for *deterministic* smooth relaxations of trading-rule thresholds, when gradient noise comes from resampling real market data rather than injected stochastic noise?

Tracked as a living research question, hypothesis, and experiment plan in an Obsidian vault companion to this repo (`01-Research/Quant/Jaxbacktest/` — `Project Context.md` is the canonical entry point, `Research Questions.md` lists what's open vs. parked). This repository is the implementation; the vault is the research reasoning built on top of it.

## Prerequisites

- **Python 3.9+** is recommended.
- **JAX**: The `requirements.txt` installs the default CPU version of JAX. If you have an NVIDIA GPU or Apple Silicon and want hardware acceleration, follow the [official JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html) before installing the rest of the requirements.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pytest tests/ -q                # 188 tests
python -m experiments.phase4_tau_sweep   # reproduce the central finding
```

Price data (BTC/ETH/SOL daily candles) downloads automatically from Binance's free public API on first use — no API key required — and is cached to `data/`.

## Example: Building a Custom Strategy

`diffbt` is designed to be a flexible framework. Here is how you can use its primitives to construct and train your own strategy:

```python
import jax.numpy as jnp
from diffbt.backtest import BacktestConfig, simulate
from diffbt.relaxations import soft_sign
from diffbt.losses import negative_sharpe

def my_custom_signal(theta, returns):
    # e.g., theta[0] controls a threshold, theta[1] controls a moving average multiplier
    signal = returns * theta[1] - theta[0] 
    return signal

def objective(theta, returns, tau=0.1):
    signal = my_custom_signal(theta, returns)
    
    # Relax the hard sign() function to allow gradients to flow
    positions = soft_sign(signal, tau=tau) 
    
    config = BacktestConfig(tau=tau, cost_bps=10.0)
    result = simulate(positions, returns, config)
    
    return negative_sharpe(result.net_returns)

# You can now use optax / jax.grad to optimize `theta` directly against the objective!
```

## What's deliberately not done yet

Flagged explicitly rather than silently skipped:

- **Walk-forward validation** — every phase currently runs on one chronological 70/30 split, which is the root cause behind several results above. This is the single biggest open methodological gap.
- **Long-short portfolios** — the design calls for "a different projection" than sparsemax without specifying one. Not guessed at.
- **Bayesian optimization / PPO-RL baselines** — Phase 3's CMA-ES baseline is done; these two aren't started.
- **`tau` below 0.001** — the sweep's tested range; whether the predicted SNR collapse appears further out is unknown.
- **Why BTC generalizes worse than ETH/SOL at identical `tau`** — a real, observed asymmetry, not yet investigated at the position-sign level.

## The ultimate goal

A reusable JAX ecosystem for differentiable quantitative research — analogous to how PyTorch is a general framework for deep learning — rather than a single application or trading strategy.

## Status & Contributing

This project is open for research collaboration. Pull requests addressing known gaps (like Walk-forward validation or Long-short projections) are highly welcome. 

*Note: No license file is currently included in this repository — please add one (e.g., MIT or Apache 2.0) before treating any part of this as reusable by others.*


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
