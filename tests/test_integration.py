"""End-to-end pipeline test: data -> signal -> simulate -> loss -> grad.

Every other test file checks one module in isolation. This one exists
because that isn't enough: `backtest.py` and `losses.py` could each pass
their own unit tests while the composition between them silently breaks a
gradient path (a stray `jax.lax.stop_gradient`, an accidental cast through
a non-differentiable numpy call, a shape mismatch masked by broadcasting).
This test is deliberately the cheapest possible strategy that still has
trainable parameters, so a failure here points at the plumbing, not at
strategy logic.

The signal here (price vs. its own EMA) is intentionally simpler than the
real EMA-crossover strategy in `experiments/phase1_ema.py` — this test's
job is to prove the pipeline connects, not to be a strategy worth training.
"""

import jax
import jax.numpy as jnp

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe

jax.config.update("jax_enable_x64", True)


def _ema_signal(close, log_halflife, raw_scale):
    """price vs. its own EMA, scaled -- just enough of a "strategy" to have
    two trainable parameters and a real jax.lax.scan in front of the
    backtest's own scan."""
    halflife = jnp.exp(log_halflife)
    alpha = 1.0 - jnp.exp(-1.0 / halflife)

    def step(carry, x_t):
        new = alpha * x_t + (1.0 - alpha) * carry
        return new, new

    _, ema = jax.lax.scan(step, close[0], close)
    scale = jax.nn.softplus(raw_scale)
    return scale * (close - ema) / close


def test_full_pipeline_gradient_reaches_strategy_parameters():
    data = load_prices()

    def loss_fn(params):
        log_halflife, raw_scale = params
        signal = _ema_signal(data.close, log_halflife, raw_scale)
        result = simulate(signal, data.log_returns, BacktestConfig())
        return negative_sharpe(result.net_returns)

    params = (jnp.log(10.0), jnp.array(0.0))
    grads = jax.grad(loss_fn)(params)

    for g in grads:
        assert jnp.isfinite(g)
    assert any(abs(float(g)) > 0.0 for g in grads)
