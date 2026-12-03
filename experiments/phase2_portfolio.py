"""Phase 2 experiment: a trainable multi-asset EMA-crossover portfolio.

Generalizes Milestone 1.3's single-asset trainable EMA crossover
(experiments/phase1_ema.py) to N assets, feeding per-asset scores into
simulate_portfolio's sparsemax allocator. Built specifically to answer the
question tests/test_gradients.py's sparsemax dead-zone finding left open:
does a real training run actually drive the allocation into the |S|=1
zero-gradient region, or is that a corner case that doesn't matter at
realistic score scales?

Each asset gets its own trainable half-life pair and scale, same transforms
and anti-collapse reparameterization as phase1_ema.py, just vmapped across
the asset axis:

    log_hl_fast[i]   halflife_fast[i] = exp(log_hl_fast[i])
    raw_gap[i]       halflife_slow[i] = halflife_fast[i] + softplus(raw_gap[i])
    raw_scale[i]     scale[i] = softplus(raw_scale[i])

There is no hard/soft comparison here the way Phase 1 has one -- see
diffbt/backtest.py's PortfolioBacktestConfig docstring for why. Instead this
reports the same trained scores under both allocators (sparsemax vs.
softmax), which is the actual comparison the roadmap's Phase 2 section
flags as economically meaningful.

Run directly:  python -m experiments.phase2_portfolio
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import optax

from diffbt.backtest import PortfolioBacktestConfig, simulate_portfolio
from diffbt.data import load_prices_multi
from diffbt.losses import negative_sharpe, sharpe

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
TRAIN_FRAC = 0.7
N_STEPS = 500
LEARNING_RATE = 0.05
SEEDS = (0, 1, 2, 3, 4)


def init_params(key: jax.Array, n_assets: int) -> dict:
    """Random initial parameters, one triple per asset. Same half-life
    range as phase1_ema.py for the same reason: wide enough that training
    has to do real work, narrow enough that the initial signal isn't noise.
    """
    k_fast, k_gap, k_scale = jax.random.split(key, 3)
    return {
        "log_hl_fast": jax.random.uniform(
            k_fast, (n_assets,), minval=jnp.log(3.0), maxval=jnp.log(15.0)
        ),
        "raw_gap": jax.random.uniform(k_gap, (n_assets,), minval=-1.0, maxval=1.0),
        "raw_scale": jax.random.uniform(k_scale, (n_assets,), minval=-1.0, maxval=1.0),
    }


def _ema(x: jax.Array, alpha: jax.Array) -> jax.Array:
    def step(carry, x_t):
        new = alpha * x_t + (1.0 - alpha) * carry
        return new, new

    _, out = jax.lax.scan(step, x[0], x)
    return out


def _ema_per_asset(close: jax.Array, alpha: jax.Array) -> jax.Array:
    """close: (T, N), alpha: (N,) -> (T, N), one independent EMA per column."""
    return jax.vmap(_ema, in_axes=(1, 0), out_axes=1)(close, alpha)


def portfolio_signal(close: jax.Array, params: dict) -> jax.Array:
    halflife_fast = jnp.exp(params["log_hl_fast"])
    halflife_slow = halflife_fast + jax.nn.softplus(params["raw_gap"])
    alpha_fast = 1.0 - jnp.exp(-1.0 / halflife_fast)
    alpha_slow = 1.0 - jnp.exp(-1.0 / halflife_slow)

    ema_fast = _ema_per_asset(close, alpha_fast)
    ema_slow = _ema_per_asset(close, alpha_slow)
    scale = jax.nn.softplus(params["raw_scale"])
    return scale * (ema_fast - ema_slow) / close


def evaluate(params: dict, close: jax.Array, log_returns: jax.Array,
            allocator: str = "sparsemax") -> dict:
    """Sharpe plus the fraction of bars where the allocation fully
    concentrated onto one asset -- exactly the condition under which
    sparsemax's gradient is exactly zero (tests/test_gradients.py)."""
    signal = portfolio_signal(close, params)
    result = simulate_portfolio(signal, log_returns, PortfolioBacktestConfig(allocator=allocator))
    max_weight = jnp.max(result.weights, axis=-1)
    dead_zone_frac = float(jnp.mean(max_weight >= 1.0 - 1e-9))
    return {"sharpe": float(sharpe(result.net_returns)), "dead_zone_frac": dead_zone_frac}


def loss_fn(params: dict, close: jax.Array, log_returns: jax.Array) -> jax.Array:
    signal = portfolio_signal(close, params)
    result = simulate_portfolio(signal, log_returns, PortfolioBacktestConfig(allocator="sparsemax"))
    return negative_sharpe(result.net_returns)


def train_one_seed(seed: int, data, n_steps: int = N_STEPS,
                   lr: float = LEARNING_RATE) -> dict:
    train, test = data.train_test_split(TRAIN_FRAC)
    key = jax.random.PRNGKey(seed)
    params = init_params(key, data.n_assets)

    init_test = evaluate(params, test.close, test.log_returns, allocator="sparsemax")

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)
    value_and_grad_fn = jax.value_and_grad(loss_fn)

    @jax.jit
    def step(params, opt_state):
        loss, grads = value_and_grad_fn(params, train.close, train.log_returns)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    for _ in range(n_steps):
        params, opt_state, loss = step(params, opt_state)

    train_sparse = evaluate(params, train.close, train.log_returns, allocator="sparsemax")
    test_sparse = evaluate(params, test.close, test.log_returns, allocator="sparsemax")
    test_softmax = evaluate(params, test.close, test.log_returns, allocator="softmax")

    return {
        "seed": seed,
        "init_test_sharpe": init_test["sharpe"],
        "train_sharpe": train_sparse["sharpe"],
        "train_dead_zone_frac": train_sparse["dead_zone_frac"],
        "test_sharpe": test_sparse["sharpe"],
        "test_dead_zone_frac": test_sparse["dead_zone_frac"],
        "test_softmax_sharpe": test_softmax["sharpe"],
        "beats_own_random_init": test_sparse["sharpe"] > init_test["sharpe"],
        "final_train_loss": float(loss),
        "params": params,
    }


def main(symbols=SYMBOLS, seeds=SEEDS, n_steps=N_STEPS) -> list[dict]:
    data = load_prices_multi(list(symbols))
    print(f"symbols={list(symbols)}  T={len(data)}  N={data.n_assets}\n")

    rows = []
    for seed in seeds:
        t0 = time.time()
        row = train_one_seed(seed, data, n_steps=n_steps)
        row["seconds"] = time.time() - t0
        rows.append(row)
        print(
            f"seed={row['seed']}  "
            f"init_test={row['init_test_sharpe']:+.3f}  "
            f"train={row['train_sharpe']:+.3f} (dead_zone={row['train_dead_zone_frac']:.0%})  "
            f"test_sparsemax={row['test_sharpe']:+.3f} (dead_zone={row['test_dead_zone_frac']:.0%})  "
            f"test_softmax={row['test_softmax_sharpe']:+.3f}  "
            f"beats_init={row['beats_own_random_init']}  "
            f"({row['seconds']:.1f}s)"
        )

    n_pass = sum(r["beats_own_random_init"] for r in rows)
    any_dead_zone = any(
        r["train_dead_zone_frac"] > 0 or r["test_dead_zone_frac"] > 0 for r in rows
    )
    print(
        f"\n{n_pass}/{len(rows)} seeds beat their own random initialization "
        f"on the held-out split (sparsemax allocator)."
    )
    print(
        f"Sparsemax dead zone (|S|=1, exactly zero gradient) "
        f"{'WAS' if any_dead_zone else 'was NOT'} reached during training or "
        f"evaluation across these seeds."
    )
    return rows


if __name__ == "__main__":
    main()
