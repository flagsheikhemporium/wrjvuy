# free signals: https://194-242-56-10.sslip.io/m/gh
"""Milestone 1.3: the first end-to-end result — a trainable EMA crossover.

A classical EMA crossover has integer window lengths, which means zero
gradient with respect to its most important hyperparameter: you can only
grid-search over windows, never descend on them. This strategy expresses
each half-life as a continuous decay coefficient instead, via
``alpha = 1 - exp(-1 / halflife)``, so ``jax.grad`` can push the half-lives
themselves, not just a fixed-window position size.

Parameters are unconstrained reals mapped through transforms so the
optimizer never has to respect a boundary:

    log_hl_fast          halflife_fast = exp(log_hl_fast)          > 0
    raw_gap              halflife_slow = halflife_fast + softplus(raw_gap)
    raw_scale            scale = softplus(raw_scale)                > 0

The slow half-life is parameterized as the fast one plus a strictly
positive offset, not as an independent value. This exists specifically to
close off the degenerate optimum where fast and slow half-lives collapse
onto each other and the signal dies — that optimum is not just discouraged
here, it is unreachable by construction, since softplus(raw_gap) can shrink
toward 0 but never reach or cross it in exact arithmetic. In float64 this
guarantee has a real, comparatively nearby floor: halflife_fast +
softplus(raw_gap) silently rounds back down to exactly halflife_fast once
softplus(raw_gap) drops beneath its ULP, around raw_gap ~= -36 for the
half-life scales here (see tests/test_phase1_ema.py). Training in this file
never approaches that — the observed |raw_gap| stayed under 5 across every
seed — but the guard is a statement about real-number arithmetic, not an
unconditional one about float64.

The signal is ``scale * (ema_fast - ema_slow) / close``, normalized by
price so the gain is scale-free across the sample.

Run directly to reproduce the Milestone 1.3 table:  python -m experiments.phase1_ema
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import optax

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe, sharpe

TRAIN_FRAC = 0.7
N_STEPS = 500
LEARNING_RATE = 0.05
SEEDS = (0, 1, 2, 3, 4)


def init_params(key: jax.Array) -> dict:
    """Random initial parameters. Half-life ranges are chosen to bracket a
    few days to a few weeks of daily bars — wide enough that training has to
    do real work, narrow enough that the initial signal isn't pure noise."""
    k_fast, k_gap, k_scale = jax.random.split(key, 3)
    return {
        "log_hl_fast": jax.random.uniform(
            k_fast, (), minval=jnp.log(3.0), maxval=jnp.log(15.0)
        ),
        "raw_gap": jax.random.uniform(k_gap, (), minval=-1.0, maxval=1.0),
        "raw_scale": jax.random.uniform(k_scale, (), minval=-1.0, maxval=1.0),
    }


def _ema(x: jax.Array, alpha: jax.Array) -> jax.Array:
    def step(carry, x_t):
        new = alpha * x_t + (1.0 - alpha) * carry
        return new, new

    _, out = jax.lax.scan(step, x[0], x)
    return out


def ema_crossover_signal(close: jax.Array, params: dict) -> jax.Array:
    halflife_fast = jnp.exp(params["log_hl_fast"])
    halflife_slow = halflife_fast + jax.nn.softplus(params["raw_gap"])
    alpha_fast = 1.0 - jnp.exp(-1.0 / halflife_fast)
    alpha_slow = 1.0 - jnp.exp(-1.0 / halflife_slow)

    ema_fast = _ema(close, alpha_fast)
    ema_slow = _ema(close, alpha_slow)
    scale = jax.nn.softplus(params["raw_scale"])
    return scale * (ema_fast - ema_slow) / close


def evaluate(params: dict, close: jax.Array, log_returns: jax.Array,
            hard: bool = False) -> float:
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig(hard=hard))
    return float(sharpe(result.net_returns))


def loss_fn(params: dict, close: jax.Array, log_returns: jax.Array) -> jax.Array:
    signal = ema_crossover_signal(close, params)
    result = simulate(signal, log_returns, BacktestConfig())
    return negative_sharpe(result.net_returns)


def train_one_seed(seed: int, n_steps: int = N_STEPS,
                   lr: float = LEARNING_RATE) -> dict:
    key = jax.random.PRNGKey(seed)
    data = load_prices()
    train, test = data.train_test_split(TRAIN_FRAC)

    params = init_params(key)
    init_test_hard_sharpe = evaluate(params, test.close, test.log_returns, hard=True)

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

    train_sharpe = evaluate(params, train.close, train.log_returns, hard=False)
    test_sharpe = evaluate(params, test.close, test.log_returns, hard=False)
    test_hard_sharpe = evaluate(params, test.close, test.log_returns, hard=True)

    return {
        "seed": seed,
        "init_test_hard_sharpe": init_test_hard_sharpe,
        "train_sharpe": train_sharpe,
        "test_sharpe": test_sharpe,
        "test_hard_sharpe": test_hard_sharpe,
        "beats_own_random_init": test_hard_sharpe > init_test_hard_sharpe,
        "final_train_loss": float(loss),
        "params": params,
    }


def main(seeds=SEEDS, n_steps=N_STEPS) -> list[dict]:
    rows = []
    for seed in seeds:
        t0 = time.time()
        row = train_one_seed(seed, n_steps=n_steps)
        row["seconds"] = time.time() - t0
        rows.append(row)
        print(
            f"seed={row['seed']}  "
            f"init_test_hard={row['init_test_hard_sharpe']:+.3f}  "
            f"train={row['train_sharpe']:+.3f}  "
            f"test={row['test_sharpe']:+.3f}  "
            f"test_hard={row['test_hard_sharpe']:+.3f}  "
            f"beats_init={row['beats_own_random_init']}  "
            f"({row['seconds']:.1f}s)"
        )

    n_pass = sum(r["beats_own_random_init"] for r in rows)
    print(
        f"\n{n_pass}/{len(rows)} seeds beat their own random initialization "
        f"on the held-out split under hard-mode scoring."
    )
    print(
        "Beating buy-and-hold is not a claim of this milestone and is not "
        "checked here."
    )
    return rows


if __name__ == "__main__":
    main()
