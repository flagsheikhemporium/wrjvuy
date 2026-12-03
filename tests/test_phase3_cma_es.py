# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for experiments.phase3_cma_es.

Same spirit as test_phase1_ema.py / test_phase2_portfolio.py: mechanical
properties checked fast against synthetic data, not a re-run of the real
5-seed comparison. See docs/ROADMAP.md section 5 for that honest result:
unbounded CMA-ES's apparent win over gradient descent turned out to be an
exploit of the hard-mode discretization (astronomical half-lives freeze the
signal near zero, producing a near-static, near-zero-turnover position that
still gets scored as a real directional bet), not evidence of a better
trading strategy -- confirmed with a bounded variant using the same search
box compare_optimizers.py's random search and grid already use.

Run from the project root:  pytest tests/ -q
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.phase3_cma_es import (
    BOUNDS_LO,
    BOUNDS_HI,
    _array_to_params,
    _hard_negative_sharpe,
    _params_to_array,
    run_cma_es,
)
from diffbt.data import synthetic_prices

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def train():
    return synthetic_prices(n=150, seed=0)


# --------------------------------------------------------------------------
# Array <-> dict round-trip (CMA-ES needs a flat vector; the rest of the
# project's strategy code needs the dict)
# --------------------------------------------------------------------------
def test_params_array_roundtrip():
    params = {
        "log_hl_fast": jnp.array(1.5),
        "raw_gap": jnp.array(-0.3),
        "raw_scale": jnp.array(0.7),
    }
    arr = _params_to_array(params)
    assert arr.shape == (3,)
    back = _array_to_params(arr)
    for k in params:
        np.testing.assert_allclose(float(back[k]), float(params[k]))


def test_hard_negative_sharpe_is_finite():
    params = {
        "log_hl_fast": jnp.array(2.0),
        "raw_gap": jnp.array(0.1),
        "raw_scale": jnp.array(0.2),
    }
    data = synthetic_prices(n=150, seed=1)
    loss = _hard_negative_sharpe(params, data.close, data.log_returns)
    assert jnp.isfinite(loss)


# --------------------------------------------------------------------------
# CMA-ES runs, is reproducible from a seed, and honors its stated budget
# --------------------------------------------------------------------------
def test_run_cma_es_reproducible_from_seed(train):
    params_a, _, _ = run_cma_es(seed=3, train=train, population_size=4, eval_budget=20)
    params_b, _, _ = run_cma_es(seed=3, train=train, population_size=4, eval_budget=20)
    for k in params_a:
        np.testing.assert_allclose(float(params_a[k]), float(params_b[k]))


def test_run_cma_es_evals_used_matches_generations_times_population():
    train_data = synthetic_prices(n=150, seed=0)
    population_size, eval_budget = 4, 21  # 21 // 4 = 5 generations, 20 used
    _, _, evals = run_cma_es(seed=0, train=train_data, population_size=population_size,
                             eval_budget=eval_budget)
    assert evals == (eval_budget // population_size) * population_size
    assert evals == 20


def test_run_cma_es_returns_finite_params(train):
    params, _, _ = run_cma_es(seed=0, train=train, population_size=4, eval_budget=20)
    for v in params.values():
        assert jnp.isfinite(v)


# --------------------------------------------------------------------------
# bounded=True actually confines every candidate to the stated box -- the
# property the whole bounded-vs-unbounded comparison depends on being true
# --------------------------------------------------------------------------
def test_bounded_cma_es_stays_within_box(train):
    params, _, _ = run_cma_es(seed=0, train=train, population_size=4,
                              eval_budget=20, bounded=True)
    arr = _params_to_array(params)
    assert jnp.all(arr >= BOUNDS_LO - 1e-6)
    assert jnp.all(arr <= BOUNDS_HI + 1e-6)


def test_unbounded_cma_es_can_exceed_the_box():
    # Not a claim that it always will with a tiny budget -- just confirms
    # bounded=False genuinely applies no clipping, unlike bounded=True.
    # Use a wide-open synthetic series and a generous budget to give it
    # room to wander past the box at least once across a few seeds.
    train_data = synthetic_prices(n=150, seed=0)
    escaped = False
    for seed in range(8):
        params, _, _ = run_cma_es(seed=seed, train=train_data, population_size=6,
                                  eval_budget=120, bounded=False)
        arr = _params_to_array(params)
        if bool(jnp.any(arr < BOUNDS_LO)) or bool(jnp.any(arr > BOUNDS_HI)):
            escaped = True
            break
    assert escaped, "unbounded CMA-ES never left the box across 8 seeds -- suspicious"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
