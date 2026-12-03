# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Data loading — File 2 of 5.

Gets a clean price series for the backtester to run on. For Phase 1 we use
BTC/USDT daily candles from Binance's public REST API:

  * free, no API key, no signup — just an HTTPS GET;
  * crypto trades 24/7, so there are no market-hours gaps to patch;
  * daily bars over ~2-3 years give ~750-1000 timesteps, plenty for
    jax.lax.scan to show gradients working without being slow.

The download is cached to ``data/`` as CSV, so you hit the network once.
A synthetic generator is included as an offline fallback so the rest of the
project (and the tests) can run with no network at all.

Public API:
    load_prices(...)      -> PriceData          (the one you'll usually call)
    download_binance(...) -> pandas.DataFrame    (raw OHLCV, also cached)
    synthetic_prices(...) -> PriceData           (offline fallback)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pandas as pd
import requests

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
BINANCE_URL = "https://api.binance.com/api/v3/klines"


# --------------------------------------------------------------------------
# Container passed around the rest of the project
# --------------------------------------------------------------------------
@dataclass
class PriceData:
    """Everything the backtester needs, as JAX arrays.

    close        : (T,)   closing prices
    log_returns  : (T,)   log(close_t / close_{t-1}); log_returns[0] = 0
    dates        : (T,)   numpy datetime64, for plotting/labels only
    symbol       : str
    """
    close: jnp.ndarray
    log_returns: jnp.ndarray
    dates: np.ndarray
    symbol: str

    def __len__(self) -> int:
        return int(self.close.shape[0])

    def train_test_split(self, train_frac: float = 0.7):
        """Split chronologically into (train, test). No shuffling — this is a
        time series, so the test set must come strictly after the train set.
        This split is what the Phase 4 overfitting study relies on."""
        n = len(self)
        k = int(n * train_frac)
        return self._slice(0, k), self._slice(k, n)

    def _slice(self, i: int, j: int) -> "PriceData":
        close = self.close[i:j]
        # Recompute returns within the slice so the first entry is 0.
        logret = jnp.concatenate([jnp.zeros(1), jnp.diff(jnp.log(close))])
        return PriceData(close, logret, self.dates[i:j], self.symbol)


# --------------------------------------------------------------------------
# Phase 2: the multi-asset container. A separate type from PriceData rather
# than an (N,)-generalized PriceData, so every Phase 1 caller that assumes
# 1-D close/log_returns keeps working untouched -- this is additive, not a
# breaking change to the single-asset path.
# --------------------------------------------------------------------------
@dataclass
class MultiPriceData:
    """Like PriceData, but for N assets aligned on a shared date index.

    close        : (T, N)   closing prices, column order matches symbols
    log_returns  : (T, N)   log(close_t / close_{t-1}) per column; row 0 = 0
    dates        : (T,)     numpy datetime64, common to every asset
    symbols      : list[str]
    """
    close: jnp.ndarray
    log_returns: jnp.ndarray
    dates: np.ndarray
    symbols: list

    def __len__(self) -> int:
        return int(self.close.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.close.shape[1])

    def train_test_split(self, train_frac: float = 0.7):
        n = len(self)
        k = int(n * train_frac)
        return self._slice(0, k), self._slice(k, n)

    def _slice(self, i: int, j: int) -> "MultiPriceData":
        close = self.close[i:j]
        zero_row = jnp.zeros((1, close.shape[1]))
        logret = jnp.concatenate([zero_row, jnp.diff(jnp.log(close), axis=0)])
        return MultiPriceData(close, logret, self.dates[i:j], self.symbols)


# --------------------------------------------------------------------------
# Binance download (cached)
# --------------------------------------------------------------------------
def download_binance(symbol: str = "BTCUSDT", interval: str = "1d",
                     limit: int = 1000, use_cache: bool = True) -> pd.DataFrame:
    """Download OHLCV klines from Binance's public endpoint.

    A single request is capped at 1000 bars by the API. ``limit`` beyond that
    loops backward in time via ``endTime``, in 1000-bar batches, until
    ``limit`` bars are collected or a batch comes back short (the start of
    available history).
    Returns a DataFrame with a datetime index and float OHLCV columns.
    Cached to data/<symbol>_<interval>.csv.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache = os.path.join(DATA_DIR, f"{symbol}_{interval}.csv")

    if use_cache and os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    raw = []
    end_time = None
    remaining = limit
    while remaining > 0:
        batch_limit = min(remaining, 1000)
        params = {"symbol": symbol, "interval": interval, "limit": batch_limit}
        if end_time is not None:
            params["endTime"] = end_time

        resp = requests.get(BINANCE_URL, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        raw = batch + raw
        remaining -= len(batch)
        end_time = batch[0][0] - 1  # 1ms before the earliest bar just fetched
        if len(batch) < batch_limit:
            break  # hit the start of available history

    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore"]
    df = pd.DataFrame(raw, columns=cols)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("date")[["open", "high", "low", "close", "volume"]]
    df = df.astype(float)

    df.to_csv(cache)
    return df


# --------------------------------------------------------------------------
# Synthetic fallback (offline, deterministic)
# --------------------------------------------------------------------------
def synthetic_prices(n: int = 800, seed: int = 0,
                     symbol: str = "SYNTH") -> PriceData:
    """A deterministic trending-plus-noise price series for offline use.

    Geometric random walk with a mild upward drift and a couple of regime
    shifts, so an EMA-crossover strategy has real trends to catch. Same
    ``seed`` always gives the same series — reproducible for tests/CI.
    """
    rng = np.random.default_rng(seed)
    drift = 0.0004 + 0.0008 * np.sin(np.linspace(0, 6 * np.pi, n))  # regimes
    shocks = rng.normal(0, 0.02, size=n)
    log_price = np.cumsum(drift + shocks)
    close = 100.0 * np.exp(log_price)

    close_j = jnp.asarray(close)
    logret = jnp.concatenate([jnp.zeros(1), jnp.diff(jnp.log(close_j))])
    dates = np.arange("2020-01-01", np.datetime64("2020-01-01") + n,
                      dtype="datetime64[D]")
    return PriceData(close_j, logret, dates, symbol)


# --------------------------------------------------------------------------
# The main entry point
# --------------------------------------------------------------------------
def load_prices(symbol: str = "BTCUSDT", interval: str = "1d",
                limit: int = 1000, use_cache: bool = True,
                fallback_synthetic: bool = True) -> PriceData:
    """Load prices as a PriceData object (JAX arrays, ready to backtest).

    Tries Binance first (cached). If the network fails and
    ``fallback_synthetic`` is True, returns a synthetic series instead so
    nothing downstream breaks. Set it False to force a hard error.
    """
    try:
        df = download_binance(symbol, interval, limit, use_cache)
    except Exception as e:  # network down, rate-limited, etc.
        if not fallback_synthetic:
            raise
        print(f"[data] Binance fetch failed ({e}); using synthetic series.")
        return synthetic_prices(n=limit, symbol=f"{symbol}-SYNTH")

    close = jnp.asarray(df["close"].to_numpy())
    logret = jnp.concatenate([jnp.zeros(1), jnp.diff(jnp.log(close))])
    dates = df.index.to_numpy()
    return PriceData(close, logret, dates, symbol)


# --------------------------------------------------------------------------
# Phase 2: multi-asset entry point. Reuses load_prices per symbol rather
# than duplicating the download/cache/fallback logic.
# --------------------------------------------------------------------------
def load_prices_multi(symbols: list, interval: str = "1d", limit: int = 1000,
                      use_cache: bool = True,
                      fallback_synthetic: bool = True) -> MultiPriceData:
    """Load N assets and align them onto a shared date index.

    Crypto pairs list at different dates, so a straight column-stack would
    either misalign bars or crash on a shape mismatch. This inner-joins on
    the dates common to every symbol, then recomputes returns on the
    aligned series -- the same "each slice is self-contained" convention
    PriceData.train_test_split already uses, applied here to the join
    instead of a chronological cut.
    """
    per_symbol = [
        load_prices(s, interval, limit, use_cache, fallback_synthetic)
        for s in symbols
    ]

    common_dates = per_symbol[0].dates
    for d in per_symbol[1:]:
        common_dates = np.intersect1d(common_dates, d.dates)
    common_dates = np.sort(common_dates)

    if len(common_dates) == 0:
        raise ValueError(f"no overlapping dates across symbols: {symbols}")

    columns = []
    for d, s in zip(per_symbol, symbols):
        mask = np.isin(d.dates, common_dates)
        aligned = np.asarray(d.close)[mask]
        if aligned.shape[0] != len(common_dates):
            raise ValueError(f"{s}: duplicate dates prevented a clean alignment")
        columns.append(aligned)

    close = jnp.asarray(np.stack(columns, axis=1))  # (T, N)
    zero_row = jnp.zeros((1, close.shape[1]))
    log_returns = jnp.concatenate([zero_row, jnp.diff(jnp.log(close), axis=0)])
    return MultiPriceData(close, log_returns, common_dates, list(symbols))


if __name__ == "__main__":
    data = load_prices()
    print(f"symbol={data.symbol}  T={len(data)}")
    print(f"first date={data.dates[0]}  last date={data.dates[-1]}")
    print(f"close range: {float(data.close.min()):.1f} "
          f"-> {float(data.close.max()):.1f}")
    print(f"log-returns finite: {bool(jnp.all(jnp.isfinite(data.log_returns)))}")
    tr, te = data.train_test_split(0.7)
    print(f"train T={len(tr)}  test T={len(te)}")
