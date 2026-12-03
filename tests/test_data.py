# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for diffbt.data.

These run fully offline using the synthetic generator, so they need no
network and are deterministic (fixed seed). The real Binance path is
exercised by running ``python -m diffbt.data`` on a networked machine.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from diffbt.data import (
    synthetic_prices,
    load_prices,
    load_prices_multi,
    PriceData,
    MultiPriceData,
)


def test_synthetic_shapes_and_finite():
    d = synthetic_prices(n=500, seed=0)
    assert len(d) == 500
    assert d.close.shape == (500,)
    assert d.log_returns.shape == (500,)
    assert jnp.all(jnp.isfinite(d.close))
    assert jnp.all(jnp.isfinite(d.log_returns))
    assert jnp.all(d.close > 0)                 # prices must be positive


def test_synthetic_is_deterministic():
    a = synthetic_prices(n=200, seed=42)
    b = synthetic_prices(n=200, seed=42)
    np.testing.assert_allclose(np.asarray(a.close), np.asarray(b.close))


def test_first_log_return_is_zero():
    d = synthetic_prices(n=100)
    assert abs(float(d.log_returns[0])) < 1e-12


def test_train_test_split_is_chronological_and_complete():
    d = synthetic_prices(n=1000, seed=1)
    tr, te = d.train_test_split(0.7)
    assert len(tr) == 700 and len(te) == 300
    # Concatenated closes must equal the original, in order (no shuffle).
    joined = jnp.concatenate([tr.close, te.close])
    np.testing.assert_allclose(np.asarray(joined), np.asarray(d.close))


def test_load_prices_fallback_returns_pricedata():
    # force_no_network -> use a bogus symbol so Binance 4xx's, fallback kicks in
    d = load_prices(symbol="___NOPE___", limit=120, use_cache=False,
                    fallback_synthetic=True)
    assert isinstance(d, PriceData)
    assert len(d) == 120


# --------------------------------------------------------------------------
# Binance pagination (mocked -- no real network call, matching the rest of
# this file's offline-testing convention)
# --------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _make_fake_klines(n, day_ms=86_400_000, base_open_time=1_600_000_000_000):
    """n synthetic daily bars, oldest first, in Binance's raw kline shape."""
    return [
        [base_open_time + i * day_ms, "1", "1", "1", "1", "1",
         base_open_time + (i + 1) * day_ms - 1, "1", 1, "1", "1", "0"]
        for i in range(n)
    ]


def _fake_get_factory(all_bars):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(dict(params))
        limit = params["limit"]
        end_time = params.get("endTime")
        if end_time is None:
            eligible = all_bars
        else:
            eligible = [b for b in all_bars if b[6] <= end_time]
        return _FakeResponse(eligible[-limit:])

    return fake_get, calls


def test_download_binance_paginates_beyond_single_request_cap(monkeypatch, tmp_path):
    import diffbt.data as data_module

    all_bars = _make_fake_klines(2500)
    fake_get, calls = _fake_get_factory(all_bars)
    monkeypatch.setattr(data_module.requests, "get", fake_get)
    monkeypatch.setattr(data_module, "DATA_DIR", str(tmp_path))

    df = data_module.download_binance(symbol="FAKE", interval="1d",
                                      limit=2500, use_cache=False)

    assert len(df) == 2500
    assert len(calls) == 3  # 1000 + 1000 + 500, not one request capped at 1000
    assert df.index.is_monotonic_increasing


def test_download_binance_stops_early_when_history_is_shorter_than_limit(monkeypatch, tmp_path):
    import diffbt.data as data_module

    all_bars = _make_fake_klines(800)  # less history than requested below
    fake_get, calls = _fake_get_factory(all_bars)
    monkeypatch.setattr(data_module.requests, "get", fake_get)
    monkeypatch.setattr(data_module, "DATA_DIR", str(tmp_path))

    df = data_module.download_binance(symbol="FAKE", interval="1d",
                                      limit=1500, use_cache=False)

    assert len(df) == 800    # not 1500 -- stops once the API returns a short batch
    assert len(calls) == 1   # doesn't keep re-requesting empty/short history


def test_download_binance_single_request_when_limit_fits_in_one_batch(monkeypatch, tmp_path):
    import diffbt.data as data_module

    all_bars = _make_fake_klines(2500)
    fake_get, calls = _fake_get_factory(all_bars)
    monkeypatch.setattr(data_module.requests, "get", fake_get)
    monkeypatch.setattr(data_module, "DATA_DIR", str(tmp_path))

    df = data_module.download_binance(symbol="FAKE", interval="1d",
                                      limit=1000, use_cache=False)

    assert len(df) == 1000
    assert len(calls) == 1
    assert "endTime" not in calls[0]  # unchanged single-request shape


# --------------------------------------------------------------------------
# load_prices_multi (mocked load_prices per symbol -- no real network,
# same convention as the pagination tests above)
# --------------------------------------------------------------------------
def _fake_price_data(symbol, dates, closes):
    dates = np.array(dates, dtype="datetime64[D]")
    close = jnp.asarray(closes)
    logret = jnp.concatenate([jnp.zeros(1), jnp.diff(jnp.log(close))])
    return PriceData(close, logret, dates, symbol)


def _fake_load_prices_factory(per_symbol):
    """per_symbol: {symbol: (dates, closes)} -> a fake load_prices(...)."""
    def fake_load_prices(symbol, interval="1d", limit=1000, use_cache=True,
                         fallback_synthetic=True):
        dates, closes = per_symbol[symbol]
        return _fake_price_data(symbol, dates, closes)
    return fake_load_prices


def test_load_prices_multi_aligns_overlapping_dates(monkeypatch):
    import diffbt.data as data_module

    # BTC has 6 days (01-06); ETH is missing day 03 and has an extra day 07.
    # Only 01,02,04,05,06 are common to both -- 5 aligned bars.
    per_symbol = {
        "BTC": (["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
                 "2024-01-05", "2024-01-06"],
                [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]),
        "ETH": (["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05",
                 "2024-01-06", "2024-01-07"],
                [10.0, 10.5, 10.7, 10.6, 10.9, 11.0]),
    }
    monkeypatch.setattr(data_module, "load_prices",
                        _fake_load_prices_factory(per_symbol))

    md = load_prices_multi(["BTC", "ETH"])

    assert isinstance(md, MultiPriceData)
    assert md.symbols == ["BTC", "ETH"]
    assert md.n_assets == 2
    assert len(md) == 5
    expected_dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05", "2024-01-06"],
        dtype="datetime64[D]",
    )
    np.testing.assert_array_equal(np.asarray(md.dates), expected_dates)
    # BTC column keeps its values on exactly the surviving dates (03 dropped).
    np.testing.assert_allclose(
        np.asarray(md.close[:, 0]), [100.0, 101.0, 103.0, 104.0, 105.0]
    )
    np.testing.assert_allclose(
        np.asarray(md.close[:, 1]), [10.0, 10.5, 10.7, 10.6, 10.9]
    )


def test_load_prices_multi_shape_and_first_return_row_zero(monkeypatch):
    import diffbt.data as data_module

    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    per_symbol = {
        "A": (dates, [10.0, 11.0, 12.0]),
        "B": (dates, [20.0, 19.0, 21.0]),
        "C": (dates, [5.0, 5.5, 5.4]),
    }
    monkeypatch.setattr(data_module, "load_prices",
                        _fake_load_prices_factory(per_symbol))

    md = load_prices_multi(["A", "B", "C"])

    assert md.close.shape == (3, 3)
    assert md.log_returns.shape == (3, 3)
    np.testing.assert_allclose(np.asarray(md.log_returns[0]), [0.0, 0.0, 0.0])
    assert jnp.all(jnp.isfinite(md.log_returns))


def test_load_prices_multi_raises_on_no_overlap(monkeypatch):
    import diffbt.data as data_module

    per_symbol = {
        "A": (["2024-01-01", "2024-01-02"], [1.0, 2.0]),
        "B": (["2024-02-01", "2024-02-02"], [1.0, 2.0]),
    }
    monkeypatch.setattr(data_module, "load_prices",
                        _fake_load_prices_factory(per_symbol))

    with pytest.raises(ValueError):
        load_prices_multi(["A", "B"])


def test_load_prices_multi_reuses_load_prices_per_symbol(monkeypatch):
    import diffbt.data as data_module

    dates = ["2024-01-01", "2024-01-02"]
    per_symbol = {"A": (dates, [1.0, 2.0]), "B": (dates, [3.0, 4.0])}
    calls = []

    def counting_fake(symbol, interval="1d", limit=1000, use_cache=True,
                      fallback_synthetic=True):
        calls.append(symbol)
        d, c = per_symbol[symbol]
        return _fake_price_data(symbol, d, c)

    monkeypatch.setattr(data_module, "load_prices", counting_fake)
    load_prices_multi(["A", "B"])

    assert calls == ["A", "B"]  # one call per symbol, in order, no duplicates


def test_multi_price_data_train_test_split_is_chronological():
    close = jnp.arange(1.0, 11.0).reshape(10, 1) * jnp.ones((1, 2))
    dates = np.arange("2024-01-01", np.datetime64("2024-01-01") + 10,
                      dtype="datetime64[D]")
    logret = jnp.concatenate(
        [jnp.zeros((1, 2)), jnp.diff(jnp.log(close), axis=0)]
    )
    md = MultiPriceData(close, logret, dates, ["X", "Y"])

    train, test = md.train_test_split(0.7)
    assert len(train) == 7 and len(test) == 3
    joined = jnp.concatenate([train.close, test.close], axis=0)
    np.testing.assert_allclose(np.asarray(joined), np.asarray(md.close))
    # Each slice is self-contained: its own first log-return row is zero.
    np.testing.assert_allclose(np.asarray(test.log_returns[0]), [0.0, 0.0])
