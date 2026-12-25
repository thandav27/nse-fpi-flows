from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nse_fpi import align

DATA = Path(__file__).parent.parent / "data"
D = pd.Timestamp


def test_reporting_date_maps_to_previous_trading_day():
    cal = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08"])
    got = align.reporting_to_trade_date(pd.DatetimeIndex(["2024-01-08", "2024-01-05"]), cal)
    assert list(got) == [D("2024-01-05"), D("2024-01-04")]        # Monday's report = Friday


def test_same_day_us_close_is_never_visible():
    us = pd.Series([100.0, 200.0], index=pd.DatetimeIndex(["2024-01-04", "2024-01-05"]))
    got = align.last_value_before(us, pd.DatetimeIndex(["2024-01-05"]))
    assert got.iloc[0] == 100.0                                   # the 5 Jan close is later


def test_us_returns_accumulate_over_indian_holidays():
    days = pd.bdate_range("2024-01-01", periods=8)
    us = pd.Series(np.exp(np.arange(8) * 0.01), index=days)
    india = days.delete([3, 4])
    r = align.us_change(us, india).dropna()
    total = np.log(us[us.index < india[-1]].iloc[-1] / us[us.index < india[1]].iloc[-1])
    assert r.sum() == pytest.approx(total)                        # nothing lost or doubled
    assert r.loc[days[5]] == pytest.approx(0.03)


def test_no_stale_zero_after_series_ends():
    us = pd.Series([1.0, 1.1, 1.2], index=pd.bdate_range("2024-01-01", periods=3))
    r = align.us_change(us, pd.bdate_range("2024-01-01", periods=8))
    assert r.iloc[4:].isna().all() and np.isfinite(r.iloc[3])


def test_normalisation_uses_only_the_past():
    gross = pd.Series(100.0, index=range(80))
    net = pd.Series(10.0, index=range(80))
    a = align.normalise_flow(net, gross)
    gross2 = gross.copy()
    gross2.iloc[70:] = 1e6
    assert align.normalise_flow(net, gross2).iloc[70] == a.iloc[70] == 10.0


def test_reporting_lag_is_visible_in_real_data():
    """FPI flows move with the market. The link must peak at the trading day before the
    printed date, which is what NSDL's footnote says and what the package assumes."""
    f = pd.read_csv(DATA / "fpi_equity_daily.csv", index_col=0, parse_dates=True)
    n = pd.read_csv(DATA / "nse_closes.csv", index_col=0, parse_dates=True)
    r = np.log(n.nifty50).diff().combine_first(np.log(n.niftybees).diff())
    flow = f.net_exchange_cr.reindex(n.index)
    c = {k: flow.corr(r.shift(k)) for k in range(0, 4)}
    assert max(c, key=c.get) == 1
    assert c[1] > 0.3 > 0.15 > c[0]


def test_etf_tracks_index_where_they_overlap():
    n = pd.read_csv(DATA / "nse_closes.csv", index_col=0, parse_dates=True)
    r = np.log(n[["nifty50", "niftybees"]].dropna()).diff().dropna()
    assert len(r) > 50 and r.corr().iloc[0, 1] > 0.98
