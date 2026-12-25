"""Put Indian flows and US markets on one clock.

Two traps this module exists for:

1. NSDL files each day under a *reporting date* that covers the previous trading day, so
   the flow reported on Tuesday was traded on Monday.
2. India closes at 15:30 IST (10:00 UTC), before New York opens. An investor trading in
   Mumbai on day T has seen the US close of T-1, not of T.

Convention used everywhere: for an Indian trading day T, `us_ret[T]` is the US return that
arrived between the previous Indian session and this one, i.e. from the last US close before
T-1 to the last US close before T. So
    corr(flow[T], us_ret[T])    = flows react to US news already known
    corr(flow[T], us_ret[T+1])  = the US session that opens after India closes
US returns over Indian holidays are accumulated, so no US day is dropped or used twice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def reporting_to_trade_date(report_dates: pd.DatetimeIndex,
                            calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map each reporting date to the last trading day strictly before it (NaT if none)."""
    cal = pd.DatetimeIndex(calendar).sort_values().unique()
    pos = cal.searchsorted(report_dates, side="left") - 1
    return pd.DatetimeIndex([cal[p] if p >= 0 else pd.NaT for p in pos])


def last_value_before(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Latest observation dated strictly before each date."""
    s = series.dropna().sort_index()
    pos = s.index.searchsorted(dates, side="left") - 1
    vals = [s.iloc[p] if p >= 0 else np.nan for p in pos]
    return pd.Series(vals, index=dates, dtype=float)


def us_change(series: pd.Series, dates: pd.DatetimeIndex, kind: str = "log") -> pd.Series:
    """US change that arrived between consecutive Indian sessions (see module docstring).

    Dates after the series ends give NaN rather than a stale zero.
    """
    level = last_value_before(series, dates)
    end = series.dropna().index.max()
    level[dates > end + pd.offsets.BDay(1)] = np.nan
    return np.log(level).diff() if kind == "log" else level.diff()


def normalise_flow(net: pd.Series, gross: pd.Series, window: int = 60) -> pd.Series:
    """Net flow as % of average daily FPI turnover over the *previous* `window` days.

    Rs 5,000 crore meant far more in 2017 than in 2026; scaling makes days comparable.
    """
    base = gross.rolling(window, min_periods=window // 2).mean().shift(1)
    return 100 * net / base


def build_panel(flows: pd.DataFrame, fred: pd.DataFrame, nse: pd.DataFrame) -> pd.DataFrame:
    """One row per Indian trading day with flows, Indian returns and US changes."""
    nse_days = nse.index
    early = flows.index[flows.index < nse_days.min()]
    calendar = early.union(nse_days)
    f = flows.copy()
    f["report_date"] = f.index
    f.index = reporting_to_trade_date(flows.index, calendar)
    f = f[f.index.notna()]
    sums = f[["buy_cr", "sell_cr", "net_cr", "net_usd_mn", "net_exchange_cr"]]
    p = sums.groupby(level=0).sum()
    p.index.name = "trade_date"
    gross = p["buy_cr"] + p["sell_cr"]
    p["flow"] = normalise_flow(p["net_cr"], gross)
    p["flow_exch"] = normalise_flow(p["net_exchange_cr"], gross)

    d = p.index
    for name in ["nasdaq", "sp500", "dollar", "usdinr"]:
        p[name] = 100 * us_change(fred[name], d)
    p["us10y"] = 100 * us_change(fred["us10y"], d, kind="diff")      # basis points
    p["nasdaq_excess"] = p["nasdaq"] - p["sp500"]

    # Nifty: official index where available, NIFTYBEES ETF returns before that.
    idx = 100 * np.log(nse["nifty50"]).diff()
    etf = 100 * np.log(nse["niftybees"]).diff()
    # Cumulate before reindexing so a session with no NSDL report is not lost.
    p["nifty"] = _on_dates(idx.combine_first(etf), d)
    for c in ["niftybank", "niftyit"]:
        p[c] = _on_dates(100 * np.log(nse[c]).diff(), d)
    return p


def _on_dates(ret: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    return ret.dropna().cumsum().reindex(dates).diff()


def to_period(panel: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aggregate to weeks/months/quarters: flows and returns both add up over days."""
    cols = ["net_cr", "nasdaq", "sp500", "nasdaq_excess", "dollar", "us10y", "usdinr", "nifty"]
    # us_ret[T+1] is the US session that follows Indian day T, so a calendar period of
    # Indian trading lines up with US returns shifted back by one row.
    x = panel[cols].copy()
    us = ["nasdaq", "sp500", "nasdaq_excess", "dollar", "us10y", "usdinr"]
    x[us] = x[us].shift(-1)
    g = x.groupby(x.index.to_period(freq))
    out = g.sum(min_count=1)
    gross = (panel["buy_cr"] + panel["sell_cr"]).groupby(panel.index.to_period(freq)).sum()
    base = gross.rolling(3, min_periods=1).mean().shift(1)
    out["flow"] = 100 * out["net_cr"] / base
    full = g["nifty"].apply(lambda s: s.notna().all())
    out.loc[~full, "nifty"] = np.nan
    return out
