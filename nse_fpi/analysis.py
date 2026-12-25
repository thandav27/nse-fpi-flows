"""Run every test and return one results dictionary. `python -m nse_fpi` calls this."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import align, sources, stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_panel(data: Path = DATA) -> pd.DataFrame:
    flows = pd.read_csv(data / "fpi_equity_daily.csv", index_col=0, parse_dates=True)
    nse = pd.read_csv(data / "nse_closes.csv", index_col=0, parse_dates=True)
    fred = sources.load_fred(data / "raw")
    return align.build_panel(flows, fred, nse)


def regressions(p: pd.DataFrame) -> dict:
    """Daily flow on US returns, adding controls step by step. All regressors except
    `nasdaq_after` were known before the Indian session."""
    own = stats.add_lags(p["flow"], 5, "flow")
    after = p["nasdaq"].shift(-1).rename("nasdaq_after")
    macro = p[["dollar", "us10y"]]
    specs = {
        "1 NASDAQ only": p[["nasdaq"]],
        "2 + dollar, US 10y": p[["nasdaq", "dollar", "us10y"]],
        "3 + past flows": pd.concat([p[["nasdaq"]], macro, own], axis=1),
        "4 S&P 500 and NASDAQ-minus-S&P": pd.concat(
            [p[["sp500", "nasdaq_excess"]], macro, own], axis=1),
        "5 + NASDAQ session after India closes": pd.concat(
            [p[["nasdaq"]], after, macro, own], axis=1),
        "6 + previous-day Nifty (2022 on)": pd.concat(
            [p[["nasdaq"]], macro, own, p["nifty"].shift(1).rename("nifty_l1")], axis=1),
    }
    out = {}
    for name, X in specs.items():
        m = stats.ols_hac(p["flow"], X)
        out[name] = {"n": int(m.nobs), "r2": float(m.rsquared), "coef": {
            c: {"b": float(m.params[c]), "t": float(m.tvalues[c]), "p": float(m.pvalues[c])}
            for c in m.params.index if c != "const" and not c.startswith("flow_l")}}
    return out


def run(p: pd.DataFrame) -> tuple[dict, dict]:
    """Returns (json-ready results, tables for charts)."""
    res, tab = {}, {}
    full = p
    p = p[p["flow"].notna()]
    res["sample"] = {"start": str(p.index.min().date()), "end": str(p.index.max().date()),
                     "days": len(p), "outflow_days": int((p.net_cr < 0).sum())}

    same = p["nasdaq"].shift(-1)          # US session on the same calendar date
    res["daily"] = {
        "nasdaq_known_before_trading": stats.block_bootstrap_corr(p.flow, p.nasdaq),
        "nasdaq_after_india_closes": stats.block_bootstrap_corr(p.flow, same),
        "sp500_known": stats.block_bootstrap_corr(p.flow, p.sp500),
        "nasdaq_excess_known": stats.block_bootstrap_corr(p.flow, p.nasdaq_excess),
        "dollar_known": stats.block_bootstrap_corr(p.flow, p.dollar),
        "us10y_known": stats.block_bootstrap_corr(p.flow, p.us10y),
        "spearman_known": float(p.flow.corr(p.nasdaq, method="spearman")),
    }
    res["horizons"] = {}
    for freq, name, block in [("W", "weekly", 8), ("M", "monthly", 6), ("Q", "quarterly", 3)]:
        q = align.to_period(p, freq)
        q = q.iloc[1:-1]                                      # drop partial end periods
        tab[name] = q
        rel = q.nasdaq - q.nifty
        res["horizons"][name] = {
            "nasdaq": stats.block_bootstrap_corr(q.flow, q.nasdaq, block),
            "nasdaq_excess_over_sp500": stats.block_bootstrap_corr(q.flow, q.nasdaq_excess, block),
            "nasdaq_minus_nifty_2022on": stats.block_bootstrap_corr(q.flow, rel, block),
            "nifty_2022on": stats.block_bootstrap_corr(q.flow, q.nifty, block),
            "up_rate": stats.up_rate_table(q.flow, q.nasdaq)}
    res["up_rate_daily"] = stats.up_rate_table(p.flow, same)

    tab["lead_lag"] = stats.lead_lag(p.flow, p.nasdaq)
    res["lead_lag"] = {int(k): {c: float(v) for c, v in r.items()}
                       for k, r in tab["lead_lag"].iterrows()}

    roll = p.flow.rolling(250).corr(p.nasdaq)
    monthly = tab["monthly"]
    rollm = monthly.flow.rolling(24).corr(monthly.nasdaq)
    tab["rolling"], tab["rolling_m"] = roll, rollm
    res["rolling"] = {"daily250_min": float(roll.min()), "daily250_max": float(roll.max()),
                      "daily250_share_negative": float((roll.dropna() < 0).mean()),
                      "monthly24_min": float(rollm.min()), "monthly24_max": float(rollm.max()),
                      "monthly24_share_negative": float((rollm.dropna() < 0).mean()),
                      "monthly24_last": float(rollm.iloc[-1])}
    res["by_year"] = {
        int(y): {"r_daily": float(g.flow.corr(g.nasdaq)), "net_cr": float(g.net_cr.sum()),
                 "nasdaq_pct": float(100 * (2.718281828459045 ** (g.nasdaq.sum() / 100) - 1))}
        for y, g in full.groupby(full.index.year)}

    res["adf_p"] = {c: stats.adf_p(p[c]) for c in ["flow", "nasdaq"]}
    # In the panel the US return on row T was known before Indian day T, so for the
    # flow -> NASDAQ direction the effect is the session *after* the Indian close.
    lag1 = stats.bic_lags(p.nasdaq.shift(-1), p.flow)
    lag2 = stats.bic_lags(p.flow, same)
    res["granger"] = {
        "nasdaq_to_flow": [stats.granger(p.nasdaq.shift(-1), p.flow, k)
                           for k in sorted({lag1, 5, 10})],
        "flow_to_nasdaq": [stats.granger(p.flow.shift(-1), same, k)
                           for k in sorted({lag2, 5, 10})],
        "bic": {"nasdaq_to_flow": lag1, "flow_to_nasdaq": lag2}}

    res["regressions"] = regressions(p)

    ev = stats.pick_events(p.flow)
    sess = same                                               # day 0 = after India closes
    tab["event_nasdaq"] = stats.event_study(sess, ev)
    tab["event_nifty"] = stats.event_study(p.nifty, ev)
    tab["event_dollar"] = stats.event_study(p.dollar.shift(-1), ev)
    ev_raw = stats.pick_events(p.net_cr)
    tab["event_nasdaq_raw"] = stats.event_study(sess, ev_raw)
    tab["events"] = p.loc[ev, ["net_cr", "flow"]].assign(
        nasdaq_before=p.nasdaq.reindex(ev), nasdaq_after=sess.reindex(ev))
    for k in ["event_nasdaq", "event_nifty", "event_dollar", "event_nasdaq_raw"]:
        t = tab[k]
        res[k] = {"n": t.attrs["n_events"], **{
            f"day{d}": {c: float(t.loc[d, c]) for c in t.columns} for d in (-1, 0, 5, 10)}}
    # Windows that start at the event: nothing from before it is mixed in.
    fwd = lambda s, n: s.shift(-(n - 1)).rolling(n).sum()     # noqa: E731
    res["event_forward"] = {}
    for n in (1, 5, 10):
        r = fwd(sess, n)
        res["event_forward"][n] = {"after_outflow": float(r.reindex(ev).mean()),
                                   "all_days": float(r.mean())}

    # The strongest versions of the hypothesis: only recent years, and rotation out of
    # India *given* how Nifty did.
    m24, m36 = monthly.iloc[-24:], monthly.iloc[-36:]
    res["recent"] = {
        "monthly_last24": stats.block_bootstrap_corr(m24.flow, m24.nasdaq, 3),
        "monthly_last36": stats.block_bootstrap_corr(m36.flow, m36.nasdaq, 3),
        "daily_2025_2026": stats.block_bootstrap_corr(p.flow["2025":], p.nasdaq["2025":]),
        "outflow_months_last24": int((m24.net_cr < 0).sum()),
        "outflow_months_last24_nasdaq_up": int(((m24.net_cr < 0) & (m24.nasdaq > 0)).sum()),
        "nasdaq_up_months_last24": int((m24.nasdaq > 0).sum())}
    w = tab["weekly"]
    res["rotation_weekly"] = {}
    for name, cols in {"nasdaq + nifty": ["nasdaq", "nifty"],
                       "nasdaq + nifty + dollar": ["nasdaq", "nifty", "dollar"]}.items():
        m = stats.ols_hac(w.flow, w[cols], lags=4)
        res["rotation_weekly"][name] = {"n": int(m.nobs), **{
            c: {"b": float(m.params[c]), "t": float(m.tvalues[c]), "p": float(m.pvalues[c])}
            for c in cols}}

    calm = p[(p.index.year != 2020)]
    res["granger_excl_2020"] = {
        "flow_to_nasdaq": stats.granger(calm.flow.shift(-1), calm.nasdaq.shift(-1), 1),
        "nasdaq_to_flow": stats.granger(calm.nasdaq.shift(-1), calm.flow, 4)}
    res["granger_flow_to_nasdaq_by_half"] = {
        k: stats.granger(q.flow.shift(-1), q.nasdaq.shift(-1), 1)
        for k, q in {"2017-2021": p[:"2021"], "2022-2026": p["2022":]}.items()}

    res["robustness"] = {
        "raw_crore": stats.block_bootstrap_corr(p.net_cr, p.nasdaq),
        "usd": stats.block_bootstrap_corr(p.net_usd_mn, p.nasdaq),
        "exchange_only": stats.block_bootstrap_corr(p.flow_exch, p.nasdaq),
        "excl_2020": stats.block_bootstrap_corr(p.flow[p.index.year != 2020],
                                                p.nasdaq[p.index.year != 2020]),
        "excl_top_1pct_flows": stats.block_bootstrap_corr(
            p.flow[p.flow.abs() < p.flow.abs().quantile(.99)], p.nasdaq),
        "2017_2021": stats.block_bootstrap_corr(p.flow[:"2021"], p.nasdaq[:"2021"]),
        "2022_2026": stats.block_bootstrap_corr(p.flow["2022":], p.nasdaq["2022":]),
        # what a naive merge on NSDL's printed date would have shown
        "naive_printed_date": _naive(p)}
    return res, tab


def _naive(p: pd.DataFrame) -> dict:
    """Reporting date T merged with the US return of calendar date T: two sessions off."""
    return stats.block_bootstrap_corr(p.flow, p.nasdaq.shift(-2))
