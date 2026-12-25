"""Statistical tests. Hypothesis under test: corr(FPI flow, NASDAQ return) < 0."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


def block_bootstrap_corr(x: pd.Series, y: pd.Series, block: int = 20, n: int = 2000,
                         seed: int = 0) -> dict:
    """Correlation with a circular block-bootstrap 95% interval.

    Flows are strongly autocorrelated, so the textbook interval is too narrow. Resampling
    whole blocks of days keeps that dependence.
    """
    d = pd.concat([x, y], axis=1, sort=True).dropna().to_numpy()
    m = len(d)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(m / block))
    starts = rng.integers(0, m, size=(n, k))
    idx = ((starts[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    a, b = d[:, 0][idx], d[:, 1][idx]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"r": float(np.corrcoef(d.T)[0, 1]), "lo": float(lo), "hi": float(hi), "n": m}


def lead_lag(flow: pd.Series, us: pd.Series, max_lag: int = 10, **kw) -> pd.DataFrame:
    """corr(flow[T], us[T-k]). k >= 0: US news known before India trades (US leads).
    k = -1: the US session right after the Indian close. k < 0: flows lead."""
    rows = [{"k": k, **block_bootstrap_corr(flow, us.shift(k), **kw)}
            for k in range(-max_lag, max_lag + 1)]
    return pd.DataFrame(rows).set_index("k")


def ols_hac(y: pd.Series, X: pd.DataFrame, lags: int = 10):
    """OLS with Newey-West errors (robust to autocorrelation and changing volatility)."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    return sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})


def add_lags(s: pd.Series, lags: int, name: str) -> pd.DataFrame:
    return pd.DataFrame({f"{name}_l{i}": s.shift(i) for i in range(1, lags + 1)})


def granger(cause: pd.Series, effect: pd.Series, lags: int) -> dict:
    """Do past values of `cause` improve a forecast of `effect` beyond its own past?
    Robust (Newey-West) Wald test that all lags of `cause` are zero."""
    X = pd.concat([add_lags(effect, lags, "own"), add_lags(cause, lags, "x")], axis=1)
    m = ols_hac(effect, X)
    names = [f"x_l{i}" for i in range(1, lags + 1)]
    w = m.wald_test(np.eye(len(m.params))[[list(m.params.index).index(c) for c in names]],
                    use_f=True, scalar=True)
    return {"lags": lags, "F": float(w.statistic), "p": float(w.pvalue),
            "sum_coef": float(m.params[names].sum()), "n": int(m.nobs)}


def bic_lags(cause: pd.Series, effect: pd.Series, max_lags: int = 10) -> int:
    """Lag length by BIC, all candidates fitted on the same sample."""
    full = pd.concat([effect.rename("y"), add_lags(effect, max_lags, "own"),
                      add_lags(cause, max_lags, "x")], axis=1).dropna()
    best = {}
    for p in range(1, max_lags + 1):
        cols = [f"{a}_l{i}" for a in ("own", "x") for i in range(1, p + 1)]
        best[p] = sm.OLS(full["y"], sm.add_constant(full[cols])).fit().bic
    return min(best, key=best.get)


def adf_p(s: pd.Series) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return float(adfuller(s.dropna(), autolag="BIC")[1])


def pick_events(flow: pd.Series, n: int = 40, gap: int = 10) -> pd.DatetimeIndex:
    """The n largest outflow days, at least `gap` trading days apart so windows differ."""
    pos = {d: i for i, d in enumerate(flow.index)}
    chosen: list[pd.Timestamp] = []
    for d in flow.dropna().sort_values().index:
        if all(abs(pos[d] - pos[c]) >= gap for c in chosen):
            chosen.append(d)
        if len(chosen) == n:
            break
    return pd.DatetimeIndex(sorted(chosen))


def event_study(ret: pd.Series, events: pd.DatetimeIndex, before: int = 5, after: int = 10,
                n_placebo: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Mean cumulative return around events, against random dates from the same sample.

    `ret` must be indexed on the event calendar. The placebo band answers: how unusual is
    this path compared with picking the same number of days at random?
    """
    r = ret.to_numpy(float)
    offs = np.arange(-before, after + 1)
    ok = np.array([i for i in range(before, len(r) - after)
                   if np.isfinite(r[i - before:i + after + 1]).all()])
    pos = ret.index.get_indexer(events)
    pos = pos[np.isin(pos, ok)]
    cum = np.cumsum(r[ok[:, None] + offs], axis=1)
    where = {p: i for i, p in enumerate(ok)}
    mean = cum[[where[p] for p in pos]].mean(0)
    rng = np.random.default_rng(seed)
    pl = np.array([cum[rng.integers(0, len(ok), len(pos))].mean(0) for _ in range(n_placebo)])
    lo, hi = np.percentile(pl, [2.5, 97.5], axis=0)
    centre = pl.mean(0)
    p = (np.abs(pl - centre) >= np.abs(mean - centre)).mean(0)
    out = pd.DataFrame({"mean": mean, "placebo_mean": centre, "lo": lo, "hi": hi, "p": p},
                       index=pd.Index(offs, name="day"))
    out.attrs["n_events"] = len(pos)
    return out


def up_rate_table(flow: pd.Series, ret: pd.Series) -> dict:
    """How often did NASDAQ rise in outflow periods vs inflow periods? Fisher exact p."""
    from scipy.stats import fisher_exact
    d = pd.concat([flow.rename("f"), ret.rename("r")], axis=1).dropna()
    out, inn = d[d.f < 0], d[d.f >= 0]
    t = [[int((out.r > 0).sum()), int((out.r <= 0).sum())],
         [int((inn.r > 0).sum()), int((inn.r <= 0).sum())]]
    return {"outflow_n": len(out), "up_given_outflow": float((out.r > 0).mean()),
            "inflow_n": len(inn), "up_given_inflow": float((inn.r > 0).mean()),
            "mean_ret_outflow": float(out.r.mean()), "mean_ret_inflow": float(inn.r.mean()),
            "p": float(fisher_exact(t)[1])}
