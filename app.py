"""Do foreign investors leave India when NASDAQ rises? - Streamlit app.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nse_fpi import align, analysis, sources, stats

REPO = "https://github.com/thandav27/nse-fpi-flows"
st.set_page_config(page_title="FPI flows vs NASDAQ", page_icon="🌏", layout="wide")

# ---------------------------------------------------------------- style
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#b8bcc2"
BLUE, RED = "#257de0", "#dc3c3d"          # bought / sold; validated colour-blind-safe pair


def style(fig: go.Figure, height: int = 360, hover: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None), hovermode=hover)
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=INK, zerolinewidth=1,
                     tickfont=dict(color=MUTED))
    return fig


def verdict(c: dict) -> str:
    """The hypothesis needs a negative correlation."""
    if c["lo"] > 0:
        return "Contradicts it"
    return "Supports it" if c["hi"] < 0 else "Inconclusive"


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading NASDAQ and S&P 500 from FRED ...")
def load() -> pd.DataFrame:
    sources.fetch_missing_fred(analysis.DATA / "raw")
    p = analysis.load_panel()
    # US session on the same calendar date: it opens after India has closed.
    for m in ("nasdaq", "sp500"):
        p[f"{m}_after"] = p[m].shift(-1)
    return p[p["flow"].notna()]


@st.cache_data
def horizon(freq: str) -> pd.DataFrame:
    """Full periods only; the first and last are partial."""
    return align.to_period(load(), freq).iloc[1:-1]


@st.cache_data
def corr(x: pd.Series, y: pd.Series, block: int = 20) -> dict:
    return stats.block_bootstrap_corr(x, y, block)


@st.cache_data
def lead_lag(flow: pd.Series, us: pd.Series) -> pd.DataFrame:
    return stats.lead_lag(flow, us, 8, n=1000)


@st.cache_data
def event(flow: pd.Series, ret: pd.Series, n: int) -> tuple[pd.DataFrame, int, list]:
    days = stats.pick_events(flow, n)
    t = stats.event_study(ret, days, n_placebo=3000)
    return t, t.attrs["n_events"], list(days)


st.title("Do foreign investors leave India when NASDAQ rises?")
st.caption("A test of a common intuition on every daily foreign portfolio investor (FPI) equity "
           "flow published by NSDL since 2017.")

try:
    full = load()
except Exception:                                   # noqa: BLE001 - any failure, same message
    st.error("NASDAQ and S&P 500 prices could not be loaded from FRED just now. They are "
             "third-party data and are not stored in the repository. Please reload in a minute. "
             "The saved result is shown below.")
    st.image(str(analysis.ROOT / "docs" / "up_rate.png"))
    st.markdown(f"Full write-up: [{REPO.split('//')[1]}]({REPO})")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("FPI flows vs NASDAQ")
market = st.sidebar.radio("US market", ["nasdaq", "sp500"],
                          format_func={"nasdaq": "NASDAQ Composite", "sp500": "S&P 500"}.get)
NAME = {"nasdaq": "NASDAQ", "sp500": "S&P 500"}[market]
lo_d, hi_d = full.index.min().date(), full.index.max().date()
start, end = st.sidebar.slider("Period", lo_d, hi_d, (lo_d, hi_d), format="MMM YYYY")
p = full.loc[str(start):str(end)]
if len(p) < 250:
    st.warning("Select at least one year: shorter samples say very little.")
    st.stop()
whole = (start, end) == (lo_d, hi_d)
st.sidebar.caption(f"{p.index.min():%d %b %Y} – {p.index.max():%d %b %Y} · {len(p):,} trading days")
if not whole:
    st.sidebar.caption("⚠️ Picking a period because it looks good is a way to fool yourself. "
                       "The full sample is the fair test.")
st.sidebar.markdown(f"[Code and write-up on GitHub]({REPO})")
st.sidebar.caption("Sources: NSDL, FRED, NSE. For education and research only. "
                   "Not investment advice.")


def periods(freq: str) -> pd.DataFrame:
    q = horizon(freq)
    s = q.index.start_time
    keep = (s >= pd.Timestamp(start) if start > lo_d else s >= s.min())
    keep &= (q.index.end_time <= pd.Timestamp(end) + pd.Timedelta(days=1)
             if end < hi_d else s <= s.max())
    return q[keep & q["flow"].notna()]


tab_v, tab_t, tab_e, tab_r, tab_m = st.tabs(
    ["Verdict", "Who leads whom", "Biggest outflow days", "Over time", "Method & data"])

# ================================================================ verdict
HORIZONS = [("W", "Weeks", 8), ("M", "Months", 6), ("Q", "Quarters", 3)]
with tab_v:
    rows = [("Days", corr(p.flow, p[market]))]
    ups = []
    for f, label, block in HORIZONS:
        q = periods(f)
        if len(q) >= 12:
            rows.append((label, corr(q.flow, q[market], block)))
        if (q.flow < 0).any() and (q.flow >= 0).any():
            ups.append((label, stats.up_rate_table(q.flow, q[market])))
    st.markdown(f"**The idea:** money rotates out of India into US stocks, so FPI flows and {NAME} "
                "should move in *opposite* directions (a correlation below zero).")
    for col, (label, c) in zip(st.columns(4), rows):
        col.metric(f"{label}: correlation", f"{c['r']:+.2f}",
                   help=f"n = {c['n']:,}. "
                        "Days: flow against the last US session before India opened.")
        col.caption(f"95%: {c['lo']:+.2f} to {c['hi']:+.2f} · {verdict(c).lower()}")
    v = [verdict(c) for _, c in rows]
    if all(x == "Contradicts it" for x in v):
        st.error(f"**Not supported.** The correlation is positive at every horizon, and every 95% "
                 f"interval is above zero. Foreigners tended to buy India when {NAME} rose and sell "
                 "when it fell.", icon="❌")
    elif "Supports it" in v:
        st.info("**Some support in this period.** At least one horizon has a correlation clearly "
                "below zero. Check whether it holds in the full sample.", icon="🔎")
    else:
        st.info(f"**Inconclusive in this period.** {v.count('Contradicts it')} of {len(v)} horizons "
                "contradict the idea, none supports it, and the rest could be chance.", icon="🔎")

    left, right = st.columns(2)
    with left:
        st.subheader(f"How often did {NAME} rise?")
        fig = go.Figure()
        for key, n, name, color in [("up_given_inflow", "inflow_n", "FPIs net bought India", BLUE),
                                    ("up_given_outflow", "outflow_n", "FPIs net sold India", RED)]:
            fig.add_bar(x=[a for a, _ in ups], y=[u[key] for _, u in ups], name=name,
                        marker_color=color, text=[f"{u[key]:.0%}" for _, u in ups],
                        textposition="outside", customdata=[u[n] for _, u in ups],
                        hovertemplate="%{y:.0%} of %{customdata} periods<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=.3, bargroupgap=.06)
        style(fig, 380, "closest").update_yaxes(range=[0, 1.05], tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("If the idea were right, red would be taller. p-values for the gap: "
                   + ", ".join(f"{a.lower()} {u['p']:.3f}" for a, u in ups) + ".")
    with right:
        st.subheader("Month by month")
        q = periods("M")
        fig = go.Figure(go.Scatter(
            x=q[market], y=q.net_cr / 1000, mode="markers",
            marker=dict(size=9, color=[RED if x < 0 else BLUE for x in q.net_cr],
                        line=dict(color="white", width=1)),
            text=[f"{x.start_time:%b %Y}" for x in q.index],
            hovertemplate="<b>%{text}</b><br>" + NAME + " %{x:+.1f}%<br>"
                          "FPI flow ₹%{y:+.1f} thousand crore<extra></extra>"))
        style(fig, 380, "closest")
        fig.update_xaxes(title_text=f"{NAME} return, % (log)", zeroline=True, zerolinecolor=INK)
        fig.update_yaxes(title_text="FPI equity flow, ₹ thousand crore")
        st.plotly_chart(fig, width="stretch")
        rot = int(((q.net_cr < 0) & (q[market] > 0)).sum())
        st.caption(f"The idea lives in the bottom-right corner: India sold, {NAME} up. That "
                   f"happened in {rot} of {len(q)} months. Hover to see which.")

# ================================================================ lead-lag
with tab_t:
    st.subheader("Flows follow last night's US session" if whole else "Flows around US sessions")
    t = lead_lag(p.flow, p[market])
    x = [-k - 1 if k >= 0 else -k for k in t.index]              # no session 0: India is between
    order = sorted(range(len(x)), key=lambda i: x[i])
    fig = go.Figure(go.Bar(
        x=[f"{x[i]:+d}" for i in order], y=t.r.iloc[order],
        marker_color=[BLUE if t.lo.iloc[i] > 0 else RED if t.hi.iloc[i] < 0 else GREY for i in order],
        error_y=dict(type="data", symmetric=False, array=(t.hi - t.r).iloc[order],
                     arrayminus=(t.r - t.lo).iloc[order], color=INK, thickness=1.2, width=0),
        customdata=t[["lo", "hi"]].iloc[order],
        hovertemplate="session %{x}<br>correlation %{y:+.2f}<br>"
                      "95%: %{customdata[0]:+.2f} to %{customdata[1]:+.2f}<extra></extra>"))
    fig.add_vline(x=sum(v < 0 for v in x) - .5, line=dict(color=MUTED, width=1, dash="dash"))
    style(fig, 380, "closest")
    fig.update_xaxes(type="category", title_text="US session relative to the Indian trading day "
                                                 "(−1 = previous night, +1 = same evening)")
    fig.update_yaxes(title_text="correlation with FPI flow")
    st.plotly_chart(fig, width="stretch")
    st.caption("Left of the dashed line: US news India already knew. Right: US sessions that came "
               "later. Blue or red: 95% interval excludes zero. Grey: could be chance.")

    st.subheader("What happens if you get the dates wrong?")
    st.markdown("NSDL prints a *reporting* date that covers the **previous** day's trades, and India "
                "closes before New York opens. A simple same-date merge misses both.")
    how = st.radio("Match flows to US returns by", ["Trade date and time zones", "NSDL's printed date"],
                   horizontal=True)
    good, naive = corr(p.flow, p[market]), corr(p.flow, p[market].shift(-2))
    shown = good if how.startswith("Trade") else naive
    a, b = st.columns(2)
    a.metric("Daily correlation", f"{shown['r']:+.2f}",
             help=f"95% interval {shown['lo']:+.2f} to {shown['hi']:+.2f}")
    b.metric("Compared with the other method", f"{(naive if shown is good else good)['r']:+.2f}")

# ================================================================ events
with tab_e:
    a, b = st.columns(2)
    n = a.slider("Number of outflow days", 10, 60, 40, 5,
                 help="The largest outflows relative to FPI turnover, at least 10 sessions apart.")
    et, used, days = event(p.flow, p[f"{market}_after"], n)
    st.subheader(f"{NAME} around the {used} biggest outflow days")
    fig = go.Figure()
    fig.add_scatter(x=et.index, y=et.hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=et.index, y=et.lo, mode="lines", fill="tonexty", fillcolor="#eceef1", line=dict(width=0),
                    name=f"95% range for {used} random days", hoverinfo="skip")
    fig.add_scatter(x=et.index, y=et.placebo_mean, mode="lines", name="Average random day",
                    line=dict(color=MUTED, dash="dash", width=1.5), hovertemplate="%{y:+.2f}%")
    fig.add_scatter(x=et.index, y=et["mean"], name="Outflow days", mode="lines+markers",
                    line=dict(color=RED, width=2.5), hovertemplate="%{y:+.2f}%")
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    style(fig, 400)
    fig.update_xaxes(title_text="trading days (0 = US session right after the Indian close)", dtick=1)
    fig.update_yaxes(title_text="cumulative return, %")
    st.plotly_chart(fig, width="stretch")
    d1 = et.loc[-1]
    where = "below" if d1["mean"] < d1.lo else "above" if d1["mean"] > d1.hi else "inside"
    st.caption(f"By the night before the outflow, {NAME} had moved {d1['mean']:+.1f}% on average, "
               f"{where} the range for random days. The idea predicts a rise.")
    tbl = p.loc[days[::-1], ["net_cr", market, f"{market}_after"]]
    tbl.insert(0, "Trade date", tbl.index.strftime("%d %b %Y"))
    tbl.columns = ["Trade date", "FPI net flow, ₹ crore", f"{NAME} night before, %",
                   f"{NAME} same evening, %"]
    with st.expander("See the days"):
        st.dataframe(tbl.style.format({tbl.columns[1]: "{:,.0f}", tbl.columns[2]: "{:+.2f}",
                                       tbl.columns[3]: "{:+.2f}"}), hide_index=True, width="stretch")

# ================================================================ over time
with tab_r:
    st.subheader("Has the relationship changed?")
    q = periods("M")
    w = st.select_slider("Rolling window (months)", [12, 18, 24, 36], 24)
    r = q.flow.rolling(w).corr(q[market]).dropna()
    if len(r) < 2:
        st.info("Select a longer period or a shorter window.")
    else:
        fig = go.Figure(go.Scatter(x=r.index.to_timestamp(), y=r, line=dict(color=BLUE, width=2.5),
                                   hovertemplate="%{y:+.2f}<extra></extra>"))
        style(fig, 360).update_yaxes(title_text="correlation, monthly", range=[-1, 1])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
        last = corr(q.flow.iloc[-w:], q[market].iloc[-w:], 3)
        st.caption(f"Above zero: move together. Below zero: the idea. The latest {w} months give "
                   f"{last['r']:+.2f}, with a 95% interval of {last['lo']:+.2f} to {last['hi']:+.2f}. "
                   "Short windows swing a lot by chance.")
        big = q.net_cr.abs().idxmax()
        if big in q.index[-w:]:
            rest = q.iloc[-w:].drop(big)
            st.caption(f"One month weighs heavily: {big.start_time:%B %Y} had the largest flow in "
                       f"the period (₹{q.net_cr[big] / 1e5:+.2f} lakh crore). Without it the latest "
                       f"reading is {rest.flow.corr(rest[market]):+.2f}.")

    st.subheader("Year by year")
    y = p.groupby(p.index.year).agg(net=("net_cr", "sum"), us=(market, "sum"))
    left, right = st.columns(2)
    for col, data, title, fmt in [
            (left, y.net / 1e5, "FPI equity flow, ₹ lakh crore", "₹%{y:+.2f} lakh crore"),
            (right, 100 * ((y.us / 100).map(math.exp) - 1), f"{NAME} return, %", "%{y:+.1f}%")]:
        fig = go.Figure(go.Bar(x=data.index.astype(str), y=data,
                               marker_color=[RED if v < 0 else BLUE for v in data],
                               hovertemplate=fmt + "<extra></extra>"))
        style(fig, 280, "closest").update_yaxes(title_text=title)
        fig.update_xaxes(type="category")
        col.plotly_chart(fig, width="stretch")
    st.caption("2025 looks like rotation: India sold, US up. But in 2019, 2020 and 2023 foreigners "
               "bought India while the US rose strongly, and in 2022 both fell. First and last "
               "years cover only the selected dates.")

# ================================================================ method
with tab_m:
    st.markdown(f"""
**Flow.** Net FPI equity investment (stock exchange plus primary market) as a percentage of average
daily FPI turnover over the previous 60 days, so that 2017 and 2026 are comparable.

**Dates.** NSDL files each day under a reporting date that covers the previous trading day; the app
shifts it back. A US return is matched to an Indian day only if New York had already closed.

**Uncertainty.** 95% intervals come from a block bootstrap, which respects the fact that flows are
strongly autocorrelated. Outflow days are compared with randomly chosen days.

**What this does not show.** Why investors traded. Correlation is not cause, and monthly and
quarterly samples are small. Some large outflow days fall at month-ends, where index rebalancing
may play a part.

**Data.** NSDL FPI Monitor (2,413 daily reports; all 120 months add up to NSDL's own totals), and
NASDAQ Composite and S&P 500 from FRED, loaded when the app starts. FRED carries only the
latest ten years of the S&P 500. Granger tests, regressions with dollar and yield controls,
and robustness checks are in the [write-up]({REPO}).

*For education and research only. Not investment advice.*
""")
    st.download_button("Download the FPI flows (CSV)",
                       (analysis.DATA / "fpi_equity_daily.csv").read_bytes(),
                       file_name="fpi_equity_daily.csv", mime="text/csv")
