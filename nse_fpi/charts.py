"""Charts for the README (docs/) and square-ish cards for LinkedIn (docs/linkedin/)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, RED, INK, MUTED, GRID = "#257de0", "#dc3c3d", "#191919", "#5f6368", "#e6e6e6"
SOURCE = "Data: NSDL (confirmed FPI equity trades), FRED, NSE. Daily, Feb 2017 – Dec 2026."


def _clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)


def up_rate(ax, res, tab):
    names = ["weekly", "monthly", "quarterly"]
    for i, n in enumerate(names):
        u = res["horizons"][n]["up_rate"]
        for dx, key, cnt, col in [(-.2, "up_given_inflow", "inflow_n", BLUE),
                                  (.2, "up_given_outflow", "outflow_n", RED)]:
            v = 100 * u[key]
            ax.bar(i + dx, v, .37, color=col,
                   label={BLUE: "FPIs net bought India", RED: "FPIs net sold India"}[col] if i == 0 else None)
            ax.text(i + dx, v + 1.2, f"{v:.0f}%", ha="center", color=INK, weight="bold")
            ax.text(i + dx, 2, f"n={u[cnt]}", ha="center", color="white", fontsize="small")
    ax.set_xticks(range(3), ["Weeks", "Months", "Quarters"])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75], ["0", "25", "50", "75%"])
    ax.legend(frameon=False, loc="upper left", ncols=2, columnspacing=1.2, handlelength=1)
    _clean(ax)


def lead_lag(ax, res, tab):
    t = tab["lead_lag"].loc[-6:8]
    x = -t.index                                    # US session relative to the Indian day
    col = [BLUE if (r.lo > 0) else "#b8bcc2" for r in t.itertuples()]
    ax.bar(x, t.r, .7, color=col)
    ax.vlines(x, t.lo, t.hi, color=INK, lw=1.2)
    ax.axhline(0, color=INK, lw=1)
    ax.axvline(.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(-.09, .27)
    ax.text(.35, .25, "US sessions BEFORE\nIndia trades", ha="right", va="top", color=MUTED)
    ax.text(.65, .25, "US sessions AFTER\nIndia closes", ha="left", va="top", color=MUTED)
    ticks = [-8, -6, -4, -2, 0, 1, 3, 5]
    ax.set_xticks(ticks, [f"{v - 1:+d}" if v <= 0 else f"+{v}" for v in ticks])
    ax.set_xlabel("US session relative to the Indian trading day "
                  "(−1 = previous night, +1 = same evening)", color=MUTED)
    _clean(ax)


def event(ax, res, tab):
    t = tab["event_nasdaq"]
    ax.fill_between(t.index, t.lo, t.hi, color="#eceef1", lw=0)
    ax.plot(t.index, t.placebo_mean, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.plot(t.index, t["mean"], color=RED, lw=2.4, marker="o", ms=5)
    ax.axhline(0, color=INK, lw=.8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_ylim(-2.6, 3.2)
    ax.text(.15, 3.05, "outflow day", color=MUTED, va="top")
    ax.text(10, -1.75, "NASDAQ around the 40\nbiggest outflow days", color=INK,
            ha="right", va="top", weight="bold")
    ax.text(10, 2.62, "95% range for 40 random days", color=MUTED, ha="right", va="bottom")
    ax.set_yticks([-2, -1, 0, 1, 2, 3], ["−2%", "−1%", "0", "+1%", "+2%", "+3%"])
    ax.set_xticks([-5, -3, 0, 3, 5, 10])
    ax.set_xlabel("Trading days (0 = US session right after the Indian close)", color=MUTED)
    _clean(ax)


def rolling(ax, res, tab):
    r = tab["rolling_m"].dropna()
    x = r.index.to_timestamp()
    ax.plot(x, r, color=BLUE, lw=2.4)
    ax.axhline(0, color=INK, lw=1)
    ax.fill_between(x, r, 0, where=r < 0, color=RED, alpha=.35, lw=0, interpolate=True)
    ax.set_ylim(-.45, .85)
    ax.plot(x[-1], r.iloc[-1], "o", color=RED, ms=7)
    ax.annotate(f"{r.iloc[-1]:.2f}".replace("-", "−"), (x[-1], r.iloc[-1]), xytext=(-8, -16),
                textcoords="offset points", ha="right", weight="bold", color=INK)
    ax.text(x[0], .8, "↑ move together", color=MUTED, va="top")
    ax.text(x[0], -.4, "↓ opposite directions (the hypothesis)", color=MUTED)
    _clean(ax)


FIGS = {
    "up_rate": (up_rate, "NASDAQ rose less often when foreigners sold India",
                "Share of periods in which NASDAQ rose. The hypothesis says red should be taller."),
    "lead_lag": (lead_lag, "Flows follow last night's NASDAQ, in the same direction",
                 "Correlation of daily FPI equity flow with NASDAQ returns. Lines: 95% intervals; "
                 "blue: above zero."),
    "event_study": (event, "Before the biggest outflow days, NASDAQ was falling",
                    "Average cumulative NASDAQ return from five sessions before."),
    "rolling": (rolling, "The link has faded: in 2026 it fell to about zero",
                "Rolling 24-month correlation, monthly FPI equity flow vs NASDAQ. "
                "Latest 95% interval: {lo} to {hi}."),
}
CARD_TITLES = {
    "up_rate": "My hunch: foreigners sell India when\nNASDAQ rises. The data disagrees.",
    "lead_lag": "Foreign flows follow last night's\nNASDAQ, in the same direction",
    "event_study": "Before the biggest outflow\ndays, NASDAQ was falling",
    "rolling": "But the link has faded: in 2026\nit fell to about zero",
}


def _wrap(s: str, n: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, n))


def save_all(res: dict, tab: dict[str, pd.DataFrame], docs: Path) -> list[Path]:
    (docs / "linkedin").mkdir(parents=True, exist_ok=True)
    out = []
    m24 = res["recent"]["monthly_last24"]
    lo, hi = (f"{m24[k]:+.2f}".replace("-", "−") for k in ("lo", "hi"))
    figs = {k: (d, t, sub.format(lo=lo, hi=hi)) for k, (d, t, sub) in FIGS.items()}
    font = {"font.family": ["Inter", "DejaVu Sans"], "axes.unicode_minus": True}
    for name, (draw, title, sub) in figs.items():
        with plt.rc_context({**font, "font.size": 11}):
            fig, ax = plt.subplots(figsize=(10, 5.6))
            fig.subplots_adjust(left=.07, right=.97, top=.83, bottom=.15)
            draw(ax, res, tab)
            fig.text(.02, .95, title, weight="bold", fontsize=15, va="center", color=INK)
            fig.text(.02, .89, sub, color=MUTED, va="center")
            fig.text(.02, .02, SOURCE, color=MUTED, fontsize=8.5)
            out.append(docs / f"{name}.png")
            fig.savefig(out[-1], dpi=160)
            plt.close(fig)
    for i, (name, (draw, _, sub)) in enumerate(figs.items(), 1):
        with plt.rc_context({**font, "font.size": 14.5}):
            fig, ax = plt.subplots(figsize=(8.64, 10.8))
            fig.subplots_adjust(left=.1, right=.95, top=.735, bottom=.14)
            draw(ax, res, tab)
            if ax.get_xlabel():
                ax.set_xlabel(_wrap(ax.get_xlabel(), 58), color=MUTED)
            fig.text(.05, .955, CARD_TITLES[name], weight="bold", fontsize=25, va="top",
                     color=INK, linespacing=1.2)
            fig.text(.05, .84, _wrap(sub, 66), color=MUTED, va="top", linespacing=1.35)
            fig.text(.05, .025, SOURCE, color=MUTED, fontsize=10.5)
            fig.text(.95, .055, f"{i}/{len(FIGS)}", color=MUTED, ha="right", fontsize=10.5)
            out.append(docs / "linkedin" / f"{i}_{name}.png")
            fig.savefig(out[-1], dpi=125)
            plt.close(fig)
    return out
