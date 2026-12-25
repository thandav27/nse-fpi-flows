"""Data access: NSDL daily FPI flows, FRED series, NSE index closes.

NSDL publishes one archive page per month. Each day is filed under a *reporting date*
and covers trades up to the previous trading day; `align.py` handles that shift.
"""
from __future__ import annotations

import html
import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

NSDL_URL = "https://www.fpi.nsdl.co.in/web/Reports/Archive.aspx"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}&cosd={start}"
FRED_SERIES = {
    "NASDAQCOM": "nasdaq",
    "SP500": "sp500",
    "DTWEXBGS": "dollar",
    "DGS10": "us10y",
    "DEXINUS": "usdinr",
}
# The client says what it is. It does not imitate a browser.
HEADERS = {
    "User-Agent": "nse-fpi-flows/0.1 (academic research; +https://github.com/thandav27)",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en",
}


def parse_amount(x) -> float:
    """NSDL number -> float. Accounting style: '(566.03)' means -566.03."""
    s = str(x).replace(",", "").strip()
    if s in {"", "-", "nan", "None"}:
        return float("nan")
    neg = s.startswith("(") and s.endswith(")")
    value = float(s.strip("()"))
    return -value if neg else value


def parse_nsdl_month(page: str) -> tuple[pd.DataFrame, float]:
    """Parse one archive page.

    Returns (daily equity flows, NSDL's own equity total for the month). The total lets
    the caller check that no day was lost or misread.
    """
    table = None
    for t in pd.read_html(io.StringIO(page)):
        if "Reporting Date" in " ".join(map(str, t.columns.to_flat_index())):
            table = t
            break
    if table is None:
        raise ValueError("no daily FPI table on this page")
    t = table.iloc[:, :8].copy()
    t.columns = ["date", "asset", "route", "buy", "sell", "net", "net_usd", "fx"]
    eq = t[(t["asset"] == "Equity")]

    is_day = eq["date"].astype(str).str.fullmatch(r"\d{2}-[A-Za-z]{3}-\d{4}")
    day = eq[is_day].copy()
    day["report_date"] = pd.to_datetime(day["date"], format="%d-%b-%Y")
    for c in ["buy", "sell", "net", "net_usd"]:
        day[c] = day[c].map(parse_amount)
    sub = day[day["route"] == "Sub-total"].set_index("report_date")
    exch = day[day["route"] == "Stock Exchange"].set_index("report_date")
    out = pd.DataFrame({
        "buy_cr": sub["buy"], "sell_cr": sub["sell"], "net_cr": sub["net"],
        "net_usd_mn": sub["net_usd"], "net_exchange_cr": exch["net"],
    }).sort_index()

    tot = eq[~is_day & eq["date"].astype(str).str.match(r"Total for [A-Za-z]")
             & (eq["route"] == "Sub-total")]
    total = parse_amount(tot["net"].iloc[0]) if len(tot) else float("nan")
    return out, total


def download_nsdl(start: str, end: str, cache: Path, delay: float = 3.0) -> list[Path]:
    """Fetch month pages politely (one at a time, cached) and return the files."""
    cache.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    session = requests.Session()
    session.headers.update(HEADERS)
    form: dict[str, str] | None = None
    files = []
    for m in months:
        path = cache / f"{m}.html"
        files.append(path)
        if path.exists():
            continue
        if form is None:
            form = _hidden_fields(session.get(NSDL_URL, timeout=90).text)
        to_date = min(m.end_time.normalize(), pd.Timestamp(end))
        body = dict(form, __EVENTTARGET="btnSubmit1", __EVENTARGUMENT="",
                    hdnDate=to_date.strftime("%d-%b-%Y"))
        for attempt in range(3):
            time.sleep(delay * (attempt + 1))
            try:
                r = session.post(NSDL_URL, data=body, timeout=120)
            except requests.RequestException:
                continue
            if r.ok and "Daily Trends in FPI" in r.text:
                path.write_text(r.text, encoding="utf-8")
                break
        else:
            raise RuntimeError(f"NSDL returned no report for {m}")
    return files


def _hidden_fields(page: str) -> dict[str, str]:
    out = {}
    for tag in re.findall(r"<input[^>]*>", page):
        if 'type="hidden"' not in tag:
            continue
        name = re.search(r'name="([^"]*)"', tag)
        value = re.search(r'value="([^"]*)"', tag)
        if name:
            out[name.group(1)] = html.unescape(value.group(1)) if value else ""
    return out


def build_flows(files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine month pages. Returns (daily flows, reconciliation against NSDL totals)."""
    frames, checks = [], []
    for f in files:
        d, total = parse_nsdl_month(Path(f).read_text(encoding="utf-8"))
        frames.append(d)
        checks.append({"month": Path(f).stem, "days": len(d),
                       "sum_of_days": round(d["net_cr"].sum(), 2), "nsdl_total": total})
    flows = pd.concat(frames).sort_index()
    check = pd.DataFrame(checks)
    check["diff"] = (check["sum_of_days"] - check["nsdl_total"]).round(2)
    return flows, check


def download_fred(start: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for sid in FRED_SERIES:
        r = requests.get(FRED_URL.format(id=sid, start=start), timeout=60)
        r.raise_for_status()
        (folder / f"{sid}.csv").write_text(r.text)


def fetch_missing_fred(folder: Path, start: str = "2016-01-01") -> list[str]:
    """Download only the series that are not on disk (NASDAQ and S&P 500 in a fresh clone).

    A file is written only once its content looks right, so a failed or blocked download
    never leaves something behind that would be read as data.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fetched = []
    for sid in FRED_SERIES:
        path = folder / f"{sid}.csv"
        if path.exists():
            continue
        r = requests.get(FRED_URL.format(id=sid, start=start), timeout=60)
        r.raise_for_status()
        if sid not in r.text.split("\n", 1)[0] or r.text.count("\n") < 1000:
            raise RuntimeError(f"FRED returned something other than the {sid} series")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(r.text)
        tmp.replace(path)
        fetched.append(sid)
    return fetched


def load_fred(folder: Path) -> pd.DataFrame:
    """Levels on US trading days; holidays are left as NaN, never filled."""
    cols = {}
    for sid, name in FRED_SERIES.items():
        s = pd.read_csv(Path(folder) / f"{sid}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        cols[name] = pd.to_numeric(s, errors="coerce")
    return pd.DataFrame(cols).rename_axis("date")
