"""`python -m nse_fpi` (or `nse-fpi`): refresh data and reproduce every number and chart."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import analysis, charts, sources


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nse-fpi", description=__doc__)
    ap.add_argument("--refresh-nsdl", metavar="YYYY-MM-DD",
                    help="download NSDL months from 2017 to this date (slow, cached)")
    ap.add_argument("--refresh-fred", action="store_true", help="download FRED series again")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)

    raw = analysis.DATA / "raw"
    if a.refresh_nsdl:
        files = sources.download_nsdl("2017-01", a.refresh_nsdl, raw / "nsdl")
        flows, check = sources.build_flows(files)
        bad = check[~(check["diff"].abs() < 0.05)]
        if len(bad):
            raise SystemExit(f"Days do not add up to NSDL's monthly total:\n{bad}")
        flows.to_csv(analysis.DATA / "fpi_equity_daily.csv")
        check.to_csv(analysis.DATA / "nsdl_reconciliation.csv", index=False)
    if a.refresh_fred or not all((raw / f"{s}.csv").exists() for s in sources.FRED_SERIES):
        print("Downloading FRED series ...")
        sources.download_fred("2016-01-01", raw)

    res, tab = analysis.run(analysis.load_panel())
    docs: Path = analysis.ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "results.json").write_text(json.dumps(res, indent=1, default=float))
    tab["events"].round(3).to_csv(docs / "outflow_events.csv")
    if not a.no_charts:
        charts.save_all(res, tab, docs)
    print_summary(res)


def print_summary(r: dict) -> None:
    ci = lambda d: f"{d['r']:+.2f}  [{d['lo']:+.2f}, {d['hi']:+.2f}]  n={d['n']}"  # noqa: E731
    s = r["sample"]
    print(f"\nSample {s['start']} to {s['end']}, {s['days']} days. "
          "Hypothesis: correlation < 0.\n\nCorrelation of FPI equity flow with NASDAQ")
    print("  daily, US news known before trading ", ci(r["daily"]["nasdaq_known_before_trading"]))
    print("  daily, US session after India closes", ci(r["daily"]["nasdaq_after_india_closes"]))
    for h, v in r["horizons"].items():
        print(f"  {h:36s}", ci(v["nasdaq"]))
    print("  last 24 months, monthly             ", ci(r["recent"]["monthly_last24"]))
    g = r["granger"]
    print(f"\nGranger p: NASDAQ -> flow {g['nasdaq_to_flow'][0]['p']:.1e}, "
          f"flow -> NASDAQ {g['flow_to_nasdaq'][0]['p']:.3f} "
          f"({r['granger_excl_2020']['flow_to_nasdaq']['p']:.3f} without 2020)")


if __name__ == "__main__":
    main()
