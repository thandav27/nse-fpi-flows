"""The README's claims, checked on the real data. Needs the FRED index files, which are
downloaded by `python -m nse_fpi` and not redistributed; skipped without them."""
import pytest

from nse_fpi import analysis

pytestmark = pytest.mark.skipif(not (analysis.DATA / "raw" / "NASDAQCOM.csv").exists()
                                or not (analysis.DATA / "raw" / "SP500.csv").exists(),
                                reason="run `python -m nse_fpi` once to download FRED data")


@pytest.fixture(scope="module")
def r():
    return analysis.run(analysis.load_panel())[0]


def test_correlation_is_positive_not_negative(r):
    assert r["daily"]["nasdaq_known_before_trading"]["lo"] > 0
    for h in ("weekly", "monthly", "quarterly"):
        assert r["horizons"][h]["nasdaq"]["lo"] > 0


def test_sign_survives_controls(r):
    for spec in list(r["regressions"].values()):
        c = spec["coef"].get("nasdaq") or spec["coef"]["nasdaq_excess"]
        assert c["b"] > 0 and c["p"] < .05


def test_nasdaq_fell_before_big_outflows(r):
    d = r["event_nasdaq"]["day-1"]
    assert d["mean"] < d["lo"]


def test_recent_period_is_inconclusive(r):
    c = r["recent"]["monthly_last24"]
    assert c["r"] < 0 and c["lo"] < 0 < c["hi"]


def test_reverse_granger_is_fragile(r):
    assert r["granger"]["flow_to_nasdaq"][0]["p"] < .05 < r["granger_excl_2020"]["flow_to_nasdaq"]["p"]


def test_november_2026_drives_the_latest_reading():
    from nse_fpi import align
    p = analysis.load_panel()
    m = align.to_period(p[p.flow.notna()], "M").iloc[1:-1]
    assert str(m.net_cr.idxmax()) == "2026-11"
    rest = m.iloc[-24:].drop(m.net_cr.idxmax())
    assert abs(rest.flow.corr(rest.nasdaq)) < 0.1
