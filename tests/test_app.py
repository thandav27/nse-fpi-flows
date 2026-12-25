"""The app runs without errors and its headline matches the README."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from nse_fpi import analysis, sources  # noqa: E402

APP = str(Path(__file__).parent.parent / "app.py")
needs_fred = pytest.mark.skipif(
    not all((analysis.DATA / "raw" / f"{s}.csv").exists() for s in sources.FRED_SERIES),
    reason="run `python -m nse_fpi` once to download FRED data")


@pytest.fixture(autouse=True)
def _fresh_cache():
    st.cache_data.clear()


@needs_fred
def test_headline_numbers():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [m.value for m in at.metric[:4]] == ["+0.16", "+0.19", "+0.31", "+0.49"]
    assert "Not supported" in at.error[0].value


@needs_fred
def test_every_control_runs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("sp500").run()
    assert not at.exception
    lo, hi = at.sidebar.slider[0].value
    for a, b in [(lo.replace(year=2025, month=1, day=1), hi),
                 (lo, lo.replace(year=2018, month=6)),
                 (hi.replace(month=10), hi)]:                    # last one is under a year
        at.sidebar.slider[0].set_value((a, b)).run()
        assert not at.exception
    assert "at least one year" in at.warning[0].value


def test_fred_outage_shows_a_message_not_a_crash(monkeypatch):
    def down(*_, **__):
        raise RuntimeError("FRED unavailable")
    monkeypatch.setattr(sources, "fetch_missing_fred", down)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "could not be loaded from FRED" in at.error[0].value


def test_bad_fred_response_is_not_saved(monkeypatch, tmp_path):
    class Page:
        text = "<html>blocked</html>"
        def raise_for_status(self): ...
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Page())
    with pytest.raises(RuntimeError):
        sources.fetch_missing_fred(tmp_path)
    assert not list(tmp_path.iterdir())
