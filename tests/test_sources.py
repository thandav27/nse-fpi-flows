from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nse_fpi import sources

FIX = Path(__file__).parent / "fixtures"
DATA = Path(__file__).parent.parent / "data"


@pytest.mark.parametrize("raw,expected", [
    ("(566.03)", -566.03), ("4318.90", 4318.90), ("1,234.50", 1234.5), ("0.00", 0.0)])
def test_accounting_brackets_are_negative(raw, expected):
    assert sources.parse_amount(raw) == expected


def test_blank_is_missing_not_zero():
    assert np.isnan(sources.parse_amount("-"))


@pytest.fixture(scope="module")
def january():
    return sources.parse_nsdl_month((FIX / "nsdl_2017_01.html").read_text())


def test_real_page_first_day(january):
    d, _ = january
    first = d.loc["2017-01-02"]
    assert first["buy_cr"] == 2231.13 and first["sell_cr"] == 2910.00
    assert first["net_cr"] == -678.87
    assert first["net_exchange_cr"] == -566.03            # excludes primary market


def test_real_page_days_add_up_to_nsdl_total(january):
    d, total = january
    assert d["net_cr"].sum() == pytest.approx(total, abs=0.05)


def test_every_month_reconciles():
    c = pd.read_csv(DATA / "nsdl_reconciliation.csv")
    assert len(c) == 120
    assert (c["diff"].abs() < 0.05).all()


def test_bundled_flows_are_consistent():
    f = pd.read_csv(DATA / "fpi_equity_daily.csv", index_col=0, parse_dates=True)
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert not f.isna().any().any()
    assert (f.buy_cr - f.sell_cr - f.net_cr).abs().max() < 0.05
    assert (f.index.dayofweek < 5).all()
