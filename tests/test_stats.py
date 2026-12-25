"""Known-answer tests: plant an effect, check that it is found with the right sign and lag."""
import numpy as np
import pandas as pd
import pytest

from nse_fpi import align, stats


def _world(effect: float, n: int = 1500, seed: int = 1):
    """US index plus Indian flows that respond to the last US session before trading."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n)
    r = rng.normal(0, 1, n)
    us = pd.Series(100 * np.exp(np.cumsum(r) / 100), index=days)
    flow = pd.Series(effect * np.r_[0, r[:-1]] + rng.normal(0, 1, n), index=days)
    return flow, 100 * align.us_change(us, days)


@pytest.mark.parametrize("effect", [-0.5, 0.5])
def test_lead_lag_finds_sign_and_lag(effect):
    flow, us = _world(effect)
    t = stats.lead_lag(flow, us, 4, n=200)
    assert t.r.abs().idxmax() == 0                         # 0 = last night's US session
    assert np.sign(t.r[0]) == np.sign(effect)
    assert (t.r.drop(0).abs() < 0.1).all()


def test_granger_direction():
    flow, us = _world(0.5)
    assert stats.granger(us.shift(-1), flow, 2)["p"] < 1e-6
    assert stats.granger(flow.shift(-1), us.shift(-1), 2)["p"] > 0.01


def test_bootstrap_interval_covers_zero_when_unrelated():
    flow, us = _world(0.0)
    c = stats.block_bootstrap_corr(flow, us)
    assert c["lo"] < 0 < c["hi"]


def test_bootstrap_is_wider_for_autocorrelated_series():
    rng = np.random.default_rng(0)
    ar = lambda: pd.Series(rng.normal(size=1000)).ewm(alpha=.1).mean()   # noqa: E731
    x, y = ar(), ar()
    w = lambda b: (lambda c: c["hi"] - c["lo"])(stats.block_bootstrap_corr(x, y, b))  # noqa: E731
    assert w(40) > 1.5 * w(1)


def test_events_are_the_largest_outflows_and_spaced():
    f = pd.Series(np.zeros(100), index=pd.bdate_range("2024-01-01", periods=100))
    f.iloc[[20, 21, 60]] = [-9, -10, -5]
    ev = stats.pick_events(f, n=2, gap=10)
    assert list(ev) == [f.index[21], f.index[60]]


def test_event_study_recovers_planted_drop():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, .2, 1000), index=pd.bdate_range("2020-01-01", periods=1000))
    ev = r.index[50:950:30]
    r.loc[ev] -= 2
    t = stats.event_study(r, ev, n_placebo=500)
    assert t.loc[0, "mean"] == pytest.approx(-2, abs=.3) and t.loc[0, "p"] < .01
    assert t.loc[-1, "p"] > .01


def test_up_rate_table_counts():
    t = stats.up_rate_table(pd.Series([-1, -1, 1, 1]), pd.Series([1, -1, 1, 1]))
    assert (t["up_given_outflow"], t["up_given_inflow"]) == (.5, 1.0)
