# nse-fpi-flows

[![Live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nse-fpi-flows.streamlit.app/)
![tests](https://github.com/thandav27/nse-fpi-flows/actions/workflows/tests.yml/badge.svg)

**▶ Live app: [nse-fpi-flows.streamlit.app](https://nse-fpi-flows.streamlit.app/)**

**Do foreign investors pull out of Indian equities when NASDAQ rises? I believed so. Ten years
of daily data say the opposite.**

Foreign portfolio investors (FPIs, formerly FIIs) sold Indian shares heavily in 2025 while
NASDAQ climbed, which suggests money rotating from India into US tech. This project tests that
idea on every daily FPI equity flow NSDL has published since 2017.

![NASDAQ up-rate in outflow and inflow periods](docs/up_rate.png)

In the [live app](https://nse-fpi-flows.streamlit.app/) you can change the period, switch to the S&P 500,
and see what the wrong dates do to the result.

[![Streamlit app](docs/app.png)](https://nse-fpi-flows.streamlit.app/)

## Verdict

**Not supported.** The hypothesis needs a *negative* correlation between FPI flows and NASDAQ.
It is positive at every horizon, and each 95% interval excludes zero:

| FPI equity flow vs NASDAQ | Correlation | 95% interval | n |
|---|---|---|---|
| Daily, last US session before India trades | **+0.16** | +0.12 to +0.20 | 2,382 |
| Daily, US session after India closes | +0.05 | +0.01 to +0.09 | 2,381 |
| Weekly | +0.19 | +0.07 to +0.30 | 513 |
| Monthly | +0.31 | +0.10 to +0.48 | 117 |
| Quarterly | +0.49 | +0.16 to +0.67 | 38 |

Foreigners tend to buy India when US stocks rise and sell when they fall. That fits shared risk
appetite better than rotation. The daily link is real but small: NASDAQ alone explains about 3%
of day-to-day variation in flows.

## Findings

**1. Flows follow last night's NASDAQ, in the same direction.** The link peaks at the US session
that ended just before India opened.

![Lead-lag correlations](docs/lead_lag.png)

**2. The dollar matters too; US yields add nothing.** Regression of daily flow (as % of average
FPI turnover) with Newey-West errors:

| | NASDAQ, +1% | Dollar index, +1% | US 10-year, +1 bp |
|---|---|---|---|
| NASDAQ only | +1.73 (t = 7.8) | | |
| + dollar and yield | +1.38 (t = 5.7) | −5.74 (t = −4.3) | +0.02 (t = 0.3) |
| + five days of past flows | +1.31 (t = 5.8) | −4.49 (t = −4.2) | +0.01 (t = 0.2) |

NASDAQ keeps its positive sign throughout. Splitting it into the S&P 500 and NASDAQ's gain *over*
the S&P also gives two positive coefficients, so there is no sign of a tech-specific pull.

**3. NASDAQ was falling before the biggest outflow days.** Around the 40 largest outflows, NASDAQ
had lost 1.8% over the previous sessions; for random days it gains 0.3% (p < 0.001).

![Event study](docs/event_study.png)

**4. Granger tests: NASDAQ helps predict flows; the reverse is fragile.** NASDAQ → flows has
p < 10⁻¹⁵. Flows → NASDAQ has p = 0.01, but p = 0.07 without 2020. Granger causality is about
forecasting, not cause.

## Where the intuition has a point

- **The link has faded.** The rolling 24-month correlation fell from about +0.4 in early 2025 to
  −0.16 in November 2026. That latest value has an interval of −0.41 to +0.29: it could be a new
  regime or noise. One month matters a lot: in November 2026 FPIs bought a record ₹1.62 lakh crore
  while NASDAQ fell. Without it the reading is −0.03, so "about zero" is the fair summary.
- **Whole years can look like rotation.** FPIs sold ₹1.66 lakh crore in 2025 while NASDAQ gained
  about 20%. But they also bought heavily in 2019, 2020 and 2023, when NASDAQ rose 36–44%, and
  sold in 2022, when it fell 33%.
- **NASDAQ does beat Nifty in outflow weeks** (correlation of flows with NASDAQ minus Nifty:
  −0.20, 2022 on). That comes from Nifty falling, not NASDAQ rising: with both in one regression,
  Nifty is strong (t = 9.7) and NASDAQ is not significant (t = −1.0).

![Rolling correlation](docs/rolling.png)

## Two timing traps

1. **NSDL's printed date is not the trade date.** Its footnote says each report covers trades up
   to the *previous* trading day. The data agree: flows correlate +0.38 with Nifty one trading day
   before the printed date and only +0.08 on it.
2. **India closes before New York opens.** A same-date merge pairs Indian flows with US news that
   had not happened yet.

Merging on the printed date gives a correlation of +0.05 instead of +0.16, hiding most of the
effect. Both rules are tested in `tests/test_align.py`.

## Methods

- **Flow:** net FPI equity investment (exchange + primary market) as % of average daily FPI
  turnover over the previous 60 days, because ₹5,000 crore meant far more in 2017 than in 2026.
- **US returns:** everything that arrived between two Indian sessions, so holidays lose nothing
  and no US session is counted twice.
- **Intervals:** circular block bootstrap, since flows are autocorrelated.
- **Granger:** Newey-West Wald tests, lag length by BIC, checked at 5 and 10 lags.
- **Event study:** 40 largest outflow days at least 10 sessions apart, against 5,000 draws of 40
  random days.
- **Robustness:** the daily result stays between +0.14 and +0.18 with raw rupees, dollars,
  exchange trades only, without 2020, without the top 1% of flows, and in each half of the sample.

## Limitations

- Correlation and forecasting tests do not show *why* investors traded.
- **Nifty data starts on 27 Dec 2021** (all the MCP server holds). Until Oct 2024 it is the
  NIFTYBEES ETF, whose daily returns correlate 0.99 with the index where they overlap. Tests
  without Nifty use the full period.
- Before 2022, the previous NSDL reporting day stands in for the previous trading day. After 2022
  the two calendars differ on about 5 days a year.
- Monthly and quarterly samples are small. The gap in the first chart is clear for weeks
  (p = 0.006), borderline for months (p = 0.05) and not significant for quarters (p = 0.31).
- FRED carries only the latest ten years of the S&P 500, so results that use it will lose their
  earliest days in later re-runs. NASDAQ is not affected.
- Net flow includes IPOs and block deals. Some large outflow days fall at month-ends, where index
  rebalancing may play a part; that is not modelled.

## Data

| Source | Series | In the repo? |
|---|---|---|
| [NSDL FPI Monitor](https://www.fpi.nsdl.co.in) | daily FPI equity flows, 2,413 reports | yes; all 120 months add up to NSDL's own totals |
| [FRED](https://fred.stlouisfed.org) | broad dollar index, US 10-year yield, USD/INR | yes |
| FRED | NASDAQ Composite, S&P 500 | no (third-party copyright); downloaded on first run |
| NSE | Nifty 50, Bank, IT, NIFTYBEES closes | yes, pulled via Claude and an NSE MCP server |

USD/INR, Nifty Bank and Nifty IT are loaded into the panel but not used in the headline tests.

## Run it

```bash
git clone https://github.com/thandav27/nse-fpi-flows
cd nse-fpi-flows
pip install -e ".[dev]"
python -m nse_fpi                              # downloads two FRED series, rebuilds everything
pytest -q                                      # 34 tests
streamlit run app.py                           # interactive app
python -m nse_fpi --refresh-nsdl 2026-12-24    # re-download NSDL (about 8 minutes, cached)
```

Eight of the tests check the claims above and the app, and are skipped until the FRED files are downloaded.
Every number here is in [`docs/results.json`](docs/results.json).

## Project layout

```
nse_fpi/sources.py    NSDL archive downloader and parser, FRED, reconciliation
nse_fpi/align.py      reporting-date shift, time zones, flow scaling
nse_fpi/stats.py      block bootstrap, lead-lag, Granger, Newey-West OLS, event study
nse_fpi/analysis.py   runs every test
nse_fpi/charts.py     README charts and LinkedIn cards
app.py                Streamlit app
tests/                34 tests: planted effects, real NSDL page, the README's claims, the app
```

Part of a series on Indian market data:
[nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline) ·
[nse-risk-dashboard](https://github.com/thandav27/nse-risk-dashboard)

Built with Python and Claude. *For education and research only. Not investment advice.*
