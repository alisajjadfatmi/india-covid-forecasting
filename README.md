# One-week-ahead COVID-19 forecasting for Indian states

This repository builds a weekly state panel from reported COVID-19 cases, Google mobility and Census population, then evaluates a one-week-ahead forecasting model with rolling-origin backtests.

## Headline result

The final 20-week backtest contains 680 forecasts across 34 states and union territories.

| Model | MAE (cases/state-week) | WAPE | RMSLE | Bias |
|---|---:|---:|---:|---:|
| Persistence: next week = this week | 8,488 | 28.4% | 0.544 | -0.1% |
| Four-week mean | 19,138 | 64.1% | 1.090 | -1.1% |
| Boosted growth, case features only | 7,474 | 25.0% | **0.520** | +8.7% |
| Boosted growth + mobility | **7,128** | **23.9%** | 0.537 | +5.4% |

The mobility model reduces WAPE by 16.0% relative to persistence. The case-only ablation has a slightly better RMSLE, so mobility helps aggregate accuracy more than it helps proportional error in small states.

## Reproduce

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
python run_pipeline.py
python tests/test_features.py
```

The first run downloads about 45 MB of public source data into `data/raw/`; later runs use the cache. Use `python run_pipeline.py --refresh` to redownload it.

## Workflow

1. Convert daily confirmed cases to complete Sunday-ending weeks.
2. Aggregate state-level mobility to the same weeks and join Census population.
3. Create case lags, recent growth, one-week-lagged mobility and calendar features.
4. Forecast next-week log growth with one global gradient-boosted tree model.
5. Blend the model with persistence. The blend weight is chosen on the last eight weeks of each training window, never on its test fold.
6. Evaluate five expanding four-week folds from 28 March to 8 August 2021.

This is a rolling one-week-ahead forecast: when predicting a later week inside a test block, its immediately preceding observed week is available. The model is not allowed to learn from any target inside that test block.

## Why these choices

- **State-week scale:** state data retains a useful spatial dimension, while weekly aggregation reduces daily reporting noise.
- **Global model:** pooling states gives more training examples and shares epidemic patterns; state indicators retain local differences.
- **Growth target:** predicting the change from the latest week makes persistence the natural zero-growth forecast and handles different state sizes.
- **Lagged mobility:** retail, workplace and residential mobility are plausible leading indicators. A one-week lag respects Google's stated 2-3 day production delay.
- **Population:** log population helps the model distinguish scale without assuming 2011 counts are current.
- **Backtesting:** expanding, time-ordered folds reproduce how a forecast would have been issued. Random train/test splits would leak future wave structure.

## Metrics

- **MAE** gives the typical absolute error for a state-week.
- **WAPE** is the main metric because it expresses total absolute error relative to total case volume.
- **RMSLE** limits domination by the largest states and measures proportional error.
- **Bias** shows systematic over- or under-forecasting.

## Data and cleaning decisions

| Source | Use | Preparation |
|---|---|---|
| [COVID19-India API](https://data.covid19india.org/) | Daily state confirmed cases | Complete daily panel, Sunday-ending weekly sums |
| [Google Community Mobility](https://www.google.com/covid19/mobility/data_documentation.html) | Retail, workplace and residential change from baseline | State rows, weekly means, one-week lags |
| [Census of India A-02](https://censusindia.gov.in/nada/index.php/catalog/43333) | 2011 state population | Auditable lookup table; AP/Telangana split from [Andhra Pradesh](https://cse.ap.gov.in/MISdownload/MIS_REPORT_NOTIFICATION/Educational%20Statistics%202020-21.pdf) and [Telangana](https://ecostat.telangana.gov.in/telangana_glance.html) statistics |

India totals, unknown locations, Ladakh and the merged Dadra and Nagar Haveli/Daman and Diu series are excluded because they either duplicate states or do not align with Google's spatial boundaries. Two negative weekly case totals caused by retrospective revisions are clipped to zero. Remaining missing mobility values (2.12%) are imputed with training-window medians.

## Findings

- The model matches or improves on persistence in all five folds because the blend can fall back to persistence when recent validation does not support a larger adjustment.
- It tracks the second-wave decline much better than a four-week mean, which reacts too slowly.
- Among the 12 highest-burden states, WAPE is lowest in Odisha and Kerala and highest in Uttar Pradesh and Delhi. State-level uncertainty is therefore material even when national aggregate performance improves.
- The dated forecast in `results/next_week_forecast.csv` is an illustrative forecast for 15 August 2021, the week after the archived case series ends; it is not a current forecast.

## Limitations

Reported cases are not infections: testing, reporting delays and revisions change the target. Google mobility represents opted-in users and suppresses low-volume cells. Census population is static and partly adjusted to post-2011 state boundaries. The model omits testing, vaccination, variants, policy and weather; it is predictive, not causal. The 20-week evaluation covers one major wave, so performance may not transfer to a new pathogen or surveillance regime.

## Repository map

```text
run_pipeline.py               end-to-end entry point
src/data.py                   download, clean and integrate
src/forecast.py               features, backtests and final forecast
src/visualize.py              three report-ready figures
data/reference/               population and boundary lookup
data/processed/               generated state-week tables
results/                      predictions, metrics and figures
report/report.pdf             two-page analysis
tests/test_features.py        timing/no-leakage check
```
