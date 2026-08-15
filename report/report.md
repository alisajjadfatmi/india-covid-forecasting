# One-week-ahead COVID-19 forecasting for Indian states

## Objective

Forecast next week's reported cases at state level while testing whether lagged mobility adds information beyond recent case history. The analysis covers 34 Indian states and union territories from March 2020 to August 2021.

## Data and integration

Daily confirmed cases from the COVID19-India API were completed to a state-date panel and summed into Sunday-ending weeks. Retail, workplace and residential Google Community Mobility values were averaged to the same state-week grain and lagged by one week. Census 2011 population was joined as a static scale feature. The final panel has 76 weeks; two negative weekly totals caused by revisions were clipped to zero, and 2.12% missing mobility values were imputed using training-window medians.

State-level analysis exposes timing differences hidden by an India total: the 2020 rise was spread across states, while the April-May 2021 wave was sharper and more synchronized. Kerala remained elevated after the national decline.

## Forecast design

The model predicts the log change from the latest observed week, using current and 1/2/4-week case lags, a four-week case mean, recent growth, one-week-lagged mobility, seasonal terms, state identity and log population. A compact histogram gradient-boosted model captures non-linear interactions. Its forecast is blended with persistence; the weight is selected from five values using only the final eight weeks of each training window. This dampening lets the method revert to persistence when a trend model is not supported.

Evaluation uses five expanding four-week folds from 28 March to 8 August 2021 (680 state-week forecasts). No target from a test fold enters model fitting or weight selection. MAE expresses error in state-week cases, WAPE is the primary volume-weighted metric, RMSLE emphasizes proportional error, and percentage bias detects systematic over- or underprediction.

## Results

| Model | MAE | WAPE | RMSLE | Bias |
|---|---:|---:|---:|---:|
| Persistence | 8,488 | 28.4% | 0.544 | -0.1% |
| Four-week mean | 19,138 | 64.1% | 1.090 | -1.1% |
| Case-only boost | 7,474 | 25.0% | 0.520 | +8.7% |
| Mobility boost | **7,128** | **23.9%** | 0.537 | +5.4% |

The mobility model improves WAPE by 16.0% relative to persistence and by 1.2 percentage points over the matched case-only ablation. It follows the post-peak decline better than the four-week mean. Mobility does not improve every objective: case-only RMSLE is lower, indicating that mobility's aggregate gain is accompanied by slightly weaker proportional accuracy in smaller series.

State errors remain uneven. Among high-burden states, Odisha and Kerala have the lowest WAPE; Uttar Pradesh and Delhi have the highest. The model also overshoots around the national peak, consistent with the +5.4% bias. The illustrative final forecast is dated 15 August 2021 and should not be interpreted as current.

## Assumptions and limitations

The forecast assumes reported cases are a stable-enough short-horizon target, all lagged inputs are available when a forecast is issued, states share enough structure for a pooled model, and patterns learned from earlier weeks remain informative in later folds. These are practical forecasting assumptions, not causal claims.

Reported cases still depend on testing and reporting practices. Mobility is an anonymized, opted-in sample measured relative to a January-February 2020 baseline and has privacy-related missingness. Population is static and partly reconciled to later boundaries. Testing, vaccination, variants, policy and weather are omitted. Backtests cover one major wave, so accuracy may change under a different variant or surveillance regime.

## Sources

COVID19-India API: https://data.covid19india.org/  
Google Community Mobility documentation: https://www.google.com/covid19/mobility/data_documentation.html  
Census of India A-02: https://censusindia.gov.in/nada/index.php/catalog/43333  
Andhra Pradesh and Telangana state statistics: https://cse.ap.gov.in/ and https://ecostat.telangana.gov.in/
