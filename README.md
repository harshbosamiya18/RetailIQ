# RetailIQ: Customer Intelligence Platform

Predicts repeat purchases and 90-day revenue, segments customers, recommends
products and forecasts weekly demand for a UK online gift retailer.

**Live app:** 
https://retailiq-harshg18.streamlit.app/

## Data
[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(Chen, D.), 1,067,371 rows, Dec 2009 to 9 Dec 2011. Net revenue after cleaning:
GBP 18,927,399. Identified customers modelled: 5,852. Revenue peaks in November
in both years.

## Method
Labelled cleaning (no silent row drops), time-based validation, final evaluation
on a later 90-day window, saved models, Streamlit dashboard.

## Results (test window)
**Repeat purchase, random forest:** ROC-AUC 0.796, PR-AUC 0.774 (base rate 0.435).
92.8% of the top 10% of scored customers bought again.

**90-day revenue**

| Model | MAE (GBP) | RMSE (GBP) | R² |
|---|---|---|---|
| Gradient boosting | 388.8 | 2182.8 | 0.524 |
| Baseline: last 90 days | 408.5 | 2146.2 | 0.540 |

The model lowers MAE by about 5% but is slightly worse on RMSE and R², so it does
not clearly beat the baseline, particularly where errors are large.

**Recommendations (top 10, new products only)**

| Model | Precision | Recall | Hit rate | Coverage |
|---|---|---|---|---|
| Item similarity | 6.1% | 3.1% | 36.3% | 17.6% |
| Popularity | 4.1% | 1.7% | 29.0% | 1.8% |

## Proposed A/B test (not conducted)
- Population: At Risk customers, randomly split 50/50.
- Control: usual communication. Treatment: win-back offer.
- Primary metric: share purchasing within 90 days. Also track revenue after discount.
- Sample size: see `reports/app/ab_plan.csv` (5% significance, 80% power).
- Analysis: two-proportion test with a 95% confidence interval.
- Decision: roll out only if the interval is above zero and the gain covers the cost.

## Run
    pip install -r requirements-dev.txt
    python -m src.data_loader
    python -m src.preprocessing
    python -m src.pipeline
    python -m src.extras
    streamlit run app.py

## Limitations
One retailer, two years, no cost or campaign data. Revenue is not profit or
lifetime value. Explanations show associations, not causes.
