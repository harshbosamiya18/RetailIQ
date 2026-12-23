# RetailIQ: Phase 1 guide

## 1. Roadmap
| Phase | Work | Done when |
|---|---|---|
| 1 | Setup, download, load, validate | Quality report reviewed |
| 2 | Cleaning pipeline (rest of Module 1) | Every removed row has a counted reason |
| 3 | SQL Server schema, loading, analytical queries | SQL totals match pandas totals |
| 4 | EDA | Findings written with their evidence |
| 5 | Statistical analysis | Hypotheses fixed before testing |
| 6 | Feature engineering with cutoff dates | Leakage tests pass |
| 7 | Segmentation | Clusters profiled and checked for stability |
| 8 | Repeat-purchase model | Beats baseline on a later time window |
| 9 | Customer value model | Same, using MAE and RMSE |
| 10 | Recommender | Compared with popularity baseline |
| 11 | Demand forecasting | Rolling-origin backtest |
| 12 | Explainability | SHAP on the saved models |
| 13 | Decision engine and A/B test design | Labelled as proposed, not run |
| 14 | Streamlit app, deployment, README | Public app runs from saved artefacts |

Tests and logging are written in every phase, not left to the end.

## 2. Dataset acquisition
- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Citation: Chen, D. (2012). Online Retail II. https://doi.org/10.24432/C5CG6D
- Check the licence shown on that page and credit the author in your README.
- `python -m src.data_loader` downloads it. If that fails, download the zip in a
  browser and put `online_retail_II.xlsx` in `data/raw/`.

## 3. Data dictionary
| Our name | Workbook name | Meaning |
|---|---|---|
| InvoiceNo | Invoice | Transaction number; a C prefix marks a cancellation |
| StockCode | StockCode | Product code (text) |
| Description | Description | Product name |
| Quantity | Quantity | Units on the line |
| InvoiceDate | InvoiceDate | Date and time |
| UnitPrice | Price | Price per unit in GBP |
| CustomerID | Customer ID | Customer identifier, may be missing |
| Country | Country | Customer's country |
| SourceSheet | (added) | Workbook sheet of origin |

## Limitations
- One UK online gift-ware retailer with many wholesale customers: results may not generalise.
- Covers 01/12/2009 to 09/12/2011, so December 2011 is partial.
- Only about two annual cycles: yearly seasonality will be weakly estimated.
- No cost data (no profit), demographics or campaign exposure (no causal claims).
- Rows without a CustomerID can support sales analysis but not customer modelling.

## Decisions that affect later phases
- A 90-day target needs 90 observed days after the cutoff, so the last usable
  cutoff is around early September 2011.
- Streamlit Community Cloud cannot reach a SQL Server on your own computer.
  The app will read exported files; SQL Server stays the local analytics layer.

## 4. and 5. Environment and folders
Install Python 3.11 or 3.12 and Git. Unzip, open a terminal in `RetailIQ`.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt
    python setup_project.py
    git init

SQL Server (Developer edition) is only needed from Phase 3.

## 6. Load and validate
    python -m pytest -q             # expect all tests to pass
    python -m src.data_loader       # ends with the saved row count
    python -m src.validation        # prints and saves the quality report

UCI describes about 1.07 million rows. If your count is far from that, stop and check.

## What each file does
| File | Purpose |
|---|---|
| requirements.txt | Phase 1 dependencies |
| setup_project.py | Creates folders and .gitignore |
| config/settings.py | Paths, URL, column names |
| src/data_loader.py | Download, read, combine, save |
| src/validation.py | Data quality report |
| tests/test_phase1.py | Checks the logic on small fixtures |
