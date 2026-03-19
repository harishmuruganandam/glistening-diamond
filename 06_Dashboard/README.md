# 06_Dashboard | The Live App Engine

This folder is the control room behind the live Streamlit app. It contains the dashboard interface, the data-prep logic, and the helper script that can rebuild the dashboard-safe dataset when needed.

## What lives here

- `app.py` is the Streamlit front end
- `dashboard_data.py` is the data and analysis layer
- `scripts/prepare_dashboard_data.py` rebuilds the Step 6 dashboard-safe CSV from the Step 5 analysis-ready CSV
- `requirements.txt` lists the Python packages needed to run the app

## What the app does

When you launch the app, it loads the privacy-safe dataset and renders the interactive dashboard tabs for:

- country coverage
- industry coverage
- descriptive statistics
- data preview
- H1, H2, and H3 nonparametric results
- H3 Bayesian factor analysis
- H4A, H4B, and H4C hierarchical regression views
- model summary

## What this folder accesses

The app expects the shared cleaned-data folder to sit beside `06_Dashboard/`.

It reads:

- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv` during normal runtime

## What it writes

The dashboard does not normally save plots or reports while you browse it.

The only file it may write is:

- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

That happens when `scripts/prepare_dashboard_data.py` or the data-prep logic rebuilds the privacy-safe dataset from Step 5.

## How to run it locally

From inside `06_Dashboard/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
streamlit run app.py
```

If you are on Windows, activate with `.venv\Scripts\activate`.

Streamlit will print a local address, usually `http://localhost:8501`.

## Optional: rebuild the Step 6 dataset first

If you want to force a fresh dashboard-safe CSV before opening the app, run:

```bash
python3 scripts/prepare_dashboard_data.py
```

Then launch the app with:

```bash
streamlit run app.py
```

## Do you need to change paths?

Usually, no.

If `06_Dashboard/` stays next to `02_Cleaned_Data/`, the app should work after a ZIP handoff without any path edits. The code already uses relative `Path(...)` logic, so the easiest handoff is simply to zip the whole `1405 Final Project` folder and keep that structure intact after unzipping.

You only need to edit paths if you move this folder on its own. If that happens, update `UPSTREAM_DATA_PATH` and `SOURCE_DATA_PATH` near the top of `dashboard_data.py`.
