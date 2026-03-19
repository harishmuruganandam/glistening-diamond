# 1405 Final Project | From Thesis to Live Dashboard

This project reimagines static statistical analysis through Codex and turns it into something more dynamic, intuitive, and easier to explore. The thesis still anchors the work, but the findings also live as an interactive dashboard so they can be communicated in a much more approachable light.

## Quick links

- Live dashboard: [glistening-white-diamond.streamlit.app](https://glistening-white-diamond.streamlit.app)
- Thesis record: [SSE thesis page](https://hhs.primo.exlibrisgroup.com/permalink/46SSOE_INST/idn7ua/alma991001677794606056)
- Thesis PDF: [Download PDF](https://arc.hhs.se/download.aspx?MediumId=6664)

## What lives in this folder

- `02_Cleaned_Data/` contains the cleaned dataset free of privacy markers
- `06_Dashboard/` contains the Streamlit app that powers the live dashboard
- `Trail 1/` contains the thesis replication bundle, including the reference PDF and the code that rebuilds tables, figures, and summary outputs
- `Trail 2/` contains the visualization regeneration script plus the exported charts and analysis summaries

Each of the main runnable folders has its own `README.md`, so someone opening the ZIP can drop into the folder they care about and get instructions right there.

## The shared data spine

These files are the backbone of the project:

- `02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv` is the privacy-safe runtime dataset used by the dashboard and both trail scripts

## Fastest way to run the live dashboard locally

From this folder:

```bash
cd "06_Dashboard"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
streamlit run app.py
```

If you are on Windows, activate the environment with `.venv\Scripts\activate` instead.

Streamlit will print a local address, usually `http://localhost:8501`. Open that in your browser.

If you want to rebuild the dashboard-safe dataset before launching the app, run this first:

```bash
python3 scripts/prepare_dashboard_data.py
```

## Do I need to change any paths?

Usually, no.

If you share or unzip the full `1405 Final Project` folder and keep the folder structure intact, the code already resolves paths automatically with relative `Path(...)` logic. That means the clean handoff option is simple: zip the whole folder, unzip it anywhere, and run from there.

## When path edits are actually needed

You only need to edit paths if you pull one folder out of the bundle and move it somewhere on its own.

- If you move `06_Dashboard/` away from the main project, update `UPSTREAM_DATA_PATH` and `SOURCE_DATA_PATH` in `06_Dashboard/dashboard_data.py`
- If you move `Trail 1/` away from the main project, update `DATA_PATH` in `Trail 1/Thesis_Replication/run_thesis_replication.py`
- If you move `Trail 2/` away from the main project, update `csv_path` inside `resolve_paths()` in `Trail 2/generate_visualizations.py`

