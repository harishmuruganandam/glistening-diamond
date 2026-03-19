# Trail 2 | Visualization Studio

This folder is the figure factory for the project. It takes the dashboard-safe dataset, rebuilds the plotting fields, refreshes compact analysis summaries, and exports the ready-to-share charts.

## What lives here

- `generate_visualizations.py` is the main script that regenerates the visuals and summary CSVs
- `requirements.txt` lists the Python packages needed to run the script
- `03_Analysis_Outputs/` stores refreshed descriptive and hypothesis-test summary files
- `05_Visualizations/` stores the exported PNG charts

## What this folder accesses

The script reads the shared dashboard-safe dataset from the main project bundle:

- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

It then rebuilds the outputs used for visual communication, including:

- group means with confidence intervals
- violin plots for H1, H2, and H3 outcomes
- a Mann-Whitney effect size chart
- a hierarchical regression delta R-squared chart
- interaction plots for H4A, H4B, and H4C
- a reliability-by-group plot

## What gets written when you run it

The source dataset is left untouched. The script writes refreshed outputs here instead:

- `03_Analysis_Outputs/01_Descriptive_Stats/visualization_measure_summary.csv`
- `03_Analysis_Outputs/01_Descriptive_Stats/visualization_reliability_summary.csv`
- `03_Analysis_Outputs/02_Hypothesis_Tests/visualization_mann_whitney_summary.csv`
- `03_Analysis_Outputs/02_Hypothesis_Tests/visualization_hierarchical_summary.csv`
- `05_Visualizations/*.png`

## How to run it locally

From inside `Trail 2/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 generate_visualizations.py
```

If you are on Windows, activate with `.venv\Scripts\activate`.

## Do you need to change paths?

Usually, no.

If `Trail 2/` stays inside the full `1405 Final Project` folder, the script will keep working after a ZIP handoff because it resolves the Step 6 dataset through relative paths. In plain English: zip the whole project, unzip it anywhere, and this script should still know where to look.

You only need to edit a path if you move `Trail 2/` away from the main project bundle. If that happens, update `csv_path` inside `resolve_paths()` in `generate_visualizations.py` so it points to the new location of `Main Test Cleaned Data - Step 6 Dashboard Safe.csv`.
