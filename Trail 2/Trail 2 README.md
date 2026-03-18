# Trail 2 Visualization Code

This folder contains reusable code to regenerate the visualization package from the broader project folder's dashboard-safe dataset.

## What the code does

The script reads the dashboard-safe CSV from the sibling project folder:

- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

It then:

- rebuilds the analysis fields needed for plotting
- saves compact analysis summary CSVs into `Trail 2/03_Analysis_Outputs`
- regenerates the visualization PNG files into `Trail 2/05_Visualizations`

The script creates these visuals:

- group means with 95% confidence intervals
- violin plots for H1, H2, and H3 outcomes
- Mann-Whitney effect size chart
- hierarchical regression Delta R2 chart
- interaction plots for H4a, H4b, and H4c
- reliability plot by group

## Files in this folder

- `generate_visualizations.py`
- `requirements.txt`
- `03_Analysis_Outputs/`
- `05_Visualizations/`

## How to run

### On this machine

Use the Anaconda Python that already has the scientific stack available:

```bash
cd "/Users/harish.muruganandam/1405 Final Project/Trail 2"
/opt/anaconda3/bin/python3 generate_visualizations.py
```

### Generic Python environment

If you move or zip the broader project and run it on another machine:

```bash
cd "1405 Final Project/Trail 2"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_visualizations.py
```

## Zip portability

Yes, this setup is designed to stay portable if you zip the broader `1405 Final Project` folder and unpack it somewhere else.

It will still run smoothly as long as:

- `Trail 2` stays inside the broader `1405 Final Project` folder
- the dashboard-safe CSV remains at:
  - `02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`
- the required Python packages are installed

The script uses relative paths, not machine-specific absolute paths.

## Outputs written by the script

Summary CSVs:

- `Trail 2/03_Analysis_Outputs/01_Descriptive_Stats/visualization_measure_summary.csv`
- `Trail 2/03_Analysis_Outputs/01_Descriptive_Stats/visualization_reliability_summary.csv`
- `Trail 2/03_Analysis_Outputs/02_Hypothesis_Tests/visualization_mann_whitney_summary.csv`
- `Trail 2/03_Analysis_Outputs/02_Hypothesis_Tests/visualization_hierarchical_summary.csv`

Visualization PNGs:

- `Trail 2/05_Visualizations/*.png`

## Notes

- The script does not modify the source dashboard-safe CSV.
- If the sibling folder structure changes, update the CSV path near the top of `generate_visualizations.py`.
