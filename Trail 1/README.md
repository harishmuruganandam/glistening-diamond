# Thesis Replication Bundle

This folder contains the thesis reference PDF plus the packaged replication bundle for the quantitative analysis.

## Main files

- `Master Thesis Emmanuel Harish.pdf`
- `Thesis_Replication/run_thesis_replication.py`
- `Thesis_Replication/requirements.txt`
- `Thesis_Replication/thesis_replication_summary.md`
- `Thesis_Replication/thesis_statistical_replication.xlsx`

## Bundle structure

- `Thesis_Replication/tables/01_core/`
- `Thesis_Replication/tables/02_appendix/`
- `Thesis_Replication/tables/03_regression/`
- `Thesis_Replication/tables/04_audit/`
- `Thesis_Replication/figures/01_group_checks/`
- `Thesis_Replication/figures/02_simple_slopes/`

## What the script reads

- `Master Thesis Emmanuel Harish.pdf` as the human reference source
- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv` as the runtime dataset

## How to run

From this folder:

```bash
/opt/anaconda3/bin/python3 Thesis_Replication/run_thesis_replication.py
```

In a generic environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r Thesis_Replication/requirements.txt
python Thesis_Replication/run_thesis_replication.py
```

## Important output note

When the script is rerun, it refreshes the outputs directly inside:

- `Thesis_Replication/`

That means the workbook, summary, tables, and figures in this bundle stay in sync with the latest run.
