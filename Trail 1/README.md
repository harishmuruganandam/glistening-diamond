# Trail 1 | Thesis Replication Lab

This folder is the replication desk for the project. It pairs the thesis PDF with a Python workflow that rebuilds the main statistical outputs, exports the tables, generates the figures, and refreshes the summary files.

## What lives here

- `Master Thesis Emmanuel Harish.pdf` is the reference thesis document kept here for human reading
- `Thesis_Replication/run_thesis_replication.py` is the script that regenerates the replication outputs
- `Thesis_Replication/requirements.txt` lists the Python packages needed for the replication run
- `Thesis_Replication/thesis_replication_summary.md` is the generated markdown summary
- `Thesis_Replication/thesis_statistical_replication.xlsx` is the generated workbook
- `Thesis_Replication/tables/` stores the exported CSV tables
- `Thesis_Replication/figures/` stores the generated plots

## What this folder accesses

The script reads the dashboard-safe dataset from the main project bundle:

- `../02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

Important note: the PDF lives in this folder as a reference document, but the script does not parse the PDF directly. The Python workflow runs on the Step 6 dataset and then writes fresh outputs into `Thesis_Replication/`.

## What gets written when you run it

Running the script refreshes these outputs:

- `Thesis_Replication/thesis_replication_summary.md`
- `Thesis_Replication/thesis_statistical_replication.xlsx`
- `Thesis_Replication/tables/01_core/`
- `Thesis_Replication/tables/02_appendix/`
- `Thesis_Replication/tables/03_regression/`
- `Thesis_Replication/tables/04_audit/`
- `Thesis_Replication/figures/01_group_checks/`
- `Thesis_Replication/figures/02_simple_slopes/`

## How to run it locally

From inside `Trail 1/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r Thesis_Replication/requirements.txt
python3 Thesis_Replication/run_thesis_replication.py
```

If you are on Windows, activate with `.venv\Scripts\activate`.

## Do you need to change paths?

Usually, no.

If `Trail 1/` stays inside the full `1405 Final Project` folder, the script already knows where to find the shared Step 6 dataset. That makes the ZIP handoff easy: unzip the whole project, open `Trail 1/`, and run the commands above.

You only need to edit a path if you separate `Trail 1/` from the rest of the project. If that happens, update `DATA_PATH` near the top of `Thesis_Replication/run_thesis_replication.py` so it points to the new location of `Main Test Cleaned Data - Step 6 Dashboard Safe.csv`.
