# Thesis Statistical Replication

## Inputs
- Thesis PDF reviewed: `Master Thesis Emmanuel Harish.pdf`
- Main analysis dataset used: `Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

## Main Findings Reproduced
- Manipulation check: perceived irresponsibility was much higher in treatment than control (`U = 342`, `p < .001`, `rrb = 0.983`)
- H1: affective commitment was lower in treatment (`U = 25164.5`, `p < .001`, `rrb = -0.258`)
- H2: normative commitment was lower in treatment (`U = 26782`, `p < .001`, `rrb = -0.339`)
- H3: continuance commitment was also lower in treatment (`U = 23455`, `p 0.001`, `rrb = -0.173`); Bayesian replication via Bayesian independent-samples t-test gave `BF10 = 17.73` (`BF01 = 0.056`)
- Spearman correlations closely match the thesis matrix, including negative correlations between irresponsibility and AC (`rho = -0.315`), NC (`rho = -0.392`), and CC (`rho = -0.157`)
- Moderation models reproduce the thesis pattern: AC interaction significant (`beta = -0.092`, `p = < .001`), NC interaction significant (`beta = -0.068`, `p = < .001`), CC interaction not significant (`beta = -0.010`, `p = 0.603`)

## Key Caveats
- The thesis regression appendix uses `n = 395`. The closest match came from excluding five raw tenure strings that are likely to have been treated as non-numeric in JASP (`2 months`, `2 mothns`, `1 year`, `5 years`, `<1`) while retaining `1,5`.
- No separate pre-test dataset was found in the project, so Appendix A could not be rerun from raw data.
- Table 5 industry distributions do not reproduce from the safe CSV because the current `Industry` column is much more anonymized than the thesis table. The inferential statistics still match closely.
- Table 6 in the thesis appears to contain at least two reliability inconsistencies: the printed Job Satisfaction alpha (`0.88`) and Irresponsibility Index alpha (`0.91`) do not match the item-level data, while Appendix B1 reliability values do.
- The job-satisfaction manipulation-check `p = 0.955` can be reproduced only as a one-sided test in the non-supported direction; the two-sided p-value from the current data is `0.090`.

## Output Layout
- Workbook: `thesis_statistical_replication.xlsx`
- Report: `thesis_replication_summary.md`
- Tables:
  - `tables/01_core/`
  - `tables/02_appendix/`
  - `tables/03_regression/`
  - `tables/04_audit/`
- Figures:
  - `figures/01_group_checks/`
  - `figures/02_simple_slopes/`
- Detailed discrepancy log: `tables/04_audit/discrepancy_log.csv`
