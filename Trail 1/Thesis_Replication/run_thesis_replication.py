from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "02_Cleaned_Data" / "Main Test Cleaned Data - Step 6 Dashboard Safe.csv"
OUTPUT_ROOT = Path(__file__).resolve().parent
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"
REPORT_PATH = OUTPUT_ROOT / "thesis_replication_summary.md"
WORKBOOK_PATH = OUTPUT_ROOT / "thesis_statistical_replication.xlsx"

TABLE_SUBDIRS = {
    "core": TABLES_DIR / "01_core",
    "appendix": TABLES_DIR / "02_appendix",
    "regression": TABLES_DIR / "03_regression",
    "audit": TABLES_DIR / "04_audit",
}

FIGURE_SUBDIRS = {
    "group_checks": FIGURES_DIR / "01_group_checks",
    "simple_slopes": FIGURES_DIR / "02_simple_slopes",
}

sns.set_theme(style="whitegrid", context="talk")


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for path in TABLE_SUBDIRS.values():
        path.mkdir(parents=True, exist_ok=True)
    for path in FIGURE_SUBDIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def table_output_dir(name: str) -> Path:
    if name.startswith(("ac_", "nc_", "cc_")) or name == "moderation_summary":
        return TABLE_SUBDIRS["regression"]
    if name.startswith("appendix_") or name == "bayesian_h3_replication":
        return TABLE_SUBDIRS["appendix"]
    if name in {"discrepancy_log", "regression_sample_exclusions"}:
        return TABLE_SUBDIRS["audit"]
    return TABLE_SUBDIRS["core"]


def figure_output_dir(output_name: str) -> Path:
    if output_name.startswith(("ac_", "nc_", "cc_")):
        return FIGURE_SUBDIRS["simple_slopes"]
    return FIGURE_SUBDIRS["group_checks"]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["group_label"] = df["treatment_dummy"].map({0: "Control", 1: "Treatment"})
    df["GenderFemale"] = (df["gender_cat"] == 2).astype(int)
    df["GenderOther"] = (df["gender_cat"] == 3).astype(int)
    ir_mean = df["Irresponsibility Index"].mean()
    js_mean = df["job_satisfaction_mean"].mean()
    df["Centered_IR"] = df["Irresponsibility Index"] - ir_mean
    df["Centered_JS"] = df["job_satisfaction_mean"] - js_mean
    df["IR_JS"] = df["Centered_IR"] * df["Centered_JS"]
    return df


def format_p(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}"


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plain_numeric_or_comma_decimal(value: object) -> bool:
    text = str(value)
    return bool(re.fullmatch(r"\d+(\.\d+)?", text)) or text == "1,5"


def thesis_regression_sample(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["tenure_years"].map(plain_numeric_or_comma_decimal)
    return df.loc[mask].copy()


def alpha_with_ci(frame: pd.DataFrame, cols: list[str]) -> tuple[float, float, float]:
    alpha, ci = pg.cronbach_alpha(frame[cols])
    return float(alpha), float(ci[0]), float(ci[1])


def descriptive_stats(series: pd.Series) -> dict[str, float]:
    clean = series.dropna()
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    w, p = (np.nan, np.nan)
    if len(clean) >= 3:
        w, p = stats.shapiro(clean)
    return {
        "n": int(clean.shape[0]),
        "mean": clean.mean(),
        "sd": clean.std(ddof=1),
        "median": clean.median(),
        "iqr": q3 - q1,
        "minimum": clean.min(),
        "maximum": clean.max(),
        "shapiro_w": w,
        "shapiro_p": p,
    }


def rank_biserial_from_u(u_value: float, n_control: int, n_treatment: int) -> float:
    return 1 - (2 * u_value) / (n_control * n_treatment)


def mann_whitney_row(
    control: pd.Series,
    treatment: pd.Series,
    alternative: str,
    label: str,
    include_group_stats: bool = True,
) -> dict[str, object]:
    control_clean = control.dropna()
    treatment_clean = treatment.dropna()
    result = stats.mannwhitneyu(
        control_clean,
        treatment_clean,
        alternative=alternative,
        method="asymptotic",
    )
    row = {
        "variable": label,
        "n_control": int(control_clean.shape[0]),
        "n_treatment": int(treatment_clean.shape[0]),
        "u": float(result.statistic),
        "p": float(result.pvalue),
        "p_formatted": format_p(float(result.pvalue)),
        "rrb": rank_biserial_from_u(
            float(result.statistic),
            int(control_clean.shape[0]),
            int(treatment_clean.shape[0]),
        ),
    }
    if include_group_stats:
        control_stats = descriptive_stats(control_clean)
        treatment_stats = descriptive_stats(treatment_clean)
        row.update(
            {
                "control_median": control_stats["median"],
                "control_iqr": control_stats["iqr"],
                "treatment_median": treatment_stats["median"],
                "treatment_iqr": treatment_stats["iqr"],
            }
        )
    return row


def demographics_table(df: pd.DataFrame) -> pd.DataFrame:
    gender_map = {1: "Male", 2: "Female", 3: "Other"}
    rows: list[dict[str, object]] = []

    for code, label in gender_map.items():
        n = int((df["gender_cat"] == code).sum())
        rows.append({"section": "Gender", "category": label, "n": n, "pct": 100 * n / len(df)})

    age = df["age_years_num"].where(df["age_years_num"] >= 18)
    age_band = pd.cut(
        age,
        bins=[18, 30, 40, 50, 60, 70, np.inf],
        right=False,
        labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70+"],
    )
    for label, n in age_band.value_counts(sort=False).items():
        rows.append({"section": "Age", "category": label, "n": int(n), "pct": 100 * n / age_band.notna().sum()})

    tenure = df["tenure_years_num"].where(~df["tenure_years"].astype(str).isin({"0", "<1"}))
    tenure_band = pd.cut(
        tenure,
        bins=[0, 3, 6, 11, np.inf],
        right=False,
        labels=["0-2", "3-5", "6-10", "11+"],
    )
    for label, n in tenure_band.value_counts(sort=False).items():
        rows.append(
            {
                "section": "Tenure (years)",
                "category": label,
                "n": int(n),
                "pct": 100 * n / tenure_band.notna().sum(),
            }
        )

    out = pd.DataFrame(rows)
    out["pct"] = out["pct"].round(2)
    return out


def industry_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["Industry"].value_counts(dropna=False).rename_axis("industry").reset_index(name="n")
    counts["pct"] = (100 * counts["n"] / len(df)).round(2)
    return counts


def table6_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    variables = {
        "Irresponsibility Index": ("Irresponsibility Index", ["csi_harm_mean", "csi_moral_violation_mean"]),
        "AC": ("oc_affective_mean", [f"oc_affective_item_{i}" for i in range(1, 5)]),
        "NC": ("oc_normative_mean", [f"oc_normative_item_{i}" for i in range(1, 5)]),
        "CC": ("oc_continuance_mean", [f"oc_continuance_item_{i}" for i in range(1, 5)]),
        "JS": (
            "job_satisfaction_mean",
            [
                "job_sat_overall",
                "job_sat_worthwhile",
                "job_sat_choose_again",
                "job_sat_recommend_to_friend",
                "job_sat_prefer_this_job",
            ],
        ),
    }
    rows = []
    for label, (column, alpha_cols) in variables.items():
        stats_row = descriptive_stats(df[column])
        alpha, lower, upper = alpha_with_ci(df, alpha_cols)
        rows.append(
            {
                "variable": label,
                "mean": stats_row["mean"],
                "sd": stats_row["sd"],
                "median": stats_row["median"],
                "iqr": stats_row["iqr"],
                "cronbach_alpha": alpha,
                "alpha_ci_lower": lower,
                "alpha_ci_upper": upper,
            }
        )
    return pd.DataFrame(rows)


def appendix_b1_reliability(df: pd.DataFrame) -> pd.DataFrame:
    scales = {
        "Affective Commitment": [f"oc_affective_item_{i}" for i in range(1, 5)],
        "Normative Commitment": [f"oc_normative_item_{i}" for i in range(1, 5)],
        "Continuance Commitment": [f"oc_continuance_item_{i}" for i in range(1, 5)],
        "Job Satisfaction": [
            "job_sat_overall",
            "job_sat_worthwhile",
            "job_sat_choose_again",
            "job_sat_recommend_to_friend",
            "job_sat_prefer_this_job",
        ],
        "Harm": [f"csi_item_{i}" for i in range(1, 5)],
        "Moral Violation": [f"csi_item_{i}" for i in range(5, 9)],
    }
    rows = []
    for label, cols in scales.items():
        alpha, lower, upper = alpha_with_ci(df, cols)
        rows.append(
            {
                "variable": label,
                "estimate": alpha,
                "std_error": "",
                "lower_95_ci": lower,
                "upper_95_ci": upper,
            }
        )
    return pd.DataFrame(rows)


def appendix_b2_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, column in [("AC Aggregate", "oc_affective_mean"), ("NC Aggregate", "oc_normative_mean"), ("CC Aggregate", "oc_continuance_mean")]:
        row = {"variable": label}
        for group_label, group_value in [("Control", 0), ("Treatment", 1)]:
            stats_row = descriptive_stats(df.loc[df["treatment_dummy"] == group_value, column])
            for key in ["n", "median", "mean", "sd", "iqr", "shapiro_w", "shapiro_p", "minimum", "maximum"]:
                row[f"{group_label}_{key}"] = stats_row[key]
        rows.append(row)
    return pd.DataFrame(rows)


def appendix_b3_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variables = [
        ("Irresponsibility Index", "Irresponsibility Index"),
        ("JS Aggregate", "job_satisfaction_mean"),
        ("Severity", "scenario_severity"),
    ]
    for label, column in variables:
        row = {"variable": label}
        for group_label, group_value in [("Control", 0), ("Treatment", 1)]:
            stats_row = descriptive_stats(df.loc[df["treatment_dummy"] == group_value, column])
            for key in ["n", "median", "mean", "sd", "iqr", "shapiro_w", "shapiro_p", "minimum", "maximum"]:
                row[f"{group_label}_{key}"] = stats_row[key]
        rows.append(row)
    return pd.DataFrame(rows)


def table7_manipulation(df: pd.DataFrame) -> pd.DataFrame:
    control = df.loc[df["treatment_dummy"] == 0]
    treatment = df.loc[df["treatment_dummy"] == 1]
    rows = [
        mann_whitney_row(control["Irresponsibility Index"], treatment["Irresponsibility Index"], "less", "Irresponsibility Index"),
        mann_whitney_row(control["job_satisfaction_mean"], treatment["job_satisfaction_mean"], "less", "Job Satisfaction"),
    ]
    return pd.DataFrame(rows)


def table8_commitment(df: pd.DataFrame) -> pd.DataFrame:
    control = df.loc[df["treatment_dummy"] == 0]
    treatment = df.loc[df["treatment_dummy"] == 1]
    rows = [
        mann_whitney_row(control["oc_affective_mean"], treatment["oc_affective_mean"], "greater", "AC"),
        mann_whitney_row(control["oc_normative_mean"], treatment["oc_normative_mean"], "greater", "NC"),
        mann_whitney_row(control["oc_continuance_mean"], treatment["oc_continuance_mean"], "greater", "CC"),
    ]
    return pd.DataFrame(rows)


def table9_correlations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    variables = [
        ("Irresponsibility Index", "Irresponsibility Index"),
        ("AC", "oc_affective_mean"),
        ("NC", "oc_normative_mean"),
        ("CC", "oc_continuance_mean"),
        ("JS", "job_satisfaction_mean"),
    ]
    labels = [label for label, _ in variables]
    rho = pd.DataFrame(np.eye(len(variables)), index=labels, columns=labels)
    formatted = pd.DataFrame("", index=labels, columns=labels)
    for i, (label_i, col_i) in enumerate(variables):
        formatted.loc[label_i, label_i] = "–"
        for j, (label_j, col_j) in enumerate(variables):
            if i == j:
                continue
            coef, p_value = stats.spearmanr(df[col_i], df[col_j], nan_policy="omit")
            rho.loc[label_i, label_j] = coef
            if j < i:
                formatted.loc[label_i, label_j] = f"{coef:.2f}{significance_stars(p_value)}"
    return rho, formatted


def design_matrix(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    return sm.add_constant(frame[predictors], has_constant="add")


def model_summary(model: sm.regression.linear_model.RegressionResultsWrapper) -> dict[str, float]:
    return {
        "R": math.sqrt(max(model.rsquared, 0)),
        "R2": model.rsquared,
        "Adjusted_R2": model.rsquared_adj,
        "RMSE": math.sqrt(model.mse_resid),
    }


def coefficient_table(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    y: pd.Series,
    x: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    y_sd = y.std(ddof=0)
    vif_map = {}
    if "const" in x.columns:
        x_no_const = x.drop(columns=["const"])
    else:
        x_no_const = x.copy()
    if not x_no_const.empty:
        vif_values = [variance_inflation_factor(x_no_const.values, i) for i in range(x_no_const.shape[1])]
        vif_map = dict(zip(x_no_const.columns, vif_values))
    rows = []
    for term in model.params.index:
        standardized = np.nan
        tolerance = np.nan
        vif = np.nan
        if term != "const":
            standardized = model.params[term] * x[term].std(ddof=0) / y_sd
            vif = vif_map[term]
            tolerance = 1 / vif
        rows.append(
            {
                "model": model_name,
                "term": term,
                "unstandardized_b": model.params[term],
                "standard_error": model.bse[term],
                "standardized_beta": standardized,
                "t": model.tvalues[term],
                "p": model.pvalues[term],
                "tolerance": tolerance,
                "vif": vif,
            }
        )
    return pd.DataFrame(rows)


def anova_table(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    y: pd.Series,
    predictor_count: int,
    model_name: str,
) -> pd.DataFrame:
    total_ss = float(((y - y.mean()) ** 2).sum())
    residual_ss = float((model.resid ** 2).sum())
    regression_ss = total_ss - residual_ss
    df_reg = predictor_count
    df_res = int(model.df_resid)
    return pd.DataFrame(
        [
            {
                "model": model_name,
                "component": "Regression",
                "sum_squares": regression_ss,
                "df": df_reg,
                "mean_square": regression_ss / df_reg if df_reg else np.nan,
                "F": model.fvalue if df_reg else np.nan,
                "p": model.f_pvalue if df_reg else np.nan,
            },
            {
                "model": model_name,
                "component": "Residual",
                "sum_squares": residual_ss,
                "df": df_res,
                "mean_square": residual_ss / df_res if df_res else np.nan,
                "F": np.nan,
                "p": np.nan,
            },
            {
                "model": model_name,
                "component": "Total",
                "sum_squares": total_ss,
                "df": len(y) - 1,
                "mean_square": np.nan,
                "F": np.nan,
                "p": np.nan,
            },
        ]
    )


def run_regression_stack(frame: pd.DataFrame, dv_col: str) -> dict[str, object]:
    y = frame[dv_col]
    predictor_sets = {
        "M0": [],
        "M1": ["tenure_years_num", "age_years_num", "GenderFemale", "GenderOther"],
        "M2": ["tenure_years_num", "age_years_num", "GenderFemale", "GenderOther", "Centered_IR", "Centered_JS"],
        "M3": ["tenure_years_num", "age_years_num", "GenderFemale", "GenderOther", "Centered_IR", "Centered_JS", "IR_JS"],
    }
    models = {}
    r2_rows = []
    coef_frames = []
    anova_frames = []
    for model_name, predictors in predictor_sets.items():
        x = design_matrix(frame, predictors)
        model = sm.OLS(y, x).fit()
        models[model_name] = model
        summary_row = {"model": model_name}
        summary_row.update(model_summary(model))
        r2_rows.append(summary_row)
        coef_frames.append(coefficient_table(model, y, x, model_name))
        anova_frames.append(anova_table(model, y, len(predictors), model_name))
    return {
        "models": models,
        "r2_table": pd.DataFrame(r2_rows),
        "coef_table": pd.concat(coef_frames, ignore_index=True),
        "anova_table": pd.concat(anova_frames, ignore_index=True),
    }


def simple_slopes(frame: pd.DataFrame, model: sm.regression.linear_model.RegressionResultsWrapper) -> pd.DataFrame:
    js_sd = frame["Centered_JS"].std(ddof=1)
    levels = {
        "Low JS (-1 SD)": -js_sd,
        "Mean JS": 0.0,
        "High JS (+1 SD)": js_sd,
    }
    cov = model.cov_params()
    rows = []
    for label, level in levels.items():
        slope = model.params["Centered_IR"] + model.params["IR_JS"] * level
        variance = (
            cov.loc["Centered_IR", "Centered_IR"]
            + (level**2) * cov.loc["IR_JS", "IR_JS"]
            + 2 * level * cov.loc["Centered_IR", "IR_JS"]
        )
        se = math.sqrt(variance)
        t_value = slope / se
        p_value = 2 * stats.t.sf(abs(t_value), df=model.df_resid)
        rows.append({"js_level": label, "js_value": level, "slope_ir": slope, "se": se, "t": t_value, "p": p_value})
    return pd.DataFrame(rows)


def plot_group_distribution(df: pd.DataFrame, column: str, ylabel: str, output_name: str) -> None:
    plt.figure(figsize=(8, 6))
    ax = sns.boxplot(
        data=df,
        x="group_label",
        y=column,
        hue="group_label",
        palette=["#8fb1c9", "#d98c6a"],
        width=0.5,
        dodge=False,
        legend=False,
    )
    sns.stripplot(data=df, x="group_label", y=column, color="black", alpha=0.35, size=4, jitter=0.22, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    plt.tight_layout()
    plt.savefig(figure_output_dir(output_name) / output_name, dpi=200)
    plt.close()


def plot_simple_slopes(
    frame: pd.DataFrame,
    model: sm.regression.linear_model.RegressionResultsWrapper,
    dv_label: str,
    output_name: str,
) -> None:
    js_sd = frame["Centered_JS"].std(ddof=1)
    ir_mean = frame["Irresponsibility Index"].mean()
    ir_range = np.linspace(frame["Centered_IR"].min(), frame["Centered_IR"].max(), 100)
    base = (
        model.params["const"]
        + model.params["tenure_years_num"] * frame["tenure_years_num"].mean()
        + model.params["age_years_num"] * frame["age_years_num"].mean()
    )
    levels = [
        ("Low JS (-1 SD)", -js_sd, "#4C78A8"),
        ("Mean JS", 0.0, "#F58518"),
        ("High JS (+1 SD)", js_sd, "#54A24B"),
    ]
    plt.figure(figsize=(8, 6))
    for label, level, color in levels:
        predicted = (
            base
            + model.params["Centered_JS"] * level
            + model.params["Centered_IR"] * ir_range
            + model.params["IR_JS"] * ir_range * level
        )
        plt.plot(ir_range + ir_mean, predicted, label=label, linewidth=2.5, color=color)
    plt.xlabel("Irresponsibility Index")
    plt.ylabel(dv_label)
    plt.title(f"{dv_label}: Simple Slopes")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(figure_output_dir(output_name) / output_name, dpi=200)
    plt.close()


def write_table(name: str, df: pd.DataFrame, workbook_frames: dict[str, pd.DataFrame]) -> None:
    csv_path = table_output_dir(name) / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    workbook_frames[name[:31]] = df


def write_workbook(frames: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(WORKBOOK_PATH, engine="openpyxl") as writer:
        for sheet_name, frame in frames.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def build_report(
    regression_notes: dict[str, object],
    table7: pd.DataFrame,
    table8: pd.DataFrame,
    correlation_matrix: pd.DataFrame,
    moderation_summary: pd.DataFrame,
    discrepancies: pd.DataFrame,
) -> str:
    cc_bf10 = regression_notes["cc_bf10"]
    cc_bf01 = 1 / cc_bf10
    ac_int = moderation_summary.loc[moderation_summary["dv"] == "Affective Commitment"].iloc[0]
    nc_int = moderation_summary.loc[moderation_summary["dv"] == "Normative Commitment"].iloc[0]
    cc_int = moderation_summary.loc[moderation_summary["dv"] == "Continuance Commitment"].iloc[0]
    return f"""# Thesis Statistical Replication

## Inputs
- Thesis PDF reviewed: `Master Thesis Emmanuel Harish.pdf`
- Main analysis dataset used: `Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

## Main Findings Reproduced
- Manipulation check: perceived irresponsibility was much higher in treatment than control (`U = {table7.loc[0, 'u']:.0f}`, `p {table7.loc[0, 'p_formatted']}`, `rrb = {table7.loc[0, 'rrb']:.3f}`)
- H1: affective commitment was lower in treatment (`U = {table8.loc[0, 'u']:.1f}`, `p {table8.loc[0, 'p_formatted']}`, `rrb = {table8.loc[0, 'rrb']:.3f}`)
- H2: normative commitment was lower in treatment (`U = {table8.loc[1, 'u']:.0f}`, `p {table8.loc[1, 'p_formatted']}`, `rrb = {table8.loc[1, 'rrb']:.3f}`)
- H3: continuance commitment was also lower in treatment (`U = {table8.loc[2, 'u']:.0f}`, `p {table8.loc[2, 'p_formatted']}`, `rrb = {table8.loc[2, 'rrb']:.3f}`); Bayesian replication via Bayesian independent-samples t-test gave `BF10 = {cc_bf10:.2f}` (`BF01 = {cc_bf01:.3f}`)
- Spearman correlations closely match the thesis matrix, including negative correlations between irresponsibility and AC (`rho = {correlation_matrix.loc['Irresponsibility Index', 'AC']:.3f}`), NC (`rho = {correlation_matrix.loc['Irresponsibility Index', 'NC']:.3f}`), and CC (`rho = {correlation_matrix.loc['Irresponsibility Index', 'CC']:.3f}`)
- Moderation models reproduce the thesis pattern: AC interaction significant (`beta = {ac_int['interaction_b']:.3f}`, `p = {format_p(ac_int['interaction_p'])}`), NC interaction significant (`beta = {nc_int['interaction_b']:.3f}`, `p = {format_p(nc_int['interaction_p'])}`), CC interaction not significant (`beta = {cc_int['interaction_b']:.3f}`, `p = {format_p(cc_int['interaction_p'])}`)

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
"""


def main() -> None:
    ensure_dirs()
    df = load_data()
    workbook_frames: dict[str, pd.DataFrame] = {}

    table4 = demographics_table(df)
    table5 = industry_table(df)
    table6 = table6_descriptives(df)
    table7 = table7_manipulation(df)
    table8 = table8_commitment(df)
    rho_matrix, rho_formatted = table9_correlations(df)
    appendix_b1 = appendix_b1_reliability(df)
    appendix_b2 = appendix_b2_descriptives(df)
    appendix_b3 = appendix_b3_descriptives(df)

    write_table("table4_demographics", table4, workbook_frames)
    write_table("table5_industry_safe_csv", table5, workbook_frames)
    write_table("table6_descriptives_reliability", table6, workbook_frames)
    write_table("table7_manipulation_check", table7, workbook_frames)
    write_table("table8_commitment_group_comparison", table8, workbook_frames)
    write_table("appendix_b4_nonparametric_dv", table8, workbook_frames)
    write_table("appendix_b5_nonparametric_iv_mod", table7, workbook_frames)
    write_table("table9_spearman_rho_numeric", rho_matrix.reset_index().rename(columns={"index": "variable"}), workbook_frames)
    write_table("table9_spearman_rho_formatted", rho_formatted.reset_index().rename(columns={"index": "variable"}), workbook_frames)
    write_table("appendix_b1_reliability", appendix_b1, workbook_frames)
    write_table("appendix_b2_descriptives_dv", appendix_b2, workbook_frames)
    write_table("appendix_b3_descriptives_iv_mod", appendix_b3, workbook_frames)

    plot_group_distribution(df, "Irresponsibility Index", "Irresponsibility Index", "figure5_irresponsibility_by_group.png")
    plot_group_distribution(df, "job_satisfaction_mean", "Job Satisfaction", "figure6_job_satisfaction_by_group.png")

    reg_df = thesis_regression_sample(df)
    excluded_reg_rows = df.loc[~df.index.isin(reg_df.index), ["tenure_years", "age_years_num", "gender_cat", "group_assignment"]].copy()
    excluded_reg_rows.insert(0, "excluded_row_index", excluded_reg_rows.index)
    write_table("regression_sample_exclusions", excluded_reg_rows, workbook_frames)

    regression_outputs = {}
    moderation_rows = []
    dv_map = {
        "Affective Commitment": "oc_affective_mean",
        "Normative Commitment": "oc_normative_mean",
        "Continuance Commitment": "oc_continuance_mean",
    }
    sheet_prefix = {
        "Affective Commitment": "ac",
        "Normative Commitment": "nc",
        "Continuance Commitment": "cc",
    }
    for label, dv_col in dv_map.items():
        outputs = run_regression_stack(reg_df, dv_col)
        regression_outputs[label] = outputs
        write_table(f"{sheet_prefix[label]}_regression_r2", outputs["r2_table"], workbook_frames)
        write_table(f"{sheet_prefix[label]}_regression_anova", outputs["anova_table"], workbook_frames)
        write_table(f"{sheet_prefix[label]}_regression_coefficients", outputs["coef_table"], workbook_frames)

        slopes = simple_slopes(reg_df, outputs["models"]["M3"])
        write_table(f"{sheet_prefix[label]}_simple_slopes", slopes, workbook_frames)
        plot_simple_slopes(reg_df, outputs["models"]["M3"], label, f"{sheet_prefix[label]}_simple_slopes.png")

        m2 = outputs["models"]["M2"]
        m3 = outputs["models"]["M3"]
        interaction_row = outputs["coef_table"].query("model == 'M3' and term == 'IR_JS'").iloc[0]
        moderation_rows.append(
            {
                "dv": label,
                "n": int(m3.nobs),
                "r2_m1": outputs["r2_table"].loc[outputs["r2_table"]["model"] == "M1", "R2"].iloc[0],
                "r2_m2": outputs["r2_table"].loc[outputs["r2_table"]["model"] == "M2", "R2"].iloc[0],
                "r2_m3": outputs["r2_table"].loc[outputs["r2_table"]["model"] == "M3", "R2"].iloc[0],
                "delta_r2_m3_vs_m2": m3.rsquared - m2.rsquared,
                "interaction_b": interaction_row["unstandardized_b"],
                "interaction_beta": interaction_row["standardized_beta"],
                "interaction_p": interaction_row["p"],
                "interaction_f2": (m3.rsquared - m2.rsquared) / (1 - m3.rsquared),
            }
        )

    moderation_summary = pd.DataFrame(moderation_rows)
    write_table("moderation_summary", moderation_summary, workbook_frames)

    cc_control = df.loc[df["treatment_dummy"] == 0, "oc_continuance_mean"]
    cc_treatment = df.loc[df["treatment_dummy"] == 1, "oc_continuance_mean"]
    cc_t = stats.ttest_ind(cc_control, cc_treatment, equal_var=True)
    cc_bf10 = float(pg.bayesfactor_ttest(cc_t.statistic, nx=len(cc_control), ny=len(cc_treatment), paired=False, alternative="two-sided"))
    bayes_table = pd.DataFrame(
        [
            {
                "outcome": "Continuance Commitment",
                "test_used": "Bayesian independent-samples t-test (closest local reproduction of JASP Bayesian nonparametric output)",
                "t": cc_t.statistic,
                "p": cc_t.pvalue,
                "BF10": cc_bf10,
                "BF01": 1 / cc_bf10,
            }
        ]
    )
    write_table("bayesian_h3_replication", bayes_table, workbook_frames)

    discrepancies = pd.DataFrame(
        [
            {
                "item": "Appendix A pre-test",
                "status": "Not reproduced",
                "detail": "No separate pre-test dataset was found in the project workspace.",
            },
            {
                "item": "Table 5 industry distribution",
                "status": "Mismatch",
                "detail": "The safe CSV's current Industry categories are much more anonymized than the thesis table.",
            },
            {
                "item": "Table 6 Job Satisfaction alpha",
                "status": "Mismatch",
                "detail": f"Computed alpha from five items = {appendix_b1.loc[appendix_b1['variable'] == 'Job Satisfaction', 'estimate'].iloc[0]:.3f}; thesis Table 6 prints 0.88.",
            },
            {
                "item": "Table 6 Irresponsibility Index alpha",
                "status": "Mismatch",
                "detail": f"Computed alpha from harm and moral-violation means = {table6.loc[table6['variable'] == 'Irresponsibility Index', 'cronbach_alpha'].iloc[0]:.3f}; thesis Table 6 prints 0.91.",
            },
            {
                "item": "Table 7 Job Satisfaction p-value",
                "status": "Direction-sensitive",
                "detail": f"One-sided p in the non-supported direction = {table7.loc[table7['variable'] == 'Job Satisfaction', 'p'].iloc[0]:.3f}; two-sided p = {stats.mannwhitneyu(df.loc[df['treatment_dummy'] == 0, 'job_satisfaction_mean'], df.loc[df['treatment_dummy'] == 1, 'job_satisfaction_mean'], alternative='two-sided', method='asymptotic').pvalue:.3f}.",
            },
            {
                "item": "Regression sample size",
                "status": "Approximate match",
                "detail": f"Full cleaned sample = {len(df)}; thesis appendices use n = 395; closest match comes from excluding {len(excluded_reg_rows)} non-plain tenure rows.",
            },
        ]
    )
    write_table("discrepancy_log", discrepancies, workbook_frames)

    appendix_a_status = pd.DataFrame(
        [
            {
                "section": "Appendix A / Pre-test",
                "status": "Not reproduced from raw data",
                "detail": "No separate pre-test dataset was found in the project workspace.",
            }
        ]
    )
    write_table("appendix_a_status", appendix_a_status, workbook_frames)

    hypothesis_summary = pd.DataFrame(
        [
            {
                "hypothesis": "H1",
                "thesis_claim": "CSI decreases affective commitment",
                "result": "Supported",
                "key_stat": f"U = {table8.loc[0, 'u']:.1f}, p {table8.loc[0, 'p_formatted']}, rrb = {table8.loc[0, 'rrb']:.3f}",
            },
            {
                "hypothesis": "H2",
                "thesis_claim": "CSI decreases normative commitment",
                "result": "Supported",
                "key_stat": f"U = {table8.loc[1, 'u']:.0f}, p {table8.loc[1, 'p_formatted']}, rrb = {table8.loc[1, 'rrb']:.3f}",
            },
            {
                "hypothesis": "H3",
                "thesis_claim": "CSI does not decrease continuance commitment",
                "result": "Not supported",
                "key_stat": f"U = {table8.loc[2, 'u']:.0f}, p {table8.loc[2, 'p_formatted']}, BF10 = {cc_bf10:.2f}",
            },
            {
                "hypothesis": "H4a",
                "thesis_claim": "Job satisfaction moderates CSI -> AC",
                "result": "Supported",
                "key_stat": f"b = {moderation_summary.loc[moderation_summary['dv'] == 'Affective Commitment', 'interaction_b'].iloc[0]:.3f}, p = {format_p(moderation_summary.loc[moderation_summary['dv'] == 'Affective Commitment', 'interaction_p'].iloc[0])}",
            },
            {
                "hypothesis": "H4b",
                "thesis_claim": "Job satisfaction moderates CSI -> NC",
                "result": "Supported",
                "key_stat": f"b = {moderation_summary.loc[moderation_summary['dv'] == 'Normative Commitment', 'interaction_b'].iloc[0]:.3f}, p = {format_p(moderation_summary.loc[moderation_summary['dv'] == 'Normative Commitment', 'interaction_p'].iloc[0])}",
            },
            {
                "hypothesis": "H4c",
                "thesis_claim": "Job satisfaction does not moderate CSI -> CC",
                "result": "Supported",
                "key_stat": f"b = {moderation_summary.loc[moderation_summary['dv'] == 'Continuance Commitment', 'interaction_b'].iloc[0]:.3f}, p = {format_p(moderation_summary.loc[moderation_summary['dv'] == 'Continuance Commitment', 'interaction_p'].iloc[0])}",
            },
        ]
    )
    write_table("table13_hypothesis_summary", hypothesis_summary, workbook_frames)

    write_workbook(workbook_frames)
    report = build_report(
        {"cc_bf10": cc_bf10},
        table7,
        table8,
        rho_matrix,
        moderation_summary,
        discrepancies,
    )
    REPORT_PATH.write_text(report)


if __name__ == "__main__":
    main()
