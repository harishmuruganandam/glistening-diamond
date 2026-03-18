from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.anova import anova_lm


DEFAULT_CSV_NAME = "Main Test Cleaned Data - Step 6 Dashboard Safe.csv"


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_csv = script_dir.parent / "02_Cleaned_Data" / DEFAULT_CSV_NAME
    return argparse.ArgumentParser(
        description="Generate thesis visualizations and summary CSVs from the dashboard-safe dataset."
    ).parse_args()


def resolve_paths() -> tuple[Path, Path, Path, Path]:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    csv_path = project_root / "02_Cleaned_Data" / DEFAULT_CSV_NAME
    analysis_dir = script_dir / "03_Analysis_Outputs"
    visuals_dir = script_dir / "05_Visualizations"
    return project_root, csv_path, analysis_dir, visuals_dir


def cronbach_alpha(items_df: pd.DataFrame) -> float:
    complete = items_df.dropna()
    if complete.shape[0] < 2 or complete.shape[1] < 2:
        return np.nan
    item_vars = complete.var(axis=0, ddof=1)
    total_var = complete.sum(axis=1).var(ddof=1)
    if pd.isna(total_var) or total_var == 0:
        return np.nan
    k = complete.shape[1]
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def add_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["treatment_dummy"] = (out["group_assignment"] == "CSI_Treatment").astype(int)
    out["group_label"] = out["group_assignment"].map(
        {"Compliant_Control": "Control", "CSI_Treatment": "Treatment"}
    ).fillna(out["group_assignment"])

    for column in [
        "job_satisfaction_mean",
        "csi_harm_mean",
        "csi_moral_violation_mean",
        "oc_affective_mean",
        "oc_normative_mean",
        "oc_continuance_mean",
        "age_years",
        "tenure_years",
    ]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    for index in range(1, 9):
        scenario = f"csi_scenario_item_{index}"
        compliant = f"csi_compliant_item_{index}"
        if scenario in out.columns and compliant in out.columns:
            out[f"csi_item_{index}"] = pd.to_numeric(out[scenario], errors="coerce").combine_first(
                pd.to_numeric(out[compliant], errors="coerce")
            )

    for index in range(1, 5):
        for stem in ["oc_affective", "oc_normative", "oc_continuance"]:
            scenario = f"{stem}_scenario_{index}"
            compliant = f"{stem}_compliant_{index}"
            if scenario in out.columns and compliant in out.columns:
                out[f"{stem}_item_{index}"] = pd.to_numeric(
                    out[scenario], errors="coerce"
                ).combine_first(pd.to_numeric(out[compliant], errors="coerce"))

    out["job_sat_centered"] = out["job_satisfaction_mean"] - out["job_satisfaction_mean"].mean()
    out["treat_x_jobsat"] = out["treatment_dummy"] * out["job_sat_centered"]
    out["age_years_num"] = pd.to_numeric(out["age_years"], errors="coerce")
    out["tenure_years_num"] = pd.to_numeric(out["tenure_years"], errors="coerce")
    out["gender_cat"] = out["gender"].replace("", np.nan).astype("object")

    return out


def build_measure_summary(df: pd.DataFrame) -> pd.DataFrame:
    measures = [
        ("job_satisfaction_mean", "Job Satisfaction"),
        ("csi_harm_mean", "CSI Harm"),
        ("csi_moral_violation_mean", "CSI Moral Violation"),
        ("oc_affective_mean", "OC Affective"),
        ("oc_normative_mean", "OC Normative"),
        ("oc_continuance_mean", "OC Continuance"),
    ]

    rows: list[dict[str, float | str | int]] = []
    for column, label in measures:
        subset = df[["group_label", column]].dropna()
        for group, group_df in subset.groupby("group_label"):
            count = len(group_df)
            mean = group_df[column].mean()
            std = group_df[column].std(ddof=1)
            se = std / np.sqrt(count) if count > 1 else np.nan
            rows.append(
                {
                    "Measure": label,
                    "Group": group,
                    "N": count,
                    "Mean": mean,
                    "SE": se,
                }
            )
    return pd.DataFrame(rows)


def build_mann_whitney_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    specs = [
        ("H1", "oc_affective_mean"),
        ("H2", "oc_normative_mean"),
        ("H3", "oc_continuance_mean"),
    ]

    for hypothesis, dv in specs:
        treatment = df.loc[df["group_assignment"] == "CSI_Treatment", dv].dropna()
        control = df.loc[df["group_assignment"] == "Compliant_Control", dv].dropna()
        test = mannwhitneyu(treatment, control, alternative="less")
        n_t = len(treatment)
        n_c = len(control)
        u_val = float(test.statistic)
        rank_biserial = (2.0 * u_val) / (n_t * n_c) - 1.0

        rows.append(
            {
                "Hypothesis": hypothesis,
                "DV": dv,
                "N_treatment": n_t,
                "N_control": n_c,
                "Mean_treatment": float(treatment.mean()),
                "Mean_control": float(control.mean()),
                "MannWhitney_U": u_val,
                "p_one_tailed_treat_less_control": float(test.pvalue),
                "RankBiserialCorrelation": rank_biserial,
            }
        )

    return pd.DataFrame(rows)


def build_hierarchical_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    specs = [
        ("H4a", "oc_affective_mean"),
        ("H4b", "oc_normative_mean"),
        ("H4c", "oc_continuance_mean"),
    ]

    for hypothesis, dv in specs:
        model_df = df[
            [
                dv,
                "treatment_dummy",
                "job_sat_centered",
                "age_years_num",
                "tenure_years_num",
                "gender_cat",
            ]
        ].dropna()

        model_1 = smf.ols(
            f"{dv} ~ age_years_num + tenure_years_num + C(gender_cat)", data=model_df
        ).fit()
        model_2 = smf.ols(
            f"{dv} ~ age_years_num + tenure_years_num + C(gender_cat) + treatment_dummy + job_sat_centered",
            data=model_df,
        ).fit()
        model_3 = smf.ols(
            f"{dv} ~ age_years_num + tenure_years_num + C(gender_cat) + treatment_dummy + job_sat_centered + treatment_dummy:job_sat_centered",
            data=model_df,
        ).fit()

        change_12 = anova_lm(model_1, model_2)
        change_23 = anova_lm(model_2, model_3)

        rows.append(
            {
                "Hypothesis": hypothesis,
                "DV": dv,
                "N_used": len(model_df),
                "R2_M1_controls": float(model_1.rsquared),
                "R2_M2_add_main_effects": float(model_2.rsquared),
                "R2_M3_add_interaction": float(model_3.rsquared),
                "DeltaR2_M2_vs_M1": float(model_2.rsquared - model_1.rsquared),
                "DeltaR2_M3_vs_M2": float(model_3.rsquared - model_2.rsquared),
                "Fchange_p_M2_vs_M1": float(change_12["Pr(>F)"].iloc[1]),
                "Fchange_p_M3_vs_M2": float(change_23["Pr(>F)"].iloc[1]),
                "Interaction_beta_M3": float(model_3.params["treatment_dummy:job_sat_centered"]),
                "Interaction_p_M3": float(model_3.pvalues["treatment_dummy:job_sat_centered"]),
            }
        )

    return pd.DataFrame(rows)


def build_reliability_summary(df: pd.DataFrame) -> pd.DataFrame:
    item_sets = {
        "Job Satisfaction": [
            "job_sat_overall",
            "job_sat_worthwhile",
            "job_sat_choose_again",
            "job_sat_recommend_to_friend",
            "job_sat_prefer_this_job",
        ],
        "CSI Harm": [f"csi_item_{index}" for index in range(1, 5)],
        "CSI Moral Violation": [f"csi_item_{index}" for index in range(5, 9)],
        "OC Affective": [f"oc_affective_item_{index}" for index in range(1, 5)],
        "OC Normative": [f"oc_normative_item_{index}" for index in range(1, 5)],
        "OC Continuance": [f"oc_continuance_item_{index}" for index in range(1, 5)],
    }

    rows: list[dict[str, float | str]] = []
    for group, group_df in df.groupby("group_label"):
        for measure, columns in item_sets.items():
            numeric = group_df[columns].apply(pd.to_numeric, errors="coerce")
            rows.append(
                {
                    "Group": group,
                    "Measure": measure,
                    "Alpha": cronbach_alpha(numeric),
                }
            )
    return pd.DataFrame(rows)


def save_group_means_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    measure_order = [
        "Job Satisfaction",
        "CSI Harm",
        "CSI Moral Violation",
        "OC Affective",
        "OC Normative",
        "OC Continuance",
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=summary_df, x="Measure", y="Mean", hue="Group", order=measure_order, ax=ax)

    for _, row in summary_df.iterrows():
        x_position = measure_order.index(row["Measure"])
        offset = -0.2 if row["Group"] == "Control" else 0.2
        ci = 1.96 * row["SE"] if pd.notna(row["SE"]) else 0
        ax.errorbar(x_position + offset, row["Mean"], yerr=ci, fmt="none", c="black", capsize=2, lw=0.8)

    ax.set_title("Group Means with 95% CI")
    ax.set_ylabel("Mean (1-7)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_violin_plots(df: pd.DataFrame, visuals_dir: Path) -> None:
    specs = [
        ("oc_affective_mean", "H1: OC Affective by Group"),
        ("oc_normative_mean", "H2: OC Normative by Group"),
        ("oc_continuance_mean", "H3: OC Continuance by Group"),
    ]

    for dv, title in specs:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.violinplot(data=df, x="group_label", y=dv, inner="box", cut=0, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Score (1-7)")
        fig.tight_layout()
        fig.savefig(visuals_dir / f"02_{dv}_violin.png", dpi=300)
        plt.close(fig)


def save_mann_whitney_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=summary_df, x="Hypothesis", y="RankBiserialCorrelation", color="#4C78A8", ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("H1-H3 Mann-Whitney Effect Sizes")
    ax.set_ylabel("Rank-Biserial Correlation")

    for index, row in summary_df.iterrows():
        y_offset = 0.02 if row["RankBiserialCorrelation"] >= 0 else -0.04
        ax.text(
            index,
            row["RankBiserialCorrelation"] + y_offset,
            f"p={row['p_one_tailed_treat_less_control']:.4f}",
            ha="center",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_delta_r2_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    x_values = np.arange(len(summary_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x_values - width / 2, summary_df["DeltaR2_M2_vs_M1"], width=width, label="DeltaR2 M2 vs M1")
    ax.bar(x_values + width / 2, summary_df["DeltaR2_M3_vs_M2"], width=width, label="DeltaR2 M3 vs M2")
    ax.set_xticks(x_values)
    ax.set_xticklabels(summary_df["Hypothesis"])
    ax.set_ylabel("Delta R²")
    ax.set_title("Hierarchical Regression Incremental Variance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_interaction_plots(df: pd.DataFrame, visuals_dir: Path) -> None:
    specs = [
        ("oc_affective_mean", "H4a Interaction: CSI x Job Satisfaction", "05_h4a_interaction.png"),
        ("oc_normative_mean", "H4b Interaction: CSI x Job Satisfaction", "06_h4b_interaction.png"),
        ("oc_continuance_mean", "H4c Interaction: CSI x Job Satisfaction", "07_h4c_interaction.png"),
    ]

    for dv, title, filename in specs:
        model_df = df[
            [
                dv,
                "treatment_dummy",
                "job_sat_centered",
                "age_years_num",
                "tenure_years_num",
                "gender_cat",
            ]
        ].dropna()

        model = smf.ols(
            f"{dv} ~ age_years_num + tenure_years_num + C(gender_cat) + treatment_dummy + job_sat_centered + treatment_dummy:job_sat_centered",
            data=model_df,
        ).fit()

        x_values = np.linspace(
            model_df["job_sat_centered"].quantile(0.05),
            model_df["job_sat_centered"].quantile(0.95),
            60,
        )

        reference_gender = model_df["gender_cat"].mode().iloc[0]
        reference_age = model_df["age_years_num"].mean()
        reference_tenure = model_df["tenure_years_num"].mean()

        prediction_frames = []
        for treatment in [0, 1]:
            frame = pd.DataFrame(
                {
                    "job_sat_centered": x_values,
                    "treatment_dummy": treatment,
                    "age_years_num": reference_age,
                    "tenure_years_num": reference_tenure,
                    "gender_cat": reference_gender,
                }
            )
            frame["predicted_score"] = model.predict(frame)
            frame["Group"] = "Treatment" if treatment == 1 else "Control"
            prediction_frames.append(frame)

        predictions = pd.concat(prediction_frames, ignore_index=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.lineplot(data=predictions, x="job_sat_centered", y="predicted_score", hue="Group", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Job Satisfaction (Mean-Centered)")
        ax.set_ylabel("Predicted score")
        fig.tight_layout()
        fig.savefig(visuals_dir / filename, dpi=300)
        plt.close(fig)


def save_reliability_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=summary_df, x="Measure", y="Alpha", hue="Group", ax=ax)
    ax.axhline(0.7, ls="--", lw=1, color="black")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_title("Scale Reliability by Group")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def write_visualization_index(visuals_dir: Path) -> None:
    lines = [
        "# Visualization Index",
        "",
        "1. 01_group_means_ci.png - Group means with 95% confidence intervals",
        "2. 02_oc_affective_mean_violin.png - Affective commitment by group",
        "3. 02_oc_normative_mean_violin.png - Normative commitment by group",
        "4. 02_oc_continuance_mean_violin.png - Continuance commitment by group",
        "5. 03_mannwhitney_effectsizes.png - Mann-Whitney effect sizes for H1-H3",
        "6. 04_hierarchical_delta_r2.png - Incremental variance from hierarchical models",
        "7. 05_h4a_interaction.png - H4a interaction plot",
        "8. 06_h4b_interaction.png - H4b interaction plot",
        "9. 07_h4c_interaction.png - H4c interaction plot",
        "10. 08_reliability_alpha_by_group.png - Cronbach alpha by group",
    ]
    (visuals_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _, csv_path, analysis_dir, visuals_dir = resolve_paths()
    if not csv_path.exists():
        raise FileNotFoundError(f"Dashboard-safe CSV not found at {csv_path}")

    descriptive_dir = analysis_dir / "01_Descriptive_Stats"
    hypothesis_dir = analysis_dir / "02_Hypothesis_Tests"
    descriptive_dir.mkdir(parents=True, exist_ok=True)
    hypothesis_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300

    df = add_analysis_columns(pd.read_csv(csv_path))

    measure_summary = build_measure_summary(df)
    mann_summary = build_mann_whitney_summary(df)
    hierarchical_summary = build_hierarchical_summary(df)
    reliability_summary = build_reliability_summary(df)

    measure_summary.to_csv(descriptive_dir / "visualization_measure_summary.csv", index=False)
    reliability_summary.to_csv(descriptive_dir / "visualization_reliability_summary.csv", index=False)
    mann_summary.to_csv(hypothesis_dir / "visualization_mann_whitney_summary.csv", index=False)
    hierarchical_summary.to_csv(hypothesis_dir / "visualization_hierarchical_summary.csv", index=False)

    save_group_means_plot(measure_summary, visuals_dir / "01_group_means_ci.png")
    save_violin_plots(df, visuals_dir)
    save_mann_whitney_plot(mann_summary, visuals_dir / "03_mannwhitney_effectsizes.png")
    save_delta_r2_plot(hierarchical_summary, visuals_dir / "04_hierarchical_delta_r2.png")
    save_interaction_plots(df, visuals_dir)
    save_reliability_plot(reliability_summary, visuals_dir / "08_reliability_alpha_by_group.png")
    write_visualization_index(visuals_dir)

    print(f"CSV source: {csv_path}")
    print(f"Analysis outputs: {analysis_dir}")
    print(f"Visualizations: {visuals_dir}")


if __name__ == "__main__":
    main()
