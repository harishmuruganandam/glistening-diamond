from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from dashboard_data import (
    ALL_COUNTRIES_LABEL,
    SOURCE_DATA_PATH,
    build_country_bubble_map,
    build_country_counts,
    build_descriptive_statistics,
    build_group_sample_counts,
    build_h4a_simple_slopes_plot,
    build_h4b_simple_slopes_plot,
    build_h4c_simple_slopes_plot,
    build_h1_box_plot,
    build_h1_dataset,
    build_h1_dot_plot,
    build_h1_group_summary,
    build_h1_raincloud_plot,
    build_h2_box_plot,
    build_h2_dataset,
    build_h2_dot_plot,
    build_h2_group_summary,
    build_h2_raincloud_plot,
    build_h3_box_plot,
    build_h3_dataset,
    build_h3_dot_plot,
    build_h3_group_summary,
    build_h3_raincloud_plot,
    build_h4a_regression_dataset,
    build_h4b_regression_dataset,
    build_h4c_regression_dataset,
    build_industry_bubble_field,
    build_industry_counts,
    ensure_dashboard_source_dataset,
    filter_by_country,
    get_country_options,
    load_dashboard_data,
    run_h4a_hierarchical_regression,
    run_h4b_hierarchical_regression,
    run_h4c_hierarchical_regression,
    run_h1_mann_whitney_test,
    run_h2_mann_whitney_test,
    run_h3_bayesian_ttest,
    run_h3_mann_whitney_test,
)


st.set_page_config(
    page_title="CSI Commitment Dashboard",
    page_icon="",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_dashboard_data():
    return load_dashboard_data()


@st.cache_data(show_spinner=False)
def get_dashboard_source_preview():
    return ensure_dashboard_source_dataset()


def build_numeric_column_config(df) -> dict[str, st.column_config.Column]:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    return {
        column: st.column_config.NumberColumn(format="%.3f")
        for column in numeric_columns
    }


def format_p_value(value: object) -> str:
    if pd.isna(value):
        return ""
    numeric_value = float(value)
    if numeric_value < 0.001:
        return "<0.001"
    return f"{numeric_value:.3f}"


def build_significance_styler(
    df: pd.DataFrame,
    *,
    p_column: str,
    bold_columns: list[str] | None = None,
):
    if bold_columns is None:
        bold_columns = [column for column in df.columns if column != p_column]

    def style_significant_rows(row: pd.Series) -> list[str]:
        is_significant = pd.notna(row[p_column]) and float(row[p_column]) < 0.05
        return [
            "font-weight: 700" if is_significant and column in bold_columns else ""
            for column in df.columns
        ]

    formatters: dict[str, object] = {}
    for column in df.columns:
        if column == p_column:
            formatters[column] = format_p_value
        elif pd.api.types.is_numeric_dtype(df[column]):
            formatters[column] = "{:.3f}"

    return (
        df.style
        .apply(style_significant_rows, axis=1)
        .format(formatters, na_rep="")
        .hide(axis="index")
    )


def build_moderation_equation_text(
    m3_coefficient_table: pd.DataFrame,
    *,
    outcome_label: str,
) -> str:
    intercept_row = m3_coefficient_table.loc[
        m3_coefficient_table["Predictor"] == "Intercept"
    ]
    intercept = 0.0 if intercept_row.empty else float(intercept_row.iloc[0]["B"])

    terms: list[str] = [f"{outcome_label} = {intercept:.3f}"]
    for _, row in m3_coefficient_table.iterrows():
        predictor = row["Predictor"]
        if predictor == "Intercept":
            continue

        coefficient = float(row["B"])
        sign = "+" if coefficient >= 0 else "-"
        terms.append(f" {sign} {abs(coefficient):.3f}({predictor})")

    terms.append(" + e")
    return "".join(terms)


def get_moderation_interaction_row(
    m3_coefficient_table: pd.DataFrame,
) -> pd.Series | None:
    interaction_rows = m3_coefficient_table.loc[
        m3_coefficient_table["Predictor"]
        == "Job Satisfaction x Irresponsibility Index Interaction"
    ]
    if interaction_rows.empty:
        return None
    return interaction_rows.iloc[0]


def build_hypothesis_summary_styler(df: pd.DataFrame):
    def style_decision_column(row: pd.Series) -> list[str]:
        styles = [""] * len(row)
        decision_index = row.index.get_loc("Decision")
        decision = row["Decision"]
        if decision == "Supported":
            styles[decision_index] = (
                "background-color: rgba(18, 116, 117, 0.16);"
                " color: #fdfbf5; font-weight: 700;"
            )
        elif decision == "Not Supported":
            styles[decision_index] = (
                "background-color: rgba(221, 107, 32, 0.16);"
                " color: #fdfbf5; font-weight: 700;"
            )
        else:
            styles[decision_index] = (
                "background-color: rgba(141, 110, 99, 0.16);"
                " color: #fdfbf5; font-weight: 700;"
            )
        return styles

    return df.style.apply(style_decision_column, axis=1).hide(axis="index")


def build_directional_hypothesis_summary_row(
    *,
    filtered_df,
    hypothesis_code: str,
    claim: str,
    dataset_builder,
    test_runner,
    support_mode: str,
) -> dict[str, str]:
    hypothesis_df = dataset_builder(filtered_df)
    result = test_runner(hypothesis_df)
    if result is None:
        return {
            "Hypothesis": hypothesis_code,
            "Claim": claim,
            "Decision": "Unavailable",
            "Evidence": "Insufficient filtered data for both groups.",
        }

    if support_mode == "decrease":
        supported = bool(result["supports_hypothesis"])
    else:
        supported = not bool(result["supports_hypothesis"])

    return {
        "Hypothesis": hypothesis_code,
        "Claim": claim,
        "Decision": "Supported" if supported else "Not Supported",
        "Evidence": (
            f"U = {result['jasp_u_statistic']:.3f}; "
            f"p = {format_p_value(result['p_value'])}; "
            f"Median diff = {result['median_difference']:.3f}"
        ),
    }


def build_moderation_hypothesis_summary_row(
    *,
    filtered_df,
    hypothesis_code: str,
    claim: str,
    regression_runner,
    support_mode: str,
) -> dict[str, str]:
    regression_result = regression_runner(filtered_df)
    if regression_result is None:
        return {
            "Hypothesis": hypothesis_code,
            "Claim": claim,
            "Decision": "Unavailable",
            "Evidence": "Insufficient filtered data for hierarchical regression.",
        }

    interaction_row = get_moderation_interaction_row(
        regression_result["m3_coefficient_table"]
    )
    if interaction_row is None:
        return {
            "Hypothesis": hypothesis_code,
            "Claim": claim,
            "Decision": "Unavailable",
            "Evidence": "Interaction term could not be estimated in M3.",
        }

    interaction_p = float(interaction_row["p"])
    if support_mode == "interaction_significant":
        supported = interaction_p < 0.05
    else:
        supported = interaction_p >= 0.05

    m3_r_squared = float(
        regression_result["model_summary"]
        .loc[lambda table: table["Model"] == "M3", "R Squared"]
        .iloc[0]
    )
    return {
        "Hypothesis": hypothesis_code,
        "Claim": claim,
        "Decision": "Supported" if supported else "Not Supported",
        "Evidence": (
            f"Interaction B = {float(interaction_row['B']):.3f}; "
            f"p = {format_p_value(interaction_p)}; "
            f"M3 R² = {m3_r_squared:.3f}"
        ),
    }


def render_model_summary_tab(
    *,
    tab,
    filtered_df,
    selected_country: str,
    selection_label: str,
) -> None:
    with tab:
        st.subheader("Model Summary")
        st.write(
            "A compact overview of the thesis model and the current hypothesis decisions under the active dashboard filter."
        )

        filter_info_col, filter_close_col = st.columns([5, 1.2])
        with filter_info_col:
            st.info(
                f"Country filter carried into Model Summary: {selection_label}"
                if selected_country != ALL_COUNTRIES_LABEL
                else "Country filter carried into Model Summary: None. Showing the overall dataset."
            )
        with filter_close_col:
            st.button(
                "Close Filter",
                key="close_filter_model_summary",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )

        summary_rows = [
            build_directional_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H1",
                claim="CSI decreases affective commitment.",
                dataset_builder=build_h1_dataset,
                test_runner=run_h1_mann_whitney_test,
                support_mode="decrease",
            ),
            build_directional_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H2",
                claim="CSI decreases normative commitment.",
                dataset_builder=build_h2_dataset,
                test_runner=run_h2_mann_whitney_test,
                support_mode="decrease",
            ),
            build_directional_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H3",
                claim="CSI does not decrease continuance commitment.",
                dataset_builder=build_h3_dataset,
                test_runner=run_h3_mann_whitney_test,
                support_mode="no_decrease",
            ),
            build_moderation_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H4A",
                claim="Job satisfaction moderates CSI → affective commitment.",
                regression_runner=run_h4a_hierarchical_regression,
                support_mode="interaction_significant",
            ),
            build_moderation_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H4B",
                claim="Job satisfaction moderates CSI → normative commitment.",
                regression_runner=run_h4b_hierarchical_regression,
                support_mode="interaction_significant",
            ),
            build_moderation_hypothesis_summary_row(
                filtered_df=filtered_df,
                hypothesis_code="H4C",
                claim="Job satisfaction does not moderate CSI → continuance commitment.",
                regression_runner=run_h4c_hierarchical_regression,
                support_mode="interaction_not_significant",
            ),
        ]
        summary_df = pd.DataFrame.from_records(summary_rows)

        supported_count = int((summary_df["Decision"] == "Supported").sum())
        not_supported_count = int((summary_df["Decision"] == "Not Supported").sum())
        unavailable_count = int((summary_df["Decision"] == "Unavailable").sum())

        metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
        metric_col_1.metric("Supported", supported_count)
        metric_col_2.metric("Not Supported", not_supported_count)
        metric_col_3.metric("Unavailable", unavailable_count)

        st.markdown("### Hypothesis Status")
        st.dataframe(
            build_hypothesis_summary_styler(summary_df),
            width="stretch",
        )


def clear_country_filter() -> None:
    st.session_state.selected_country = ALL_COUNTRIES_LABEL
    st.session_state.country_tab_quick_pick = ALL_COUNTRIES_LABEL


def extract_selected_country(selection_event) -> str | None:
    if selection_event is None:
        return None

    if isinstance(selection_event, dict):
        points = selection_event.get("selection", {}).get("points") or selection_event.get("points")
    else:
        selection = getattr(selection_event, "selection", None)
        points = getattr(selection, "points", None) if selection is not None else None
        if points is None and isinstance(selection, dict):
            points = selection.get("points")

    if not points:
        return None

    first_point = points[0]
    customdata = first_point.get("customdata") if isinstance(first_point, dict) else getattr(first_point, "customdata", None)
    if isinstance(customdata, (list, tuple)) and customdata:
        return customdata[0]

    text_value = first_point.get("text") if isinstance(first_point, dict) else getattr(first_point, "text", None)
    return text_value


def apply_country_selection(selected_country: str) -> None:
    if selected_country and selected_country != st.session_state.selected_country:
        st.session_state.selected_country = selected_country
        st.session_state.country_tab_quick_pick = selected_country
        st.rerun()


def apply_country_chart_selection() -> None:
    chart_state = st.session_state.get("country_bubbles")
    selected_country = extract_selected_country(chart_state)
    current_country = st.session_state.selected_country

    if selected_country is None:
        if current_country != ALL_COUNTRIES_LABEL:
            clear_country_filter()
        return

    if selected_country == current_country:
        clear_country_filter()
        return

    st.session_state.selected_country = selected_country
    st.session_state.country_tab_quick_pick = selected_country


def apply_quick_country_selection() -> None:
    selected_country = st.session_state.country_tab_quick_pick
    if selected_country != st.session_state.selected_country:
        st.session_state.selected_country = selected_country
        st.rerun()


def render_hypothesis_tab(
    *,
    tab,
    hypothesis_code: str,
    hypothesis_text: str,
    hypothesis_mode: str,
    outcome_column: str,
    outcome_label: str,
    filtered_df,
    selected_country: str,
    selection_label: str,
    dataset_builder,
    summary_builder,
    test_runner,
    box_plot_builder,
    dot_plot_builder,
    raincloud_plot_builder,
) -> None:
    with tab:
        st.subheader(hypothesis_code)
        st.write(hypothesis_text)
        if hypothesis_mode == "decrease":
            st.caption(
                f"This view uses a directional Mann-Whitney U test with Treatment < Control on {outcome_label.lower()}. The displayed U matches JASP's control-first presentation."
            )
        else:
            st.caption(
                f"This view still checks Treatment < Control on {outcome_label.lower()}, but because {hypothesis_code} is framed as a non-decrease claim, the result should be read as evidence of decrease versus no clear evidence of decrease. The displayed U matches JASP's control-first presentation."
            )

        filter_info_col, filter_close_col = st.columns([5, 1.2])
        with filter_info_col:
            st.info(
                f"Country filter carried into {hypothesis_code}: {selection_label}"
                if selected_country != ALL_COUNTRIES_LABEL
                else f"Country filter carried into {hypothesis_code}: None. Showing the overall dataset."
            )
        with filter_close_col:
            st.button(
                "Close Filter",
                key=f"close_filter_{hypothesis_code.lower()}",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )

        hypothesis_df = dataset_builder(filtered_df)
        hypothesis_summary = summary_builder(hypothesis_df)
        hypothesis_result = test_runner(hypothesis_df)

        if hypothesis_result is None:
            st.warning(
                f"{hypothesis_code} cannot be evaluated for the current selection because one of the two experimental groups has no valid {outcome_label.lower()} observations."
            )
            return

        p_value_display = (
            "< 0.001"
            if hypothesis_result["p_value"] < 0.001
            else f"{hypothesis_result['p_value']:.3f}"
        )
        result_columns = st.columns(5)
        result_columns[0].metric("U Statistic", f"{hypothesis_result['jasp_u_statistic']:.3f}")
        result_columns[1].metric("p-value", p_value_display)
        result_columns[2].metric(
            "Rank-Biserial r",
            f"{hypothesis_result['rank_biserial']:.3f}",
            help=f"Negative values indicate lower {outcome_label.lower()} in the treatment group.",
        )
        result_columns[3].metric(
            "Median Difference",
            f"{hypothesis_result['median_difference']:.3f}",
            help="Treatment median minus control median.",
        )
        if hypothesis_mode == "decrease":
            decision_value = (
                "Supported" if hypothesis_result["supports_hypothesis"] else "Not Supported"
            )
        else:
            decision_value = (
                "Not Supported"
                if hypothesis_result["supports_hypothesis"]
                else "Supported"
            )
        result_columns[4].metric("Decision", decision_value)

        if hypothesis_mode == "decrease":
            if hypothesis_result["supports_hypothesis"]:
                st.success(
                    f"The filtered data supports {hypothesis_code}: the treatment group shows lower {outcome_label.lower()}, and the Mann-Whitney U test is statistically significant at the 0.05 level."
                )
            else:
                st.info(
                    f"The filtered data does not currently support {hypothesis_code} at the 0.05 level under the directional Mann-Whitney U specification."
                )
        else:
            if hypothesis_result["supports_hypothesis"]:
                st.error(
                    f"The filtered data shows evidence of a decrease in {outcome_label.lower()} under CSI exposure, which runs against the wording of {hypothesis_code}."
                )
            else:
                st.info(
                    f"The filtered data does not show clear evidence of a decrease in {outcome_label.lower()} under the directional Mann-Whitney U specification. This should be read cautiously as absence of evidence, not proof of equivalence."
                )

        summary_left, summary_right = st.columns([2.2, 3.8])
        with summary_left:
            st.markdown("### Group Summary")
            st.dataframe(
                hypothesis_summary,
                width="stretch",
                hide_index=True,
                column_config=build_numeric_column_config(hypothesis_summary),
            )
        with summary_right:
            st.markdown("### Test Setup")
            st.write(
                "Grouping variable: `group_assignment` (`Compliant_Control` vs `CSI_Treatment`)"
            )
            st.write(f"Outcome variable: `{outcome_column}`")
            st.write("Alternative hypothesis: Treatment < Control")
            st.write(
                f"Displayed U matches JASP ordering: `U = {hypothesis_result['jasp_u_statistic']:.3f}`. The complementary treatment-first U is `{hypothesis_result['u_statistic']:.3f}`."
            )
            st.write(
                f"Group sizes: Treatment `n={hypothesis_result['treatment_n']}` and Control `n={hypothesis_result['control_n']}`"
            )
            if hypothesis_mode != "decrease":
                st.write(
                    "Interpretation note: because this hypothesis is about non-decrease, this tab is best read as a check for evidence of decrease rather than as a proof of no effect."
                )

        plot_top_left, plot_top_right = st.columns(2)
        with plot_top_left:
            st.plotly_chart(
                box_plot_builder(hypothesis_df),
                width="stretch",
                key=f"{hypothesis_code.lower()}_box_plot",
            )
        with plot_top_right:
            st.plotly_chart(
                dot_plot_builder(hypothesis_df),
                width="stretch",
                key=f"{hypothesis_code.lower()}_dot_plot",
            )

        st.plotly_chart(
            raincloud_plot_builder(hypothesis_df),
            width="stretch",
            key=f"{hypothesis_code.lower()}_raincloud_plot",
        )


def render_bayesian_factor_tab(
    *,
    tab,
    hypothesis_code: str,
    hypothesis_text: str,
    outcome_column: str,
    outcome_label: str,
    filtered_df,
    selected_country: str,
    selection_label: str,
    dataset_builder,
    summary_builder,
    bayes_runner,
    box_plot_builder,
    dot_plot_builder,
    raincloud_plot_builder,
) -> None:
    with tab:
        st.subheader(hypothesis_code)
        st.write(hypothesis_text)
        st.caption(
            f"This view reports a two-sided Bayesian independent-samples t-test on {outcome_label.lower()}, alongside the same visual comparison plots."
        )

        filter_info_col, filter_close_col = st.columns([5, 1.2])
        with filter_info_col:
            st.info(
                f"Country filter carried into {hypothesis_code}: {selection_label}"
                if selected_country != ALL_COUNTRIES_LABEL
                else f"Country filter carried into {hypothesis_code}: None. Showing the overall dataset."
            )
        with filter_close_col:
            st.button(
                "Close Filter",
                key=f"close_filter_{hypothesis_code.lower().replace(' ', '_').replace(':', '')}",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )

        hypothesis_df = dataset_builder(filtered_df)
        hypothesis_summary = summary_builder(hypothesis_df)
        bayes_result = bayes_runner(hypothesis_df)

        if bayes_result is None:
            st.warning(
                f"{hypothesis_code} cannot be evaluated for the current selection because one of the two experimental groups has no valid {outcome_label.lower()} observations."
            )
            return

        if bayes_result["bf10"] > 3:
            decision_value = "Alternative Favored"
        elif bayes_result["bf01"] > 3:
            decision_value = "Null Favored"
        else:
            decision_value = "Inconclusive"

        result_columns = st.columns(5)
        result_columns[0].metric("BF10", f"{bayes_result['bf10']:.3f}")
        result_columns[1].metric("BF01", f"{bayes_result['bf01']:.3f}")
        result_columns[2].metric("Cohen's d", f"{bayes_result['cohen_d']:.3f}")
        result_columns[3].metric("95% CI", bayes_result["ci95"])
        result_columns[4].metric("Decision", decision_value)

        if bayes_result["bf10"] > 3:
            st.info(
                "The Bayesian factor analysis favors the alternative model over the null, which is consistent with lower continuance commitment in the treatment group."
            )
        elif bayes_result["bf01"] > 3:
            st.info(
                "The Bayesian factor analysis favors the null model over the alternative, which would align with a no-decrease interpretation."
            )
        else:
            st.info(
                "The Bayesian factor analysis is not strongly decisive in either direction."
            )

        summary_left, summary_right = st.columns([2.2, 3.8])
        with summary_left:
            st.markdown("### Group Summary")
            st.dataframe(
                hypothesis_summary,
                width="stretch",
                hide_index=True,
                column_config=build_numeric_column_config(hypothesis_summary),
            )
        with summary_right:
            st.markdown("### Bayesian Test Setup")
            st.write(
                "Grouping variable: `group_assignment` (`Compliant_Control` vs `CSI_Treatment`)"
            )
            st.write(f"Outcome variable: `{outcome_column}`")
            st.write("Bayesian model: two-sided independent-samples t-test")
            st.write(
                f"Group sizes: Treatment `n={bayes_result['treatment_n']}` and Control `n={bayes_result['control_n']}`"
            )
            st.write(
                "Interpretation note: `BF10` favors the alternative and `BF01` favors the null. Values above 3 are often treated as meaningful evidence."
            )

        plot_top_left, plot_top_right = st.columns(2)
        with plot_top_left:
            st.plotly_chart(
                box_plot_builder(hypothesis_df),
                width="stretch",
                key=f"{hypothesis_code.lower().replace(' ', '_').replace(':', '')}_box_plot",
            )
        with plot_top_right:
            st.plotly_chart(
                dot_plot_builder(hypothesis_df),
                width="stretch",
                key=f"{hypothesis_code.lower().replace(' ', '_').replace(':', '')}_dot_plot",
            )

        st.plotly_chart(
            raincloud_plot_builder(hypothesis_df),
            width="stretch",
            key=f"{hypothesis_code.lower().replace(' ', '_').replace(':', '')}_raincloud_plot",
        )


def render_moderation_tab(
    *,
    tab,
    hypothesis_code: str,
    hypothesis_text: str,
    outcome_label: str,
    support_condition: str,
    regression_dataset_builder,
    regression_runner,
    simple_slopes_builder,
    filtered_df,
    selected_country: str,
    selection_label: str,
) -> None:
    key_prefix = hypothesis_code.lower()
    with tab:
        st.subheader(hypothesis_code)
        st.write(hypothesis_text)
        st.caption(
            f"This view fits a hierarchical linear regression with {outcome_label.lower()} as the dependent variable. Job satisfaction and irresponsibility are mean-centered within the current country selection before the interaction term is created."
        )

        filter_info_col, filter_close_col = st.columns([5, 1.2])
        with filter_info_col:
            st.info(
                f"Country filter carried into {hypothesis_code}: {selection_label}"
                if selected_country != ALL_COUNTRIES_LABEL
                else f"Country filter carried into {hypothesis_code}: None. Showing the overall dataset."
            )
        with filter_close_col:
            st.button(
                "Close Filter",
                key=f"close_filter_{key_prefix}",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )

        regression_result = regression_runner(filtered_df)
        if regression_result is None:
            st.warning(
                f"{hypothesis_code} cannot be estimated for the current selection because the regression inputs do not have enough usable variation."
            )
            return

        regression_df = regression_dataset_builder(filtered_df)
        st.markdown("### Regression Equation")
        st.caption("Estimated M3 equation for the current selection.")
        st.markdown(
            f"""
            <div class="equation-card">
                <strong>Estimated M3 Equation</strong>
                {build_moderation_equation_text(regression_result["m3_coefficient_table"], outcome_label=outcome_label)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        simple_slopes = simple_slopes_builder(regression_result)
        interaction_row = get_moderation_interaction_row(
            regression_result["m3_coefficient_table"]
        )
        interaction_p = np.nan if interaction_row is None else float(interaction_row["p"])
        interaction_beta = np.nan if interaction_row is None else float(interaction_row["Beta"])
        interaction_b = np.nan if interaction_row is None else float(interaction_row["B"])
        if support_condition == "interaction_significant":
            moderation_supported = interaction_row is not None and interaction_p < 0.05
        else:
            moderation_supported = interaction_row is not None and interaction_p >= 0.05
        decision_value = (
            "Supported"
            if moderation_supported
            else "Not Supported" if interaction_row is not None else "Unavailable"
        )

        if simple_slopes is not None:
            simple_slopes_figure, simple_slopes_table = simple_slopes
            st.markdown("### Simple Slopes Plot")
            st.caption(
                f"Predicted {outcome_label.lower()} across centered irresponsibility index at low (-1 SD), mean-centered, and high (+1 SD) job satisfaction. Shaded bands show the 95% confidence interval for each line. Age and tenure are held at their filtered means, and gender is held at the reference category."
            )
            plot_col, support_col = st.columns([3.1, 1.4])
            with plot_col:
                plot_shell_left, plot_shell_center, plot_shell_right = st.columns([0.25, 1, 0.25])
                with plot_shell_center:
                    st.plotly_chart(
                        simple_slopes_figure,
                        width="stretch",
                        key=f"{key_prefix}_simple_slopes_plot",
                    )
            with support_col:
                st.markdown(f"### {hypothesis_code} Decision")
                st.metric("Decision", decision_value)
                st.metric(
                    "Interaction B",
                    "" if np.isnan(interaction_b) else f"{interaction_b:.3f}",
                )
                st.metric(
                    "Interaction p-value",
                    ""
                    if np.isnan(interaction_p)
                    else "<0.001" if interaction_p < 0.001 else f"{interaction_p:.3f}",
                )
                st.metric(
                    "Interaction Beta",
                    "" if np.isnan(interaction_beta) else f"{interaction_beta:.3f}",
                )
                st.markdown("### JS Levels")
                st.dataframe(
                    simple_slopes_table,
                    width="stretch",
                    hide_index=True,
                    column_config=build_numeric_column_config(simple_slopes_table),
                )

            if moderation_supported and support_condition == "interaction_significant":
                st.success(
                    f"{hypothesis_code} is supported in the current selection because the interaction between centered job satisfaction and centered irresponsibility index is statistically significant in M3."
                )
            elif moderation_supported and support_condition == "interaction_not_significant":
                st.success(
                    f"{hypothesis_code} is supported in the current selection because the interaction term is not statistically significant in M3."
                )
            elif interaction_row is not None and support_condition == "interaction_significant":
                st.info(
                    f"{hypothesis_code} is not supported in the current selection because the interaction term is not statistically significant in M3."
                )
            elif interaction_row is not None:
                st.info(
                    f"{hypothesis_code} is not supported in the current selection because the interaction term is statistically significant in M3."
                )
            else:
                st.warning(
                    f"{hypothesis_code} cannot be fully judged in the current selection because the interaction term could not be estimated in M3."
                )

        st.markdown("### Calibration")
        calibration_col, sample_col = st.columns([3.2, 2.2])
        with calibration_col:
            st.write(f"Dependent variable: `{regression_result['outcome_column']}`")
            st.write("M0: Intercept-only baseline model")
            st.write("M1: Age, Tenure, Gender")
            st.write("M2: M1 + Centered Irresponsibility Index")
            st.write("M3: M2 + Centered Job Satisfaction + Interaction")
        with sample_col:
            st.markdown("### Current Sample")
            st.write(
                f"Reference gender category: `{regression_result['gender_reference']}`"
            )
            st.write(
                f"Centering means: Job Satisfaction `{regression_result['job_satisfaction_mean']:.3f}` and Irresponsibility Index `{regression_result['irresponsibility_mean']:.3f}`"
            )
            st.write(f"Regression sample: `n={regression_result['respondents']}`")

        dropped_predictors = {
            model: predictors
            for model, predictors in regression_result["dropped_predictors_by_model"].items()
            if predictors
        }
        if dropped_predictors:
            omission_messages = [
                f"{model}: {', '.join(predictors)}"
                for model, predictors in dropped_predictors.items()
            ]
            st.info(
                "The current filtered sample has invariant predictors that were omitted from one or more models. "
                + " | ".join(omission_messages)
            )

        summary_col, m3_col = st.columns(2)
        with summary_col:
            st.markdown("### Model Summary")
            st.dataframe(
                build_significance_styler(
                    regression_result["model_summary"],
                    p_column="Model p",
                    bold_columns=["R", "R Squared", "RMSE", "Model p", "Delta R Squared"],
                ),
                width="stretch",
            )
        with m3_col:
            st.markdown("### M3 Beta Coefficients")
            st.dataframe(
                build_significance_styler(
                    regression_result["m3_coefficient_table"],
                    p_column="p",
                    bold_columns=["B", "Beta", "SE", "t", "p"],
                ),
                width="stretch",
            )

        st.markdown("### Beta Coefficient Table")
        st.caption(
            "P-values are shown to three decimals in the table below, so `0.000` indicates `p < 0.001`."
        )
        st.dataframe(
            build_significance_styler(
                regression_result["coefficient_table"],
                p_column="p",
                bold_columns=["B", "Beta", "SE", "t", "p"],
            ),
            width="stretch",
        )

        with st.expander(f"Centered variables used in this {hypothesis_code} run", expanded=False):
            st.dataframe(
                regression_df.loc[
                    :,
                    [
                        outcome_label,
                        "Age",
                        "Tenure",
                        "Gender",
                        "Job Satisfaction",
                        "Irresponsibility Index",
                        "Centered Job Satisfaction",
                        "Centered Irresponsibility Index",
                        "Job Satisfaction x Irresponsibility Index Interaction",
                    ],
                ],
                width="stretch",
                hide_index=True,
                column_config=build_numeric_column_config(regression_df),
            )


def render_h4a_tab(
    *,
    tab,
    filtered_df,
    selected_country: str,
    selection_label: str,
) -> None:
    render_moderation_tab(
        tab=tab,
        hypothesis_code="H4A",
        hypothesis_text="Job satisfaction moderates the relationship between CSI and affective commitment.",
        outcome_label="Affective Commitment",
        support_condition="interaction_significant",
        regression_dataset_builder=build_h4a_regression_dataset,
        regression_runner=run_h4a_hierarchical_regression,
        simple_slopes_builder=build_h4a_simple_slopes_plot,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )


def render_h4b_tab(
    *,
    tab,
    filtered_df,
    selected_country: str,
    selection_label: str,
) -> None:
    render_moderation_tab(
        tab=tab,
        hypothesis_code="H4B",
        hypothesis_text="Job satisfaction moderates the relationship between CSI and normative commitment.",
        outcome_label="Normative Commitment",
        support_condition="interaction_significant",
        regression_dataset_builder=build_h4b_regression_dataset,
        regression_runner=run_h4b_hierarchical_regression,
        simple_slopes_builder=build_h4b_simple_slopes_plot,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )


def render_h4c_tab(
    *,
    tab,
    filtered_df,
    selected_country: str,
    selection_label: str,
) -> None:
    render_moderation_tab(
        tab=tab,
        hypothesis_code="H4C",
        hypothesis_text="Job satisfaction does not moderate the relationship between CSI and continuance commitment.",
        outcome_label="Continuance Commitment",
        support_condition="interaction_not_significant",
        regression_dataset_builder=build_h4c_regression_dataset,
        regression_runner=run_h4c_hierarchical_regression,
        simple_slopes_builder=build_h4c_simple_slopes_plot,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )


def main() -> None:
    if "selected_country" not in st.session_state:
        st.session_state.selected_country = ALL_COUNTRIES_LABEL
    if "country_tab_quick_pick" not in st.session_state:
        st.session_state.country_tab_quick_pick = st.session_state.selected_country

    df = get_dashboard_data()
    dashboard_source_df = get_dashboard_source_preview()
    country_options = get_country_options(df)

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f7f4ea 0%, #fdfbf5 100%);
            color: #111827;
        }
        .stApp, .stApp p, .stApp label, .stApp span, .stApp div, .stApp h1, .stApp h2, .stApp h3 {
            color: #111827;
        }
        div[data-baseweb="tab-list"] {
            flex-wrap: wrap;
            gap: 0.35rem;
            overflow: visible !important;
            padding-bottom: 0.2rem;
            border-bottom: none !important;
        }
        div[data-baseweb="tab-highlight"] {
            display: none !important;
        }
        button[kind="secondary"],
        [data-baseweb="tab"] {
            color: #111827 !important;
        }
        [data-baseweb="tab"] {
            flex: 0 0 auto;
            white-space: normal;
            background: rgba(255, 255, 255, 0.52) !important;
            border: 1px solid rgba(17, 24, 39, 0.08) !important;
            border-radius: 22px !important;
            margin-right: 0.15rem;
            padding: 0.28rem 0.9rem !important;
            backdrop-filter: blur(6px);
            box-shadow: 0 6px 14px rgba(17, 24, 39, 0.04);
            transition: background 120ms ease, transform 120ms ease, box-shadow 120ms ease;
        }
        [data-baseweb="tab"]:hover {
            background: rgba(255, 255, 255, 0.7) !important;
            transform: translateY(-1px);
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: rgba(255, 255, 255, 0.88) !important;
            border: 1px solid rgba(18, 116, 117, 0.24) !important;
            box-shadow:
                inset 0 -3px 0 rgba(18, 116, 117, 0.92),
                0 10px 20px rgba(17, 24, 39, 0.07);
            font-weight: 700;
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(18, 116, 117, 0.14);
            border-radius: 18px;
            padding: 0.8rem 1rem;
        }
        .equation-card {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(18, 116, 117, 0.18);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            line-height: 1.75;
            font-size: 1rem;
            box-shadow: 0 8px 20px rgba(17, 24, 39, 0.05);
        }
        .equation-card strong {
            display: block;
            margin-bottom: 0.35rem;
            color: #111827;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stSelectbox"] > div[data-baseweb="select"] {
            background: rgba(255, 255, 255, 0.78);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("CSI and Organizational Commitment Explorer")
    st.caption(
        "An interactive view of the cleaned thesis dataset with privacy-safe country-level exploration."
    )
    st.caption(f"Source dataset: {SOURCE_DATA_PATH.name}")

    country_col, filter_button_col = st.columns([5.5, 1.2])
    with country_col:
        st.selectbox(
            "Country filter",
            country_options,
            key="selected_country",
            help="Choose a country to focus the descriptive statistics. Leave it on overall to view the full dataset.",
        )
    with filter_button_col:
        st.button(
            "Clear Filter",
            on_click=clear_country_filter,
            width="stretch",
            disabled=st.session_state.selected_country == ALL_COUNTRIES_LABEL,
        )

    selected_country = st.session_state.selected_country
    if st.session_state.country_tab_quick_pick != selected_country:
        st.session_state.country_tab_quick_pick = selected_country
    filtered_df = filter_by_country(df, selected_country)
    country_counts = build_country_counts(df)
    industry_counts = build_industry_counts(filtered_df)
    selection_label = (
        selected_country if selected_country != ALL_COUNTRIES_LABEL else "Overall dataset"
    )

    respondents = len(filtered_df)
    industries_represented = filtered_df["Industry"].nunique()
    group_counts = build_group_sample_counts(filtered_df)
    control_count = int(
        group_counts.loc[group_counts["Group"] == "Control", "Respondents"].sum()
    )
    treatment_count = int(
        group_counts.loc[group_counts["Group"] == "Treatment", "Respondents"].sum()
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Country", selection_label)
    metric_columns[1].metric("Respondents", respondents)
    metric_columns[2].metric("Industries Represented", industries_represented)
    metric_columns[3].metric(
        "Treatment / Control",
        f"{treatment_count} / {control_count}",
    )

    if selected_country != ALL_COUNTRIES_LABEL and respondents < 20:
        st.warning(
            "This country has a relatively small respondent count. Treat any patterns as exploratory rather than conclusive."
        )

    tab_country, tab_industry, tab_descriptive, tab_preview, tab_h1, tab_h2, tab_h3, tab_h3_bayes, tab_h4a, tab_h4b, tab_h4c, tab_model_summary = st.tabs(
        [
            "Country",
            "Industry",
            "Descriptive Statistics",
            "Data Preview",
            "H1: CSI and Affective Commitment",
            "H2: CSI and Normative Commitment",
            "H3: CSI and Continuance Commitment",
            "H3: Bayesian Factor Analysis",
            "H4A: Hierarchical Regression",
            "H4B: Hierarchical Regression",
            "H4C: Hierarchical Regression",
            "Model Summary",
        ]
    )

    with tab_country:
        st.subheader("Respondents across Europe")
        st.write(
            "Bubble size reflects the number of respondents from each country. The map is focused on Europe, and the selected country is highlighted."
        )
        st.plotly_chart(
            build_country_bubble_map(country_counts, selected_country),
            width="stretch",
            key="country_bubbles",
            on_select=apply_country_chart_selection,
            selection_mode=["points"],
        )

        st.caption(
            "Click once to filter to a country. Click the same bubble again to reset to all countries, or use the quick selector below."
        )
        quick_pick_col, quick_clear_col = st.columns([5, 1.2])
        with quick_pick_col:
            st.selectbox(
                "Quick country pick",
                country_options,
                key="country_tab_quick_pick",
                on_change=apply_quick_country_selection,
            )
        with quick_clear_col:
            st.button(
                "Reset",
                key="country_tab_reset",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )
        st.dataframe(
            country_counts,
            width="stretch",
            hide_index=True,
            column_config=build_numeric_column_config(country_counts),
        )

    with tab_industry:
        st.subheader("Respondents by industry")
        st.write(
            "Bubble size reflects the number of respondents in each industry. This tab is descriptive only and does not apply any dashboard filter."
        )
        st.caption(
            "The industry view reflects the current country selection when a country filter is active."
        )
        st.caption(
            "The bubbles drift gently and bounce off each other. Smaller bubbles use abbreviations, and the hover tooltip shows the full label."
        )
        industry_field_html, industry_field_height = build_industry_bubble_field(industry_counts)
        components.html(
            industry_field_html,
            height=industry_field_height,
            scrolling=False,
        )
        st.dataframe(
            industry_counts,
            width="stretch",
            hide_index=True,
            column_config=build_numeric_column_config(industry_counts),
        )

    with tab_descriptive:
        st.subheader("Descriptive statistics")
        st.write(
            "The tables below separate the current selection into Control and Treatment groups. If no country filter is selected, they summarize the full dataset."
        )
        filter_info_col, filter_close_col = st.columns([5, 1.2])
        with filter_info_col:
            st.info(
                f"Country filter: {selection_label}"
                if selected_country != ALL_COUNTRIES_LABEL
                else "Country filter: None. Showing the overall dataset."
            )
        with filter_close_col:
            st.button(
                "Close Filter",
                key="close_filter_descriptive",
                on_click=clear_country_filter,
                width="stretch",
                disabled=selected_country == ALL_COUNTRIES_LABEL,
            )

        control_df = filtered_df.loc[filtered_df["group_assignment"] == "Compliant_Control"].copy()
        treatment_df = filtered_df.loc[filtered_df["group_assignment"] == "CSI_Treatment"].copy()
        control_stats = build_descriptive_statistics(control_df)
        treatment_stats = build_descriptive_statistics(treatment_df)

        control_column, treatment_column = st.columns(2)

        with control_column:
            st.markdown("### Control")
            st.caption(f"Respondents: {len(control_df)}")
            st.dataframe(
                control_stats,
                width="stretch",
                hide_index=True,
                column_config=build_numeric_column_config(control_stats),
            )

        with treatment_column:
            st.markdown("### Treatment")
            st.caption(f"Respondents: {len(treatment_df)}")
            st.dataframe(
                treatment_stats,
                width="stretch",
                hide_index=True,
                column_config=build_numeric_column_config(treatment_stats),
            )

    with tab_preview:
        st.subheader("Dashboard-safe data preview")
        st.write(
            "This preview always shows the first 20 rows of the full redacted Step 6 dataset. It does not change when you apply a country filter."
        )
        st.caption(
            "Removed columns: organization_name, location_latitude, location_longitude, location_city, location_state, location_label"
        )
        st.caption(f"Preview source: {SOURCE_DATA_PATH.name}")
        preview_df = dashboard_source_df.head(20)
        st.dataframe(
            preview_df,
            width="stretch",
            hide_index=True,
            column_config=build_numeric_column_config(preview_df),
        )

    render_hypothesis_tab(
        tab=tab_h1,
        hypothesis_code="H1",
        hypothesis_text="Exposure to corporate social irresponsibility decreases employees' affective commitment toward their organization.",
        hypothesis_mode="decrease",
        outcome_column="oc_affective_mean",
        outcome_label="Affective Commitment",
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
        dataset_builder=build_h1_dataset,
        summary_builder=build_h1_group_summary,
        test_runner=run_h1_mann_whitney_test,
        box_plot_builder=build_h1_box_plot,
        dot_plot_builder=build_h1_dot_plot,
        raincloud_plot_builder=build_h1_raincloud_plot,
    )
    render_hypothesis_tab(
        tab=tab_h2,
        hypothesis_code="H2",
        hypothesis_text="Exposure to CSI decreases employees' normative commitment toward their organization.",
        hypothesis_mode="decrease",
        outcome_column="oc_normative_mean",
        outcome_label="Normative Commitment",
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
        dataset_builder=build_h2_dataset,
        summary_builder=build_h2_group_summary,
        test_runner=run_h2_mann_whitney_test,
        box_plot_builder=build_h2_box_plot,
        dot_plot_builder=build_h2_dot_plot,
        raincloud_plot_builder=build_h2_raincloud_plot,
    )
    render_hypothesis_tab(
        tab=tab_h3,
        hypothesis_code="H3",
        hypothesis_text="Exposure to CSI does not decrease employees' continuance commitment toward their organization.",
        hypothesis_mode="no_decrease",
        outcome_column="oc_continuance_mean",
        outcome_label="Continuance Commitment",
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
        dataset_builder=build_h3_dataset,
        summary_builder=build_h3_group_summary,
        test_runner=run_h3_mann_whitney_test,
        box_plot_builder=build_h3_box_plot,
        dot_plot_builder=build_h3_dot_plot,
        raincloud_plot_builder=build_h3_raincloud_plot,
    )
    render_bayesian_factor_tab(
        tab=tab_h3_bayes,
        hypothesis_code="H3: Bayesian Factor Analysis",
        hypothesis_text="Bayesian factor analysis for continuance commitment under CSI exposure.",
        outcome_column="oc_continuance_mean",
        outcome_label="Continuance Commitment",
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
        dataset_builder=build_h3_dataset,
        summary_builder=build_h3_group_summary,
        bayes_runner=run_h3_bayesian_ttest,
        box_plot_builder=build_h3_box_plot,
        dot_plot_builder=build_h3_dot_plot,
        raincloud_plot_builder=build_h3_raincloud_plot,
    )
    render_h4a_tab(
        tab=tab_h4a,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )
    render_h4b_tab(
        tab=tab_h4b,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )
    render_h4c_tab(
        tab=tab_h4c,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )
    render_model_summary_tab(
        tab=tab_model_summary,
        filtered_df=filtered_df,
        selected_country=selected_country,
        selection_label=selection_label,
    )


if __name__ == "__main__":
    main()
