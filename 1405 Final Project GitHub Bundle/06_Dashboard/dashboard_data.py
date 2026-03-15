from __future__ import annotations

import json
from pathlib import Path
import re
from textwrap import shorten, wrap

import numpy as np
import pandas as pd
import pingouin as pg
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm


APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
UPSTREAM_DATA_PATH = (
    PROJECT_ROOT
    / "02_Cleaned_Data"
    / "Main Test Cleaned Data - Step 5 Analysis Ready.csv"
)
SOURCE_DATA_PATH = (
    PROJECT_ROOT
    / "02_Cleaned_Data"
    / "Main Test Cleaned Data - Step 6 Dashboard Safe.csv"
)

SENSITIVE_COLUMNS = [
    "organization_name",
    "location_latitude",
    "location_longitude",
    "location_city",
    "location_state",
    "location_label",
]

ALL_COUNTRIES_LABEL = "Overall dataset"
ALL_INDUSTRIES_LABEL = "All industries"

COUNTRY_STANDARDIZATION = {
    "United Kingdom": "United Kingdom",
    "Portugal": "Portugal",
    "Polska": "Poland",
    "\u0395\u03bb\u03bb\u03ac\u03c2": "Greece",
    "Nederland": "Netherlands",
    "Deutschland": "Germany",
    "Magyarorsz\u00e1g": "Hungary",
    "\u010cesko": "Czech Republic",
    "Sverige": "Sweden",
    "Eesti": "Estonia",
    "\u00d6sterreich": "Austria",
    "Schweiz/Suisse/Svizzera/Svizra": "Switzerland",
    "Suomi / Finland": "Finland",
}

COUNTRY_ISO3 = {
    "United Kingdom": "GBR",
    "Portugal": "PRT",
    "Poland": "POL",
    "Greece": "GRC",
    "Netherlands": "NLD",
    "Germany": "DEU",
    "Hungary": "HUN",
    "Czech Republic": "CZE",
    "Sweden": "SWE",
    "Estonia": "EST",
    "Austria": "AUT",
    "Switzerland": "CHE",
    "Finland": "FIN",
}

GROUP_LABELS = {
    "Compliant_Control": "Control",
    "CSI_Treatment": "Treatment",
}

GROUP_ORDER = ["Compliant_Control", "CSI_Treatment"]
GROUP_COLORS = {
    "Control": "#127475",
    "Treatment": "#dd6b20",
}

SUMMARY_MEASURES = {
    "job_satisfaction_mean": {
        "label": "Job Satisfaction",
        "alpha_items": [
            "job_sat_overall",
            "job_sat_worthwhile",
            "job_sat_choose_again",
            "job_sat_recommend_to_friend",
            "job_sat_prefer_this_job",
        ],
    },
    "csi_harm_mean": {
        "label": "Harm",
        "alpha_items": ["csi_item_1", "csi_item_2", "csi_item_3", "csi_item_4"],
    },
    "csi_moral_violation_mean": {
        "label": "Moral Violation",
        "alpha_items": ["csi_item_5", "csi_item_6", "csi_item_7", "csi_item_8"],
    },
    "Irresponsibility Index": {
        "label": "Irresponsibility Index",
        "alpha_items": [],
    },
    "oc_affective_mean": {
        "label": "Affective Commitment",
        "alpha_items": [
            "oc_affective_item_1",
            "oc_affective_item_2",
            "oc_affective_item_3",
            "oc_affective_item_4",
        ],
    },
    "oc_normative_mean": {
        "label": "Normative Commitment",
        "alpha_items": [
            "oc_normative_item_1",
            "oc_normative_item_2",
            "oc_normative_item_3",
            "oc_normative_item_4",
        ],
    },
    "oc_continuance_mean": {
        "label": "Continuance Commitment",
        "alpha_items": [
            "oc_continuance_item_1",
            "oc_continuance_item_2",
            "oc_continuance_item_3",
            "oc_continuance_item_4",
        ],
    },
    "age_years_num": {
        "label": "Age",
        "alpha_items": [],
    },
    "tenure_years_num": {
        "label": "Tenure (Years)",
        "alpha_items": [],
    },
}

MODERATION_REGRESSION_COLUMNS = [
    "oc_affective_mean",
    "oc_normative_mean",
    "oc_continuance_mean",
    "job_satisfaction_mean",
    "Irresponsibility Index",
    "age_years_num",
    "tenure_years_num",
    "gender_cat",
]

DASHBOARD_COLUMNS = [
    "group_assignment",
    "currently_employed",
    "scenario_severity",
    "location_country",
    "Industry",
    "job_satisfaction_mean",
    "csi_harm_mean",
    "csi_moral_violation_mean",
    "Irresponsibility Index",
    "oc_affective_mean",
    "oc_normative_mean",
    "oc_continuance_mean",
    "treatment_dummy",
    "job_sat_centered",
    "treat_x_jobsat",
    "age_years_num",
    "tenure_years_num",
    "gender_cat",
    "job_sat_overall",
    "job_sat_worthwhile",
    "job_sat_choose_again",
    "job_sat_recommend_to_friend",
    "job_sat_prefer_this_job",
    "csi_item_1",
    "csi_item_2",
    "csi_item_3",
    "csi_item_4",
    "csi_item_5",
    "csi_item_6",
    "csi_item_7",
    "csi_item_8",
    "oc_affective_item_1",
    "oc_affective_item_2",
    "oc_affective_item_3",
    "oc_affective_item_4",
    "oc_normative_item_1",
    "oc_normative_item_2",
    "oc_normative_item_3",
    "oc_normative_item_4",
    "oc_continuance_item_1",
    "oc_continuance_item_2",
    "oc_continuance_item_3",
    "oc_continuance_item_4",
]

def create_dashboard_source_dataset(
    upstream_path: Path = UPSTREAM_DATA_PATH,
    target_path: Path = SOURCE_DATA_PATH,
) -> pd.DataFrame:
    df = pd.read_csv(upstream_path)
    existing_sensitive_columns = [column for column in SENSITIVE_COLUMNS if column in df.columns]
    redacted_df = df.drop(columns=existing_sensitive_columns)
    redacted_df["tenure_years_num"] = redacted_df.apply(
        lambda row: _parse_tenure_years_num(row.get("tenure_years_num"), row.get("tenure_years")),
        axis=1,
    )
    redacted_df["Irresponsibility Index"] = redacted_df[
        ["csi_harm_mean", "csi_moral_violation_mean"]
    ].mean(axis=1)
    redacted_df.to_csv(target_path, index=False)
    return redacted_df


def ensure_dashboard_source_dataset() -> pd.DataFrame:
    if not SOURCE_DATA_PATH.exists():
        return create_dashboard_source_dataset()

    df = pd.read_csv(SOURCE_DATA_PATH, nrows=1)
    forbidden_columns = set(SENSITIVE_COLUMNS).intersection(df.columns)
    if forbidden_columns:
        return create_dashboard_source_dataset()

    return pd.read_csv(SOURCE_DATA_PATH)


def prepare_dashboard_dataset(source_path: Path = SOURCE_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(source_path)

    dashboard_df = df.loc[:, DASHBOARD_COLUMNS].copy()
    dashboard_df["country_display_name"] = (
        dashboard_df["location_country"].map(COUNTRY_STANDARDIZATION).fillna(
            dashboard_df["location_country"]
        )
    )
    dashboard_df["country_iso3"] = dashboard_df["country_display_name"].map(COUNTRY_ISO3)

    ordered_columns = [
        "country_display_name",
        "country_iso3",
        "group_assignment",
        "currently_employed",
        "scenario_severity",
        "Industry",
        "job_satisfaction_mean",
        "csi_harm_mean",
        "csi_moral_violation_mean",
        "Irresponsibility Index",
        "oc_affective_mean",
        "oc_normative_mean",
        "oc_continuance_mean",
        "treatment_dummy",
        "job_sat_centered",
        "treat_x_jobsat",
        "age_years_num",
        "tenure_years_num",
        "gender_cat",
        "job_sat_overall",
        "job_sat_worthwhile",
        "job_sat_choose_again",
        "job_sat_recommend_to_friend",
        "job_sat_prefer_this_job",
        "csi_item_1",
        "csi_item_2",
        "csi_item_3",
        "csi_item_4",
        "csi_item_5",
        "csi_item_6",
        "csi_item_7",
        "csi_item_8",
        "oc_affective_item_1",
        "oc_affective_item_2",
        "oc_affective_item_3",
        "oc_affective_item_4",
        "oc_normative_item_1",
        "oc_normative_item_2",
        "oc_normative_item_3",
        "oc_normative_item_4",
        "oc_continuance_item_1",
        "oc_continuance_item_2",
        "oc_continuance_item_3",
        "oc_continuance_item_4",
    ]
    dashboard_df = dashboard_df.loc[:, ordered_columns]

    return dashboard_df


def load_dashboard_data() -> pd.DataFrame:
    ensure_dashboard_source_dataset()
    return prepare_dashboard_dataset()


def get_country_options(df: pd.DataFrame) -> list[str]:
    countries = sorted(df["country_display_name"].dropna().unique().tolist())
    return [ALL_COUNTRIES_LABEL, *countries]


def get_industry_options(df: pd.DataFrame) -> list[str]:
    industries = sorted(df["Industry"].dropna().unique().tolist())
    return [ALL_INDUSTRIES_LABEL, *industries]


def filter_by_country(df: pd.DataFrame, selected_country: str) -> pd.DataFrame:
    if selected_country == ALL_COUNTRIES_LABEL:
        return df.copy()
    return df.loc[df["country_display_name"] == selected_country].copy()


def filter_by_industry(df: pd.DataFrame, selected_industry: str) -> pd.DataFrame:
    if selected_industry == ALL_INDUSTRIES_LABEL:
        return df.copy()
    return df.loc[df["Industry"] == selected_industry].copy()


def build_country_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.groupby(["country_display_name", "country_iso3"], dropna=False)
        .size()
        .reset_index(name="Respondents")
        .rename(columns={"country_display_name": "Country", "country_iso3": "Country Code"})
        .sort_values(["Respondents", "Country"], ascending=[False, True])
        .reset_index(drop=True)
    )
    counts["Share of Sample"] = (counts["Respondents"] / counts["Respondents"].sum() * 100).round(3)
    return counts


def build_industry_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.groupby("Industry", dropna=False)
        .size()
        .reset_index(name="Respondents")
        .sort_values(["Respondents", "Industry"], ascending=[False, True])
        .reset_index(drop=True)
    )
    counts["Share of Sample"] = (counts["Respondents"] / counts["Respondents"].sum() * 100).round(3)
    return counts


def build_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for metric_column, config in SUMMARY_MEASURES.items():
        series = df[metric_column].dropna()
        alpha_value = _compute_cronbach_alpha(df.loc[:, config["alpha_items"]]) if config["alpha_items"] else None

        if series.empty:
            records.append(
                {
                    "Measure": config["label"],
                    "Respondents": 0,
                    "Mean": None,
                    "Median": None,
                    "SD": None,
                    "IQR": None,
                    "Cronbach's Alpha": np.nan,
                }
            )
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        records.append(
                {
                    "Measure": config["label"],
                    "Respondents": int(series.count()),
                    "Mean": round(series.mean(), 3),
                    "Median": round(series.median(), 3),
                    "SD": round(series.std(), 3),
                    "IQR": round(q3 - q1, 3),
                    "Cronbach's Alpha": np.nan if alpha_value is None else round(alpha_value, 3),
                }
            )

    return pd.DataFrame.from_records(records)


def _compute_cronbach_alpha(items_df: pd.DataFrame) -> float | None:
    complete_cases = items_df.dropna()

    if complete_cases.shape[0] < 2 or complete_cases.shape[1] < 2:
        return None

    item_variances = complete_cases.var(axis=0, ddof=1)
    total_score = complete_cases.sum(axis=1)
    total_variance = total_score.var(ddof=1)

    if total_variance <= 0:
        return None

    item_count = complete_cases.shape[1]
    alpha = (item_count / (item_count - 1)) * (1 - (item_variances.sum() / total_variance))
    return float(alpha)


def _parse_tenure_years_num(
    tenure_years_num: object,
    tenure_years_raw: object,
) -> float | None:
    if pd.notna(tenure_years_num):
        return float(tenure_years_num)

    if pd.isna(tenure_years_raw):
        return None

    text = str(tenure_years_raw).strip().lower()
    if not text:
        return None

    text = text.replace(",", ".")
    text = text.replace("mothns", "months")
    text = re.sub(r"\s+", " ", text)

    if text.startswith("<"):
        match = re.search(r"(\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1)) / 2
        return None

    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None

    value = float(match.group(1))
    if "month" in text:
        return value / 12
    return value

def build_country_bubble_map(
    country_counts: pd.DataFrame,
    selected_country: str,
) -> go.Figure:
    marker_colors = [
        "#dd6b20" if country == selected_country else "#127475"
        for country in country_counts["Country"]
    ]
    max_size = max(country_counts["Respondents"].max(), 1)
    size_reference = (2.0 * max_size) / (42**2)

    figure = go.Figure(
        go.Scattergeo(
            locations=country_counts["Country Code"],
            locationmode="ISO-3",
            text=country_counts["Country"],
            customdata=country_counts[["Country", "Respondents", "Share of Sample"]].to_numpy(),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Respondents: %{customdata[1]}<br>"
                "Share of sample: %{customdata[2]}%<extra></extra>"
            ),
            marker={
                "size": country_counts["Respondents"],
                "sizemode": "area",
                "sizeref": size_reference,
                "color": marker_colors,
                "line": {"color": "white", "width": 1},
                "opacity": 0.85,
            },
        )
    )

    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        height=540,
        clickmode="event+select",
        paper_bgcolor="#f7f4ea",
        plot_bgcolor="#f7f4ea",
        geo={
            "scope": "europe",
            "fitbounds": "locations",
            "projection_type": "natural earth",
            "showframe": False,
            "showcoastlines": True,
            "coastlinecolor": "#9fb7ad",
            "showland": True,
            "landcolor": "#e9e4d4",
            "showocean": True,
            "oceancolor": "#f1efe7",
            "bgcolor": "#f7f4ea",
        },
        showlegend=False,
    )
    return figure


def build_industry_bubble_field(industry_counts: pd.DataFrame) -> tuple[str, int]:
    layout_df = industry_counts.copy().reset_index(drop=True)
    if layout_df.empty:
        empty_state = """
        <div style="display:flex;align-items:center;justify-content:center;height:220px;
                    border:1px dashed rgba(17,24,39,0.18);border-radius:28px;
                    background:rgba(255,255,255,0.65);color:#111827;
                    font-family:ui-sans-serif,system-ui,sans-serif;">
            No industry data is available for the current country selection.
        </div>
        """
        return empty_state, 240

    max_size = max(layout_df["Respondents"].max(), 1)
    min_diameter = 88
    max_diameter = 218
    layout_df["bubble_diameter"] = layout_df["Respondents"].apply(
        lambda value: min_diameter + ((value / max_size) ** 0.5) * (max_diameter - min_diameter)
    )
    layout_df["display_label"] = [
        _format_industry_display_label(industry, diameter)
        for industry, diameter in zip(
            layout_df["Industry"],
            layout_df["bubble_diameter"],
            strict=False,
        )
    ]
    layout_df["font_size"] = layout_df["bubble_diameter"].apply(
        lambda diameter: max(10, min(18, round(diameter / 9)))
    )
    layout_df["count_font_size"] = layout_df["bubble_diameter"].apply(
        lambda diameter: max(10, min(15, round(diameter / 13)))
    )

    color_palette = [
        "#127475",
        "#1a8b80",
        "#2f7a73",
        "#b96d40",
        "#9d5c34",
        "#58745c",
        "#7d8a57",
        "#8d7a50",
    ]
    layout_df["fill_color"] = [
        color_palette[index % len(color_palette)]
        for index in range(len(layout_df))
    ]

    bubble_records = []
    for record in layout_df.to_dict(orient="records"):
        bubble_records.append(
            {
                "industry": record["Industry"],
                "respondents": int(record["Respondents"]),
                "share_of_sample": round(float(record["Share of Sample"]), 3),
                "diameter": round(float(record["bubble_diameter"]), 3),
                "radius": round(float(record["bubble_diameter"]) / 2, 3),
                "display_label": record["display_label"],
                "font_size": int(record["font_size"]),
                "count_font_size": int(record["count_font_size"]),
                "fill_color": record["fill_color"],
            }
        )

    bubble_json = json.dumps(bubble_records)
    field_height = int(max(560, min(760, 320 + len(bubble_records) * 24)))
    field_id = f"industry-bubble-field-{len(bubble_records)}-{int(layout_df['Respondents'].sum())}"

    html_markup = f"""
    <div id="{field_id}" class="industry-field">
        <div class="industry-scene"></div>
        <div class="industry-tooltip" hidden></div>
    </div>
    <style>
        #{field_id} {{
            position: relative;
            width: 100%;
            height: {field_height}px;
            overflow: hidden;
            border-radius: 30px;
            background:
                radial-gradient(circle at top left, rgba(255,255,255,0.88), rgba(255,255,255,0.34) 38%, rgba(247,244,234,0.92) 100%),
                linear-gradient(180deg, rgba(227,219,200,0.42), rgba(247,244,234,0.98));
            border: 1px solid rgba(18, 116, 117, 0.14);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.65);
            font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        #{field_id} .industry-scene {{
            position: absolute;
            inset: 0;
        }}
        #{field_id} .industry-bubble {{
            position: absolute;
            left: 0;
            top: 0;
            border-radius: 999px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: #111827;
            border: 1px solid rgba(255,255,255,0.92);
            box-shadow:
                inset 0 10px 18px rgba(255,255,255,0.18),
                0 14px 28px rgba(17,24,39,0.10);
            padding: 10px;
            box-sizing: border-box;
            line-height: 1.08;
            user-select: none;
            cursor: default;
            backdrop-filter: blur(2px);
            overflow: hidden;
        }}
        #{field_id} .bubble-name {{
            white-space: pre-line;
            font-weight: 700;
            letter-spacing: 0.01em;
            text-wrap: balance;
        }}
        #{field_id} .bubble-count {{
            margin-top: 6px;
            font-weight: 600;
            opacity: 0.84;
        }}
        #{field_id} .industry-tooltip {{
            position: absolute;
            z-index: 3;
            max-width: 240px;
            pointer-events: none;
            padding: 10px 12px;
            border-radius: 14px;
            background: rgba(17,24,39,0.92);
            color: #fdfbf5;
            box-shadow: 0 16px 30px rgba(17,24,39,0.22);
            font-size: 13px;
            line-height: 1.35;
        }}
        #{field_id} .tooltip-display {{
            font-weight: 700;
            color: #f5e8c9;
            margin-bottom: 2px;
        }}
        #{field_id} .tooltip-title {{
            font-weight: 600;
        }}
        #{field_id} .tooltip-meta {{
            margin-top: 4px;
            color: rgba(253,251,245,0.78);
        }}
    </style>
    <script>
        (() => {{
            const root = document.getElementById({json.dumps(field_id)});
            if (!root || root.dataset.initialized === "true") {{
                return;
            }}
            root.dataset.initialized = "true";

            const scene = root.querySelector(".industry-scene");
            const tooltip = root.querySelector(".industry-tooltip");
            const bubbles = {bubble_json}.map((item, index) => {{
                const element = document.createElement("div");
                element.className = "industry-bubble";
                element.style.width = `${{item.diameter}}px`;
                element.style.height = `${{item.diameter}}px`;
                element.style.background = item.fill_color;

                const name = document.createElement("div");
                name.className = "bubble-name";
                name.textContent = item.display_label;
                name.style.fontSize = `${{item.font_size}}px`;

                const count = document.createElement("div");
                count.className = "bubble-count";
                count.textContent = `n=${{item.respondents}}`;
                count.style.fontSize = `${{item.count_font_size}}px`;

                element.appendChild(name);
                element.appendChild(count);
                scene.appendChild(element);

                const bubble = {{
                    ...item,
                    el: element,
                    x: 0,
                    y: 0,
                    vx: 0,
                    vy: 0,
                    mass: Math.max(item.radius * item.radius, 1),
                    drift: Math.max(0.008, 0.016 - index * 0.00045),
                }};

                element.addEventListener("mouseenter", (event) => showTooltip(event, bubble));
                element.addEventListener("mousemove", (event) => showTooltip(event, bubble));
                element.addEventListener("mouseleave", hideTooltip);
                return bubble;
            }});

            let width = 0;
            let height = root.clientHeight;
            let animationFrame = null;

            function makeRng(seed) {{
                let value = seed >>> 0;
                return () => {{
                    value = (1664525 * value + 1013904223) >>> 0;
                    return value / 4294967296;
                }};
            }}

            function escapeHtml(value) {{
                return value
                    .replaceAll("&", "&amp;")
                    .replaceAll("<", "&lt;")
                    .replaceAll(">", "&gt;");
            }}

            function showTooltip(event, bubble) {{
                const compactLabel = bubble.display_label.replace(/\\n/g, " / ");
                const secondaryLine = compactLabel !== bubble.industry
                    ? `<div class="tooltip-display">${{escapeHtml(compactLabel)}}</div>`
                    : "";
                tooltip.innerHTML = `
                    ${{secondaryLine}}
                    <div class="tooltip-title">${{escapeHtml(bubble.industry)}}</div>
                    <div class="tooltip-meta">Respondents: ${{bubble.respondents}} · Share: ${{bubble.share_of_sample.toFixed(3)}}%</div>
                `;
                tooltip.hidden = false;
                positionTooltip(event);
            }}

            function positionTooltip(event) {{
                const bounds = root.getBoundingClientRect();
                const tooltipWidth = tooltip.offsetWidth || 220;
                const tooltipHeight = tooltip.offsetHeight || 64;
                const left = Math.min(
                    Math.max(12, event.clientX - bounds.left + 14),
                    Math.max(12, width - tooltipWidth - 12)
                );
                const top = Math.min(
                    Math.max(12, event.clientY - bounds.top + 14),
                    Math.max(12, height - tooltipHeight - 12)
                );
                tooltip.style.left = `${{left}}px`;
                tooltip.style.top = `${{top}}px`;
            }}

            function hideTooltip() {{
                tooltip.hidden = true;
            }}

            function applyLayout() {{
                width = Math.max(root.clientWidth, 760);
                height = root.clientHeight;
                const rng = makeRng(1405);
                const placed = [];

                const sortedBubbles = [...bubbles].sort((a, b) => b.radius - a.radius);
                for (const bubble of sortedBubbles) {{
                    let placedSuccessfully = false;
                    for (let attempt = 0; attempt < 420; attempt += 1) {{
                        const x = bubble.radius + rng() * Math.max(width - bubble.radius * 2, 1);
                        const y = bubble.radius + rng() * Math.max(height - bubble.radius * 2, 1);
                        const clear = placed.every((other) => {{
                            const dx = x - other.x;
                            const dy = y - other.y;
                            const minDistance = bubble.radius + other.radius + 8;
                            return (dx * dx) + (dy * dy) >= minDistance * minDistance;
                        }});
                        if (clear) {{
                            bubble.x = x;
                            bubble.y = y;
                            placedSuccessfully = true;
                            break;
                        }}
                    }}

                    if (!placedSuccessfully) {{
                        bubble.x = bubble.radius + rng() * Math.max(width - bubble.radius * 2, 1);
                        bubble.y = bubble.radius + rng() * Math.max(height - bubble.radius * 2, 1);
                    }}

                    bubble.vx = (rng() - 0.5) * 0.35;
                    bubble.vy = (rng() - 0.5) * 0.35;
                    placed.push(bubble);
                }}

                render();
            }}

            function step() {{
                for (const bubble of bubbles) {{
                    bubble.vx += (Math.random() - 0.5) * bubble.drift;
                    bubble.vy += (Math.random() - 0.5) * bubble.drift;
                    bubble.vx *= 0.993;
                    bubble.vy *= 0.993;

                    const speed = Math.hypot(bubble.vx, bubble.vy);
                    const speedLimit = 0.72;
                    if (speed > speedLimit) {{
                        const ratio = speedLimit / speed;
                        bubble.vx *= ratio;
                        bubble.vy *= ratio;
                    }}

                    bubble.x += bubble.vx;
                    bubble.y += bubble.vy;

                    if (bubble.x - bubble.radius < 0) {{
                        bubble.x = bubble.radius;
                        bubble.vx = Math.abs(bubble.vx) * 0.94;
                    }} else if (bubble.x + bubble.radius > width) {{
                        bubble.x = width - bubble.radius;
                        bubble.vx = -Math.abs(bubble.vx) * 0.94;
                    }}

                    if (bubble.y - bubble.radius < 0) {{
                        bubble.y = bubble.radius;
                        bubble.vy = Math.abs(bubble.vy) * 0.94;
                    }} else if (bubble.y + bubble.radius > height) {{
                        bubble.y = height - bubble.radius;
                        bubble.vy = -Math.abs(bubble.vy) * 0.94;
                    }}
                }}

                for (let i = 0; i < bubbles.length; i += 1) {{
                    for (let j = i + 1; j < bubbles.length; j += 1) {{
                        const first = bubbles[i];
                        const second = bubbles[j];
                        const dx = second.x - first.x;
                        const dy = second.y - first.y;
                        const distance = Math.hypot(dx, dy) || 0.0001;
                        const minDistance = first.radius + second.radius + 2;

                        if (distance >= minDistance) {{
                            continue;
                        }}

                        const nx = dx / distance;
                        const ny = dy / distance;
                        const overlap = minDistance - distance;
                        const totalMass = first.mass + second.mass;

                        first.x -= nx * overlap * (second.mass / totalMass);
                        first.y -= ny * overlap * (second.mass / totalMass);
                        second.x += nx * overlap * (first.mass / totalMass);
                        second.y += ny * overlap * (first.mass / totalMass);

                        const relativeVelocityX = second.vx - first.vx;
                        const relativeVelocityY = second.vy - first.vy;
                        const velocityAlongNormal = (relativeVelocityX * nx) + (relativeVelocityY * ny);

                        if (velocityAlongNormal < 0) {{
                            const restitution = 0.94;
                            const impulse =
                                (-(1 + restitution) * velocityAlongNormal) /
                                ((1 / first.mass) + (1 / second.mass));
                            const impulseX = impulse * nx;
                            const impulseY = impulse * ny;

                            first.vx -= impulseX / first.mass;
                            first.vy -= impulseY / first.mass;
                            second.vx += impulseX / second.mass;
                            second.vy += impulseY / second.mass;
                        }}
                    }}
                }}

                render();
                animationFrame = window.requestAnimationFrame(step);
            }}

            function render() {{
                for (const bubble of bubbles) {{
                    bubble.el.style.transform = `translate(${{bubble.x - bubble.radius}}px, ${{bubble.y - bubble.radius}}px)`;
                }}
            }}

            applyLayout();
            animationFrame = window.requestAnimationFrame(step);

            const resizeObserver = new ResizeObserver(() => {{
                window.cancelAnimationFrame(animationFrame);
                applyLayout();
                animationFrame = window.requestAnimationFrame(step);
            }});
            resizeObserver.observe(root);

            window.addEventListener("beforeunload", () => {{
                window.cancelAnimationFrame(animationFrame);
                resizeObserver.disconnect();
            }});
        }})();
    </script>
    """
    return html_markup, field_height


def _format_industry_display_label(
    industry: str,
    diameter: float,
) -> str:
    if diameter < 118:
        return _abbreviate_industry_name(industry)

    max_chars = 10 if diameter < 150 else 13 if diameter < 184 else 16
    max_lines = 2 if diameter < 150 else 3
    label = shorten(industry, width=max_chars * max_lines, placeholder="...")
    label_lines = wrap(
        label,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )[:max_lines]
    return "\n".join(label_lines)


def _abbreviate_industry_name(industry: str) -> str:
    parts = [part.strip() for part in industry.split("/") if part.strip()]
    if len(parts) > 1:
        abbreviated_parts = [_abbreviate_industry_part(part) for part in parts[:2]]
        return "/".join(part for part in abbreviated_parts if part)

    return _abbreviate_industry_part(industry)


def _abbreviate_industry_part(industry_part: str) -> str:
    words = re.findall(r"[A-Za-z]+", industry_part)
    meaningful_words = [
        word
        for word in words
        if word.lower() not in {"and", "of", "the", "services", "service"}
    ]
    source_words = meaningful_words or words

    if not source_words:
        return industry_part[:5].strip()

    if len(source_words) == 1:
        word = source_words[0]
        if word.isupper() and len(word) <= 4:
            return word
        return word[:6].title()

    abbreviation = []
    for word in source_words[:3]:
        if word.isupper() and len(word) <= 4:
            abbreviation.append(word)
        else:
            abbreviation.append(word[0].upper())
    return "".join(abbreviation)


def build_group_sample_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df["group_assignment"]
        .value_counts()
        .reindex(GROUP_ORDER)
        .dropna()
        .rename(index=GROUP_LABELS)
        .reset_index()
    )
    counts.columns = ["Group", "Respondents"]
    counts["Respondents"] = counts["Respondents"].astype(int)
    return counts


def build_hypothesis_dataset(
    df: pd.DataFrame,
    outcome_column: str,
    outcome_label: str,
) -> pd.DataFrame:
    hypothesis_df = (
        df.loc[:, ["group_assignment", outcome_column]]
        .dropna(subset=[outcome_column])
        .copy()
    )
    hypothesis_df = hypothesis_df.loc[hypothesis_df["group_assignment"].isin(GROUP_ORDER)].copy()
    hypothesis_df["Group"] = hypothesis_df["group_assignment"].map(GROUP_LABELS)
    hypothesis_df[outcome_label] = hypothesis_df[outcome_column].astype(float)
    return hypothesis_df.loc[:, ["Group", outcome_label]]


def build_hypothesis_group_summary(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for group_label in ["Control", "Treatment"]:
        series = (
            hypothesis_df.loc[hypothesis_df["Group"] == group_label, outcome_label]
            .dropna()
            .astype(float)
        )
        if series.empty:
            records.append(
                {
                    "Group": group_label,
                    "Respondents": 0,
                    "Mean": None,
                    "Median": None,
                    "SD": None,
                    "IQR": None,
                }
            )
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        records.append(
            {
                "Group": group_label,
                "Respondents": int(series.count()),
                "Mean": round(series.mean(), 3),
                "Median": round(series.median(), 3),
                "SD": round(series.std(), 3),
                "IQR": round(q3 - q1, 3),
            }
        )

    return pd.DataFrame.from_records(records)


def run_directional_mann_whitney_test(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> dict[str, object] | None:
    control = (
        hypothesis_df.loc[hypothesis_df["Group"] == "Control", outcome_label]
        .dropna()
        .astype(float)
    )
    treatment = (
        hypothesis_df.loc[hypothesis_df["Group"] == "Treatment", outcome_label]
        .dropna()
        .astype(float)
    )

    if control.empty or treatment.empty:
        return None

    test_result = stats.mannwhitneyu(
        treatment,
        control,
        alternative="less",
        method="auto",
    )
    jasp_u_statistic = (len(treatment) * len(control)) - float(test_result.statistic)
    rank_biserial = ((2 * float(test_result.statistic)) / (len(treatment) * len(control))) - 1
    median_difference = float(treatment.median() - control.median())
    mean_difference = float(treatment.mean() - control.mean())
    supports_hypothesis = bool(
        float(test_result.pvalue) < 0.05 and median_difference < 0
    )

    return {
        "test_name": "Mann-Whitney U",
        "alternative": "Treatment < Control",
        "u_statistic": float(test_result.statistic),
        "jasp_u_statistic": float(jasp_u_statistic),
        "p_value": float(test_result.pvalue),
        "rank_biserial": float(rank_biserial),
        "control_n": int(control.count()),
        "treatment_n": int(treatment.count()),
        "control_mean": float(control.mean()),
        "treatment_mean": float(treatment.mean()),
        "control_median": float(control.median()),
        "treatment_median": float(treatment.median()),
        "mean_difference": float(mean_difference),
        "median_difference": float(median_difference),
        "supports_hypothesis": supports_hypothesis,
    }


def run_bayesian_independent_ttest(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> dict[str, object] | None:
    control = (
        hypothesis_df.loc[hypothesis_df["Group"] == "Control", outcome_label]
        .dropna()
        .astype(float)
    )
    treatment = (
        hypothesis_df.loc[hypothesis_df["Group"] == "Treatment", outcome_label]
        .dropna()
        .astype(float)
    )

    if control.empty or treatment.empty:
        return None

    t_test = pg.ttest(control, treatment, paired=False, alternative="two-sided")
    t_value = float(t_test.at["T_test", "T"])
    p_value = float(t_test.at["T_test", "p_val"])
    cohen_d = float(t_test.at["T_test", "cohen_d"])
    bf10 = float(t_test.at["T_test", "BF10"])
    bf01 = float("inf") if bf10 == 0 else 1 / bf10
    ci95 = str(t_test.at["T_test", "CI95"])

    return {
        "t_value": t_value,
        "p_value": p_value,
        "cohen_d": cohen_d,
        "bf10": bf10,
        "bf01": bf01,
        "ci95": ci95,
        "control_n": int(control.count()),
        "treatment_n": int(treatment.count()),
    }


def build_hypothesis_box_plot(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> go.Figure:
    figure = go.Figure()
    for group_label in ["Control", "Treatment"]:
        series = (
            hypothesis_df.loc[hypothesis_df["Group"] == group_label, outcome_label]
            .dropna()
            .astype(float)
        )
        figure.add_trace(
            go.Box(
                y=series,
                name=group_label,
                marker_color=GROUP_COLORS[group_label],
                line={"color": GROUP_COLORS[group_label]},
                fillcolor=_hex_to_rgba(GROUP_COLORS[group_label], 0.28),
                boxmean="sd",
                boxpoints="outliers",
                whiskerwidth=0.7,
                hovertemplate=(
                    f"<b>{group_label}</b><br>"
                    f"{outcome_label}: %{{y:.3f}}<extra></extra>"
                ),
            )
        )

    figure.update_layout(
        _base_plot_layout(height=380),
        title="Box Plot",
        yaxis_title=outcome_label,
        xaxis_title="Group",
    )
    figure.update_yaxes(gridcolor="rgba(17, 24, 39, 0.10)", zeroline=False)
    _add_hypothesis_group_annotations(
        figure,
        hypothesis_df,
        outcome_label,
        {"Control": "Control", "Treatment": "Treatment"},
    )
    return figure


def build_hypothesis_dot_plot(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> go.Figure:
    figure = go.Figure()
    rng = np.random.default_rng(1405)
    group_positions = {"Control": 0, "Treatment": 1}

    for group_label in ["Control", "Treatment"]:
        series = (
            hypothesis_df.loc[hypothesis_df["Group"] == group_label, outcome_label]
            .dropna()
            .astype(float)
            .to_numpy()
        )
        x_values = group_positions[group_label] + rng.uniform(-0.16, 0.16, size=len(series))
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=series,
                mode="markers",
                name=group_label,
                marker={
                    "size": 8,
                    "color": GROUP_COLORS[group_label],
                    "opacity": 0.62,
                    "line": {"color": "white", "width": 0.8},
                },
                hovertemplate=(
                    f"<b>{group_label}</b><br>"
                    f"{outcome_label}: %{{y:.3f}}<extra></extra>"
                ),
                showlegend=False,
            )
        )

        if len(series) > 0:
            median_value = float(np.median(series))
            figure.add_shape(
                type="line",
                x0=group_positions[group_label] - 0.22,
                x1=group_positions[group_label] + 0.22,
                y0=median_value,
                y1=median_value,
                line={"color": GROUP_COLORS[group_label], "width": 3},
            )

    figure.update_layout(
        _base_plot_layout(height=380),
        title="Dot Plot",
        yaxis_title=outcome_label,
        xaxis={
            "title": "Group",
            "tickmode": "array",
            "tickvals": [0, 1],
            "ticktext": ["Control", "Treatment"],
            "range": [-0.5, 1.5],
            "fixedrange": True,
        },
    )
    figure.update_yaxes(gridcolor="rgba(17, 24, 39, 0.10)", zeroline=False)
    _add_hypothesis_group_annotations(
        figure,
        hypothesis_df,
        outcome_label,
        {"Control": 0, "Treatment": 1},
    )
    return figure


def build_hypothesis_raincloud_plot(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> go.Figure:
    figure = go.Figure()

    for group_label, side, point_position in [
        ("Control", "negative", -0.75),
        ("Treatment", "positive", 0.75),
    ]:
        series = (
            hypothesis_df.loc[hypothesis_df["Group"] == group_label, outcome_label]
            .dropna()
            .astype(float)
        )
        figure.add_trace(
            go.Violin(
                x=[group_label] * len(series),
                y=series,
                name=group_label,
                legendgroup=group_label,
                scalegroup=group_label,
                side=side,
                width=0.95,
                spanmode="hard",
                fillcolor=_hex_to_rgba(GROUP_COLORS[group_label], 0.24),
                line={"color": GROUP_COLORS[group_label], "width": 1.5},
                box_visible=True,
                meanline_visible=False,
                points="all",
                pointpos=point_position,
                jitter=0.06,
                marker={"size": 5, "opacity": 0.42, "color": GROUP_COLORS[group_label]},
                hovertemplate=(
                    f"<b>{group_label}</b><br>"
                    f"{outcome_label}: %{{y:.3f}}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    figure.update_layout(
        _base_plot_layout(height=440),
        title="Raincloud Plot",
        yaxis_title=outcome_label,
        xaxis_title="Group",
        violingap=0.16,
        violinmode="overlay",
    )
    figure.update_yaxes(gridcolor="rgba(17, 24, 39, 0.10)", zeroline=False)
    _add_hypothesis_group_annotations(
        figure,
        hypothesis_df,
        outcome_label,
        {"Control": "Control", "Treatment": "Treatment"},
    )
    return figure


def build_h1_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_dataset(df, "oc_affective_mean", "Affective Commitment")


def build_h1_group_summary(h1_df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_group_summary(h1_df, "Affective Commitment")


def run_h1_mann_whitney_test(h1_df: pd.DataFrame) -> dict[str, object] | None:
    return run_directional_mann_whitney_test(h1_df, "Affective Commitment")


def build_h1_box_plot(h1_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_box_plot(h1_df, "Affective Commitment")


def build_h1_dot_plot(h1_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_dot_plot(h1_df, "Affective Commitment")


def build_h1_raincloud_plot(h1_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_raincloud_plot(h1_df, "Affective Commitment")


def build_h2_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_dataset(df, "oc_normative_mean", "Normative Commitment")


def build_h2_group_summary(h2_df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_group_summary(h2_df, "Normative Commitment")


def run_h2_mann_whitney_test(h2_df: pd.DataFrame) -> dict[str, object] | None:
    return run_directional_mann_whitney_test(h2_df, "Normative Commitment")


def build_h2_box_plot(h2_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_box_plot(h2_df, "Normative Commitment")


def build_h2_dot_plot(h2_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_dot_plot(h2_df, "Normative Commitment")


def build_h2_raincloud_plot(h2_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_raincloud_plot(h2_df, "Normative Commitment")


def build_h3_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_dataset(df, "oc_continuance_mean", "Continuance Commitment")


def build_h3_group_summary(h3_df: pd.DataFrame) -> pd.DataFrame:
    return build_hypothesis_group_summary(h3_df, "Continuance Commitment")


def run_h3_mann_whitney_test(h3_df: pd.DataFrame) -> dict[str, object] | None:
    return run_directional_mann_whitney_test(h3_df, "Continuance Commitment")


def run_h3_bayesian_ttest(h3_df: pd.DataFrame) -> dict[str, object] | None:
    return run_bayesian_independent_ttest(h3_df, "Continuance Commitment")


def build_h3_box_plot(h3_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_box_plot(h3_df, "Continuance Commitment")


def build_h3_dot_plot(h3_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_dot_plot(h3_df, "Continuance Commitment")


def build_h3_raincloud_plot(h3_df: pd.DataFrame) -> go.Figure:
    return build_hypothesis_raincloud_plot(h3_df, "Continuance Commitment")


def build_h4a_regression_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return _build_moderation_regression_dataset(
        df,
        outcome_column="oc_affective_mean",
        outcome_label="Affective Commitment",
    )


def build_h4b_regression_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return _build_moderation_regression_dataset(
        df,
        outcome_column="oc_normative_mean",
        outcome_label="Normative Commitment",
    )


def build_h4c_regression_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return _build_moderation_regression_dataset(
        df,
        outcome_column="oc_continuance_mean",
        outcome_label="Continuance Commitment",
    )


def _build_moderation_regression_dataset(
    df: pd.DataFrame,
    *,
    outcome_column: str,
    outcome_label: str,
) -> pd.DataFrame:
    selected_columns = [outcome_column, *[column for column in MODERATION_REGRESSION_COLUMNS if column != outcome_column]]
    regression_df = df.loc[:, selected_columns].copy()
    regression_df["gender_cat"] = regression_df["gender_cat"].astype(str).str.strip()
    regression_df = regression_df.loc[regression_df["gender_cat"] != ""].copy()

    numeric_columns = [
        outcome_column,
        "job_satisfaction_mean",
        "Irresponsibility Index",
        "age_years_num",
        "tenure_years_num",
    ]
    for column in numeric_columns:
        regression_df[column] = pd.to_numeric(regression_df[column], errors="coerce")

    regression_df = regression_df.dropna(subset=selected_columns).copy()
    if regression_df.empty:
        return regression_df

    regression_df[outcome_label] = regression_df[outcome_column].astype(float)
    regression_df["Job Satisfaction"] = regression_df["job_satisfaction_mean"].astype(float)
    regression_df["Age"] = regression_df["age_years_num"].astype(float)
    regression_df["Tenure"] = regression_df["tenure_years_num"].astype(float)
    regression_df["Gender"] = regression_df["gender_cat"].astype(str)
    regression_df["Centered Irresponsibility Index"] = (
        regression_df["Irresponsibility Index"] - regression_df["Irresponsibility Index"].mean()
    )
    regression_df["Centered Job Satisfaction"] = (
        regression_df["Job Satisfaction"] - regression_df["Job Satisfaction"].mean()
    )
    regression_df["Job Satisfaction x Irresponsibility Index Interaction"] = (
        regression_df["Centered Job Satisfaction"]
        * regression_df["Centered Irresponsibility Index"]
    )

    return regression_df.loc[
        :,
        [
            outcome_label,
            "Age",
            "Tenure",
            "Gender",
            "Irresponsibility Index",
            "Job Satisfaction",
            "Centered Irresponsibility Index",
            "Centered Job Satisfaction",
            "Job Satisfaction x Irresponsibility Index Interaction",
        ],
    ]


def run_h4a_hierarchical_regression(df: pd.DataFrame) -> dict[str, object] | None:
    return _run_moderation_hierarchical_regression(
        df,
        outcome_column="oc_affective_mean",
        outcome_label="Affective Commitment",
    )


def run_h4b_hierarchical_regression(df: pd.DataFrame) -> dict[str, object] | None:
    return _run_moderation_hierarchical_regression(
        df,
        outcome_column="oc_normative_mean",
        outcome_label="Normative Commitment",
    )


def run_h4c_hierarchical_regression(df: pd.DataFrame) -> dict[str, object] | None:
    return _run_moderation_hierarchical_regression(
        df,
        outcome_column="oc_continuance_mean",
        outcome_label="Continuance Commitment",
    )


def _run_moderation_hierarchical_regression(
    df: pd.DataFrame,
    *,
    outcome_column: str,
    outcome_label: str,
) -> dict[str, object] | None:
    regression_df = _build_moderation_regression_dataset(
        df,
        outcome_column=outcome_column,
        outcome_label=outcome_label,
    )
    if regression_df.empty:
        return None

    design_df, gender_dummy_columns, gender_reference, predictor_labels = (
        _prepare_moderation_design_matrix(regression_df, outcome_label=outcome_label)
    )
    outcome = design_df[outcome_label]
    if outcome.nunique(dropna=True) <= 1:
        return None

    model_specs = [
        ("M0", []),
        ("M1", ["Age", "Tenure", *gender_dummy_columns]),
        ("M2", ["Age", "Tenure", *gender_dummy_columns, "Centered Irresponsibility Index"]),
        (
            "M3",
            [
                "Age",
                "Tenure",
                *gender_dummy_columns,
                "Centered Irresponsibility Index",
                "Centered Job Satisfaction",
                "Job Satisfaction x Irresponsibility Index Interaction",
            ],
        ),
    ]

    model_summary_records: list[dict[str, object]] = []
    coefficient_records: list[dict[str, object]] = []
    dropped_predictors_by_model: dict[str, list[str]] = {}
    fitted_models: dict[str, sm.regression.linear_model.RegressionResultsWrapper] = {}
    predictors_by_model: dict[str, list[str]] = {}
    previous_r_squared = 0.0
    outcome_sd = outcome.std(ddof=1)

    for model_name, requested_predictors in model_specs:
        valid_predictors, dropped_predictors = _get_valid_moderation_predictors(
            design_df,
            requested_predictors,
        )
        dropped_predictors_by_model[model_name] = [
            predictor_labels[predictor] for predictor in dropped_predictors
        ]
        predictors_by_model[model_name] = valid_predictors

        design_matrix = pd.DataFrame(index=design_df.index)
        if valid_predictors:
            design_matrix = design_df.loc[:, valid_predictors].copy()
        design_matrix = sm.add_constant(design_matrix, has_constant="add")

        model = sm.OLS(outcome, design_matrix).fit()
        fitted_models[model_name] = model
        r_squared = float(max(model.rsquared, 0.0))
        rmse = float(np.sqrt(np.mean(np.square(model.resid)))) if len(model.resid) else np.nan
        model_summary_records.append(
            {
                "Model": model_name,
                "R": round(float(np.sqrt(r_squared)), 3),
                "R Squared": round(r_squared, 3),
                "RMSE": round(rmse, 3),
                "Model p": (
                    np.nan
                    if model_name == "M0" or np.isnan(model.f_pvalue)
                    else round(float(model.f_pvalue), 3)
                ),
                "Delta R Squared": round(r_squared - previous_r_squared, 3)
                if model_name != "M0"
                else 0.0,
            }
        )

        for term in model.params.index:
            standardized_beta = np.nan
            if term != "const" and outcome_sd and not np.isnan(outcome_sd):
                predictor_sd = design_df[term].std(ddof=1)
                if predictor_sd and not np.isnan(predictor_sd):
                    standardized_beta = float(model.params[term] * (predictor_sd / outcome_sd))

            coefficient_records.append(
                {
                    "Model": model_name,
                    "Predictor": predictor_labels.get(term, term),
                    "B": round(float(model.params[term]), 3),
                    "Beta": np.nan if np.isnan(standardized_beta) else round(standardized_beta, 3),
                    "SE": round(float(model.bse[term]), 3),
                    "t": round(float(model.tvalues[term]), 3),
                    "p": round(float(model.pvalues[term]), 3),
                }
            )

        previous_r_squared = r_squared

    return {
        "regression_df": regression_df,
        "model_summary": pd.DataFrame.from_records(model_summary_records),
        "coefficient_table": pd.DataFrame.from_records(coefficient_records),
        "m3_coefficient_table": (
            pd.DataFrame.from_records(coefficient_records)
            .loc[lambda table: table["Model"] == "M3"]
            .reset_index(drop=True)
        ),
        "models": fitted_models,
        "predictors_by_model": predictors_by_model,
        "design_df": design_df,
        "outcome_column": outcome_column,
        "outcome_label": outcome_label,
        "gender_reference": gender_reference,
        "job_satisfaction_mean": float(regression_df["Job Satisfaction"].mean()),
        "job_satisfaction_sd": float(regression_df["Centered Job Satisfaction"].std(ddof=1)),
        "irresponsibility_mean": float(regression_df["Irresponsibility Index"].mean()),
        "respondents": int(len(regression_df)),
        "dropped_predictors_by_model": dropped_predictors_by_model,
    }


def build_h4a_simple_slopes_plot(
    regression_result: dict[str, object],
) -> tuple[go.Figure, pd.DataFrame] | None:
    return _build_moderation_simple_slopes_plot(regression_result)


def build_h4b_simple_slopes_plot(
    regression_result: dict[str, object],
) -> tuple[go.Figure, pd.DataFrame] | None:
    return _build_moderation_simple_slopes_plot(regression_result)


def build_h4c_simple_slopes_plot(
    regression_result: dict[str, object],
) -> tuple[go.Figure, pd.DataFrame] | None:
    return _build_moderation_simple_slopes_plot(regression_result)


def _build_moderation_simple_slopes_plot(
    regression_result: dict[str, object],
) -> tuple[go.Figure, pd.DataFrame] | None:
    required_predictors = {
        "Centered Irresponsibility Index",
        "Centered Job Satisfaction",
        "Job Satisfaction x Irresponsibility Index Interaction",
    }
    m3_predictors = set(regression_result["predictors_by_model"].get("M3", []))
    if not required_predictors.issubset(m3_predictors):
        return None

    m3_model = regression_result["models"]["M3"]
    design_df = regression_result["design_df"]
    centered_ir = design_df["Centered Irresponsibility Index"].astype(float)
    ir_grid = np.linspace(centered_ir.min(), centered_ir.max(), 120)
    outcome_label = str(regression_result["outcome_label"])

    centered_js_sd = float(regression_result["job_satisfaction_sd"])
    js_levels = [
        ("Low Job Satisfaction (-1 SD)", -centered_js_sd, "#8d6e63"),
        ("Mean Job Satisfaction", 0.0, "#127475"),
        ("High Job Satisfaction (+1 SD)", centered_js_sd, "#dd6b20"),
    ]

    base_row = {
        "Age": float(design_df["Age"].mean()),
        "Tenure": float(design_df["Tenure"].mean()),
        "Centered Irresponsibility Index": 0.0,
        "Centered Job Satisfaction": 0.0,
        "Job Satisfaction x Irresponsibility Index Interaction": 0.0,
    }
    for predictor in regression_result["predictors_by_model"].get("M3", []):
        if predictor.startswith("Gender_"):
            base_row[predictor] = 0.0

    prediction_frames: list[pd.DataFrame] = []
    slope_records: list[dict[str, object]] = []

    for label, centered_js_value, color in js_levels:
        prediction_frame = pd.DataFrame({"const": np.ones(len(ir_grid))})
        for predictor in regression_result["predictors_by_model"]["M3"]:
            if predictor == "Centered Irresponsibility Index":
                prediction_frame[predictor] = ir_grid
            elif predictor == "Centered Job Satisfaction":
                prediction_frame[predictor] = centered_js_value
            elif predictor == "Job Satisfaction x Irresponsibility Index Interaction":
                prediction_frame[predictor] = ir_grid * centered_js_value
            else:
                prediction_frame[predictor] = base_row.get(predictor, 0.0)

        prediction_frame = prediction_frame.loc[:, m3_model.model.exog_names]
        prediction_summary = m3_model.get_prediction(prediction_frame).summary_frame(alpha=0.05)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "Centered Irresponsibility Index": ir_grid,
                    "Predicted Affective Commitment": prediction_summary["mean"].to_numpy(),
                    "CI Lower": prediction_summary["mean_ci_lower"].to_numpy(),
                    "CI Upper": prediction_summary["mean_ci_upper"].to_numpy(),
                    "Slope Label": label,
                    "Centered Job Satisfaction": centered_js_value,
                    "Color": color,
                }
            )
        )

        slope_value = (
            float(m3_model.params.get("Centered Irresponsibility Index", 0.0))
            + float(m3_model.params.get("Job Satisfaction x Irresponsibility Index Interaction", 0.0))
            * centered_js_value
        )
        slope_records.append(
            {
                "Slope": label,
                "Centered Job Satisfaction": round(centered_js_value, 3),
                f"IR Effect on {outcome_label}": round(slope_value, 3),
            }
        )

    plot_df = pd.concat(prediction_frames, ignore_index=True)
    figure = go.Figure()

    for label, _, color in js_levels:
        line_df = plot_df.loc[plot_df["Slope Label"] == label].copy()
        figure.add_trace(
            go.Scatter(
                x=line_df["Centered Irresponsibility Index"],
                y=line_df["CI Upper"],
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=line_df["Centered Irresponsibility Index"],
                y=line_df["CI Lower"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_hex_to_rgba(color, 0.12),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=line_df["Centered Irresponsibility Index"],
                y=line_df["Predicted Affective Commitment"],
                mode="lines",
                name=label,
                line={"color": color, "width": 3},
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Centered IR Index: %{x:.3f}<br>"
                    f"Predicted {outcome_label}: %{{y:.3f}}<extra></extra>"
                ),
            )
        )
        end_point = line_df.iloc[-1]
        figure.add_annotation(
            x=float(end_point["Centered Irresponsibility Index"]),
            y=float(end_point["Predicted Affective Commitment"]),
            xanchor="left",
            yanchor="middle",
            xshift=10,
            text=label.replace(" Job Satisfaction", "").replace("Mean Job Satisfaction", "Mean JS"),
            showarrow=False,
            font={"size": 11, "color": "#111827"},
            bgcolor=_hex_to_rgba("ffffff", 0.82),
            bordercolor=color,
            borderwidth=1.2,
            borderpad=5,
        )

    figure.update_layout(
        _base_plot_layout(height=560),
        title="Simple Slopes Plot",
        yaxis_title=_moderation_predicted_axis_label(outcome_label),
        xaxis_title="Centered IR Index",
        showlegend=True,
        margin={"l": 24, "r": 152, "t": 88, "b": 24},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#111827"},
        },
    )
    figure.update_xaxes(
        gridcolor="rgba(17, 24, 39, 0.10)",
        tickfont={"color": "#111827"},
        title_font={"color": "#111827"},
    )
    figure.update_yaxes(
        gridcolor="rgba(17, 24, 39, 0.10)",
        zeroline=False,
        tickfont={"color": "#111827"},
        title_font={"color": "#111827"},
    )

    return figure, pd.DataFrame.from_records(slope_records)


def _base_plot_layout(height: int) -> dict[str, object]:
    return {
        "height": height,
        "margin": {"l": 16, "r": 16, "t": 88, "b": 16},
        "paper_bgcolor": "#f7f4ea",
        "plot_bgcolor": "rgba(255,255,255,0.60)",
        "font": {"color": "#111827"},
        "title": {"x": 0.02, "font": {"size": 20, "color": "#111827"}},
        "showlegend": False,
    }


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    normalized = hex_color.lstrip("#")
    red = int(normalized[0:2], 16)
    green = int(normalized[2:4], 16)
    blue = int(normalized[4:6], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _add_hypothesis_group_annotations(
    figure: go.Figure,
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
    x_positions: dict[str, str | int | float],
) -> None:
    for annotation_record in _build_hypothesis_annotation_records(hypothesis_df, outcome_label):
        group_label = annotation_record["group"]
        figure.add_annotation(
            x=x_positions[group_label],
            y=1.05,
            xref="x",
            yref="paper",
            text=(
                f"{group_label}<br>"
                f"Mean {annotation_record['mean']:.3f}<br>"
                f"Median {annotation_record['median']:.3f}<br>"
                f"n={annotation_record['respondents']}"
            ),
            showarrow=False,
            align="center",
            borderpad=6,
            bgcolor=GROUP_COLORS[group_label],
            bordercolor="rgba(255,255,255,0.96)",
            borderwidth=1.5,
            font={"size": 11, "color": "#fdfbf5"},
            opacity=0.97,
        )


def _build_hypothesis_annotation_records(
    hypothesis_df: pd.DataFrame,
    outcome_label: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for group_label in ["Control", "Treatment"]:
        series = (
            hypothesis_df.loc[hypothesis_df["Group"] == group_label, outcome_label]
            .dropna()
            .astype(float)
        )
        if series.empty:
            continue

        records.append(
            {
                "group": group_label,
                "respondents": int(series.count()),
                "mean": float(series.mean()),
                "median": float(series.median()),
            }
        )

    return records


def _prepare_moderation_design_matrix(
    regression_df: pd.DataFrame,
    *,
    outcome_label: str,
) -> tuple[pd.DataFrame, list[str], str, dict[str, str]]:
    gender_categories = sorted(
        regression_df["Gender"].dropna().unique().tolist(),
        key=_moderation_gender_sort_key,
    )
    gender_reference = gender_categories[0]
    gender_categorical = pd.Categorical(
        regression_df["Gender"],
        categories=gender_categories,
        ordered=True,
    )
    gender_series = pd.Series(gender_categorical, index=regression_df.index)
    gender_dummies = pd.get_dummies(
        gender_series,
        prefix="Gender",
        drop_first=True,
        dtype=float,
    )
    gender_dummy_columns = gender_dummies.columns.tolist()

    design_df = pd.concat(
        [
            regression_df.loc[
                :,
                [
                    outcome_label,
                    "Age",
                    "Tenure",
                    "Centered Irresponsibility Index",
                    "Centered Job Satisfaction",
                    "Job Satisfaction x Irresponsibility Index Interaction",
                ],
            ],
            gender_dummies,
        ],
        axis=1,
    )

    predictor_labels = {
        "const": "Intercept",
        "Age": "Age",
        "Tenure": "Tenure",
        "Centered Irresponsibility Index": "Centered Irresponsibility Index",
        "Centered Job Satisfaction": "Centered Job Satisfaction",
        "Job Satisfaction x Irresponsibility Index Interaction": "Job Satisfaction x Irresponsibility Index Interaction",
    }
    for column in gender_dummy_columns:
        gender_level = column.split("_", 1)[1]
        predictor_labels[column] = f"Gender: {gender_level} vs {gender_reference}"

    return design_df, gender_dummy_columns, str(gender_reference), predictor_labels


def _get_valid_moderation_predictors(
    design_df: pd.DataFrame,
    requested_predictors: list[str],
) -> tuple[list[str], list[str]]:
    valid_predictors: list[str] = []
    dropped_predictors: list[str] = []

    for predictor in requested_predictors:
        series = design_df[predictor]
        if series.nunique(dropna=True) <= 1:
            dropped_predictors.append(predictor)
            continue
        valid_predictors.append(predictor)

    return valid_predictors, dropped_predictors


def _moderation_predicted_axis_label(outcome_label: str) -> str:
    if outcome_label == "Affective Commitment":
        return "Predicted Affective Commitment (AC Aggregate)"
    return f"Predicted {outcome_label}"


def _moderation_gender_sort_key(value: object) -> tuple[int, float | str]:
    text = str(value)
    try:
        return (0, float(text))
    except ValueError:
        return (1, text)
