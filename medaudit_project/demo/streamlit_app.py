"""MedAudit public showcase of reviewed, precomputed synthetic audit snapshots.

Run from the repository root:
    streamlit run medaudit_project/demo/streamlit_app.py

No Ollama, LangGraph inference, or pickle loading is performed here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
CASES_DIR = DEMO_DIR / "demo_cases"
BILLING_CSV = (
    PROJECT_DIR / "data/processed/synthea/billing/billing_evidence.csv"
)
PREDICTIONS_CSV = (
    PROJECT_DIR / "data/processed/synthea/audit/synthea_ml_predictions.csv"
)

st.set_page_config(
    page_title="MedAudit | Interactive Showcase",
    page_icon="🏥",
    layout="wide",
)


def number(value):
    """Return a finite float, or None when evidence is absent/invalid."""
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percent(value):
    parsed = number(value)
    return f"{parsed:.1%}" if parsed is not None else "Not available"


def yes_no(value):
    if value is True:
        return "Yes"
    if value is False:
        return "No"
    return "Unknown"


def metric_ratio(value):
    parsed = number(value)
    return f"{parsed:,.2f}×" if parsed is not None else "Not available"


@st.cache_data(show_spinner=False)
def load_population():
    """Join synthetic encounter billing ratios to saved ML scores by encounter ID."""
    bill = pd.read_csv(
        BILLING_CSV,
        usecols=["Id", "CLAIM_COST_DEVIATION", "ENCOUNTERCLASS"],
    )
    scores = pd.read_csv(
        PREDICTIONS_CSV,
        usecols=["Id", "ML_RISK_SCORE"],
    )
    population = bill.merge(scores, on="Id", how="inner", validate="one_to_one")
    population["CLAIM_COST_DEVIATION"] = pd.to_numeric(
        population["CLAIM_COST_DEVIATION"], errors="coerce"
    )
    population["ML_RISK_SCORE"] = pd.to_numeric(
        population["ML_RISK_SCORE"], errors="coerce"
    )
    population = population.dropna(
        subset=["CLAIM_COST_DEVIATION", "ML_RISK_SCORE"]
    )
    population = population.loc[
        (population["CLAIM_COST_DEVIATION"] > 0)
        & population["ML_RISK_SCORE"].between(0, 1)
    ].copy()
    return population


def show_documentation_graphs(clinical):
    st.markdown("#### Clinical documentation")
    fields = [
        ("Procedure reason coverage", "procedure_reason_coverage"),
        ("Processed evidence completeness", "processed_evidence_completeness_score"),
    ]
    for title, field in fields:
        value = number(clinical.get(field))
        st.write(f"**{title}:** {percent(value)}")
        if value is not None and 0 <= value <= 1:
            st.progress(value)
        else:
            st.caption("Documentation metric unavailable or outside the expected range.")
    st.caption(
        "These bars describe how much supporting documentation is recorded, "
        "not the probability of compliance."
    )


def show_risk_chart(ml):
    st.markdown("#### ML mismatch risk vs. flag threshold")
    score = number(ml.get("ml_mismatch_probability"))
    threshold = number(ml.get("threshold_used"))
    if score is None or threshold is None:
        st.info("No ML score/threshold available for this case.")
        return

    chart_data = pd.DataFrame(
        {
            "Measure": ["Model risk score", "Configured flag threshold"],
            "Percent": [100 * score, 100 * threshold],
        }
    )
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Percent:Q", title="Percent", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y(
                "Measure:N",
                title=None,
                sort=["Model risk score", "Configured flag threshold"],
            ),
            tooltip=["Measure:N", alt.Tooltip("Percent:Q", format=".2f")],
        )
        .properties(height=110)
    )
    st.altair_chart(chart, use_container_width=True)
    if score >= threshold:
        st.warning(
            f"The model score ({score:.1%}) exceeds the configured threshold "
            f"({threshold:.1%}). This is a screening flag, not proof of a violation."
        )
    else:
        st.info("The model score is below the configured flagging threshold.")


def show_billing_chart(billing):
    st.markdown("#### Procedure cost compared with the encounter-class median")
    ratio = number(billing.get("procedure_cost_to_class_median_ratio"))
    if ratio is None or ratio < 0:
        st.info("Billing ratio unavailable for this case.")
        return
    chart_data = pd.DataFrame(
        {
            "Measure": ["Class median (reference)", "Selected encounter"],
            "Multiple of median": [1.0, ratio],
        }
    )
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Multiple of median:Q", title="Ratio (× class median)"),
            y=alt.Y(
                "Measure:N", title=None,
                sort=["Class median (reference)", "Selected encounter"],
            ),
            tooltip=["Measure:N", alt.Tooltip("Multiple of median:Q", format=".2f")],
        )
        .properties(height=110)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "The reference is 1× by definition. A large ratio warrants investigation; "
        "it is not a confirmed overbilling amount."
    )


def show_population_charts(encounter_id):
    st.markdown("#### How this case compares with the synthetic population")
    try:
        population = load_population()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.info(f"Population charts unavailable: {type(exc).__name__}. ")
        return

    if population.empty:
        st.info("No comparable population rows are available.")
        return

    selected = population.loc[population["Id"] == encounter_id]
    st.caption(
        f"Based on {len(population):,} synthetic encounters in the team's processed "
        "billing-evidence and saved-ML-predictions datasets. "
        "The two datasets are matched by encounter ID."
    )

    st.markdown("**Histogram — distribution of saved ML risk scores**")
    histogram = (
        alt.Chart(population)
        .mark_bar()
        .encode(
            x=alt.X(
                "ML_RISK_SCORE:Q",
                bin=alt.Bin(maxbins=25),
                title="ML risk score (0–1)",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("count():Q", title="Number of encounters"),
            tooltip=[alt.Tooltip("count():Q", title="Encounter count")],
        )
        .properties(height=250)
    )
    if not selected.empty:
        marker = (
            alt.Chart(selected)
            .mark_rule(color="#E45756", strokeWidth=3)
            .encode(
                x="ML_RISK_SCORE:Q",
                tooltip=[alt.Tooltip("ML_RISK_SCORE:Q", format=".3f")],
            )
        )
        histogram = histogram + marker
    st.altair_chart(histogram, use_container_width=True)
    st.caption("The vertical red line identifies the selected encounter, when present.")

    st.markdown("**Scatter plot — model risk vs. billing-cost ratio**")
    scatter = (
        alt.Chart(population)
        .mark_circle(size=50, opacity=0.3)
        .encode(
            x=alt.X("ML_RISK_SCORE:Q", title="Saved ML mismatch risk score"),
            y=alt.Y(
                "CLAIM_COST_DEVIATION:Q",
                title="Procedure cost / class median (×, log scale)",
                scale=alt.Scale(type="log"),
            ),
            tooltip=[
                alt.Tooltip("ML_RISK_SCORE:Q", title="Risk score", format=".3f"),
                alt.Tooltip("CLAIM_COST_DEVIATION:Q", title="Billing ratio", format=".2f"),
                alt.Tooltip("ENCOUNTERCLASS:N", title="Encounter class"),
            ],
        )
        .properties(height=325)
    )
    if not selected.empty:
        selected_marker = (
            alt.Chart(selected)
            .mark_circle(size=250, color="#E45756", opacity=1)
            .encode(
                x="ML_RISK_SCORE:Q",
                y="CLAIM_COST_DEVIATION:Q",
                tooltip=[
                    alt.Tooltip("ML_RISK_SCORE:Q", title="Selected ML score", format=".3f"),
                    alt.Tooltip("CLAIM_COST_DEVIATION:Q", title="Selected billing ratio", format=".2f"),
                ],
            )
        )
        scatter = scatter + selected_marker
    st.altair_chart(scatter.interactive(), use_container_width=True)
    st.caption(
        "Each point is a synthetic encounter. The red point is the selected case "
        "(when found). The vertical axis uses a logarithmic scale to show large "
        "and small ratios together. Correlation does not establish misconduct."
    )


def show_decision(data):
    status = str(data.get("lifecycle_status") or "Status unavailable")
    st.markdown("### Human review outcome")
    if "APPROVED" in status.upper():
        st.success(status)
    elif "INCONCLUSIVE" in status.upper() or "REJECT" in status.upper():
        st.warning(status)
    else:
        st.info(status)
    if data.get("demo_notice"):
        st.caption(str(data["demo_notice"]))
    st.caption(
        "Automated validation checks consistency against the saved evidence; "
        "it does not replace the human decision or certify compliance."
    )


# -----------------------------------------------------------------------------
# Main application
# -----------------------------------------------------------------------------
st.title("🏥 MedAudit")
st.subheader("Healthcare Compliance Audit — Interactive Showcase")
st.info(
    "Precomputed results from synthetic healthcare encounters. No live AI audit is "
    "run on this site. This showcase is not a compliance certification."
)

case_paths = sorted(CASES_DIR.glob("*.json"))
if not case_paths:
    st.error(f"No saved demonstration cases found in {CASES_DIR}.")
    st.stop()

labels = {}
for path in case_paths:
    try:
        details = json.loads(path.read_text(encoding="utf-8"))
        labels[path] = str(details.get("label") or path.stem.replace("_", " ").title())
    except (OSError, ValueError):
        labels[path] = path.stem.replace("_", " ").title()

chosen = st.sidebar.selectbox(
    "Select an audit case", case_paths, format_func=lambda path: labels[path]
)
try:
    data = json.loads(chosen.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    st.error(f"Cannot read the selected case: {exc}")
    st.stop()

st.header(data.get("label") or "Saved Audit")
encounter_id = str(data.get("encounter_id") or "Unknown")
st.caption(f"Synthetic encounter ID: {encounter_id}")
show_decision(data)

clinical = data.get("clinical_evidence_summary") or {}
billing = data.get("billing_evidence_summary") or {}
ml = data.get("ml_risk_summary") or {}
validation = data.get("validation") or {}

c1, c2, c3 = st.columns(3)
c1.metric("Clinical mismatch", yes_no(clinical.get("clinical_mismatch")))
c2.metric(
    "Billing cost ratio",
    metric_ratio(billing.get("procedure_cost_to_class_median_ratio")),
)
c3.metric("ML mismatch risk", percent(ml.get("ml_mismatch_probability")))

st.divider()
evidence_tab, assessment_tab, report_tab = st.tabs(
    ["🔎 Evidence", "🧠 AI Assessment", "📄 Final Report & Charts"]
)

with evidence_tab:
    st.subheader("Structured evidence collected by MedAudit")
    st.write("**Clinical evidence**")
    st.json(clinical)
    st.write("**Billing evidence**")
    st.json(billing)
    st.write("**ML supporting evidence**")
    st.json(ml)
    st.write("**Policy retrieval candidates**")
    st.json(data.get("policy_candidates") or [])
    st.caption(
        "Policy retrieval finds candidate excerpts; applicability has not been "
        "independently verified unless expressly recorded."
    )

with assessment_tab:
    st.subheader("Original saved AI assessment")
    st.info(
        "This is the actual saved model output, not a newly generated response. "
        "Treat assumptions and interpretations as claims requiring human review."
    )
    versions = data.get("assessment_versions") or []
    if not versions:
        st.warning("No assessment was saved for this case.")
    for i, version in enumerate(versions, start=1):
        with st.expander(f"Assessment {i}", expanded=(i == 1)):
            if isinstance(version, str):
                st.markdown(version)
            else:
                st.json(version)
    completeness = number(clinical.get("processed_evidence_completeness_score"))
    if completeness is not None and completeness < 1:
        st.warning(
            "The structured evidence is incomplete. Any AI assumption that the "
            "record is complete should be treated as unverified."
        )
    st.subheader("Automated validation result")
    if validation.get("passed") is True:
        st.success("Passed the implemented evidence-consistency checks")
    else:
        st.warning("Validation not passed or unavailable")
    for issue in validation.get("issues") or []:
        st.write(f"- {issue}")

with report_tab:
    st.header("Audit report — visual summary")
    show_decision(data)

    st.markdown("### 1. Clinical and model indicators")
    show_documentation_graphs(clinical)
    show_risk_chart(ml)

    st.markdown("### 2. Billing comparison")
    show_billing_chart(billing)

    st.markdown("### 3. Population-level context")
    show_population_charts(encounter_id)

    st.markdown("### 4. Policy retrieval and limitations")
    policies = data.get("policy_candidates") or []
    if policies:
        for candidate in policies:
            st.write(
                f"**Policy {candidate.get('expected_policy_id', 'N/A')}** — "
                f"{candidate.get('topic', 'Unspecified topic')}"
            )
            st.caption(
                f"Retrieval status: {candidate.get('status', 'Unknown')}; "
                f"applicability verified: {yes_no(candidate.get('applicability_verified'))}"
            )
    else:
        st.caption("No policy candidates are recorded in this export.")

    st.markdown("### 5. Original report and downloads")
    report_path = chosen.with_suffix(".md")
    if report_path.exists():
        report_text = report_path.read_text(encoding="utf-8")
        with st.expander("Read the complete original audit report", expanded=False):
            st.markdown(report_text)
        st.download_button(
            "📥 Download original Markdown report",
            data=report_text,
            file_name=report_path.name,
            mime="text/markdown",
        )
    else:
        st.warning("The corresponding Markdown report is missing.")
    st.download_button(
        "📥 Download structured audit JSON",
        data=json.dumps(data, ensure_ascii=False, indent=2),
        file_name=chosen.name,
        mime="application/json",
    )
    st.caption(
        "Charts in this dashboard are interactive and are not embedded in the "
        "downloadable Markdown report. A chart-inclusive PDF would require "
        "a separate export feature."
    )

st.divider()
st.caption(
    "MedAudit | Synthetic, precomputed educational showcase | "
    "Full Ollama-powered agent is maintained separately in the repository."
)
