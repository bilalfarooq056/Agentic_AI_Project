
from langchain_core.tools import tool
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

CLINICAL_EVIDENCE_PATH = (
    BASE_DIR / "data" / "processed"
    / "synthea" / "clinical" / "clinical_evidence.csv"
)

_clinical_df = pd.read_csv(CLINICAL_EVIDENCE_PATH)


# Regular Python helper — NO @tool decorator
def optional_float(value):
    """Return None for missing numeric evidence."""
    if pd.isna(value):
        return None
    return float(value)


# Only the clinical evidence function is a LangChain tool
@tool
def get_clinical_evidence(encounter_id: str) -> dict:

    """
    Use this tool when you need to verify whether the billed procedures
    for an encounter are clinically justified by the diagnoses and reasons
    documented for that encounter.
    Do NOT use this for cost or dollar-amount checks — use
    get_billing_evidence for that instead.

    Args:
        encounter_id: The unique encounter ID to look up.

    Returns:
        A dictionary with clinical evidence fields (clinical_mismatch,
        evidence_status, relationship scores, etc.), or an error message
        if the encounter_id is not found.
    """
    matches = _clinical_df[_clinical_df["Id"] == encounter_id]
    if matches.empty:
        return {"error": f"No clinical evidence found for encounter {encounter_id}."}

    record = matches.iloc[0]
    return {
        "encounter_id": str(record["Id"]),
        "encounter_class": str(record["ENCOUNTERCLASS"]),
        "num_diagnoses": int(record["NUM_DIAGNOSES"]),
        "num_procedures": int(record["NUM_PROCEDURES"]),
        "evidence_status": str(record["EVIDENCE_STATUS"]),
        "procedure_reason_coverage": float(record["PROCEDURE_REASON_COVERAGE"]),
        "procedure_median_ratio": float(record["PROCEDURE_MEDIAN_RATIO"]),
        "reason_matches_diagnosis": bool(record["REASON_MATCHES_DIAGNOSIS"]),
        "evidence_completeness_score": float(record["EVIDENCE_COMPLETENESS_SCORE"]),
        "clinical_mismatch": bool(record["CLINICAL_MISMATCH"]),
        "min_relationship_score": optional_float(record["MIN_RELATIONSHIP_SCORE"]),
        "avg_relationship_score": optional_float(record["AVG_RELATIONSHIP_SCORE"]),
        "weak_relationship_ratio": optional_float(record["WEAK_RELATIONSHIP_RATIO"]),

    }
