from langchain_core.tools import tool
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
BILLING_EVIDENCE_PATH = BASE_DIR / "data" / "processed" / "synthea" / "billing" / "billing_evidence.csv"

_billing_df = pd.read_csv(BILLING_EVIDENCE_PATH)


@tool
def get_billing_evidence(encounter_id: str) -> dict:
    """
    Retrieve precomputed billing evidence for an encounter.

    Use this tool to investigate billing-integrity and cost-anomaly signals,
    including claim-cost deviation, procedure-cost statistics, payment
    breakdown, and high-acuity procedures billed during wellness encounters.

    Important:
    - CLAIM_COST_DEVIATION is an anomaly signal, not proof of overbilling.
    - A high value does not by itself establish that the claim was overpaid.
    - Compare the claim total with procedure-cost fields carefully; apparent
      inconsistencies may indicate pricing, coding, or data-quality problems.
    - Do NOT use this tool to determine clinical or medical necessity.
      Use get_clinical_evidence for diagnosis/procedure justification.

    Args:
        encounter_id: Unique encounter ID.

    Returns:
        Precomputed billing evidence for the encounter, or an error if the
        encounter is not present.
    """
    matches = _billing_df[_billing_df["Id"] == encounter_id]
    if matches.empty:
        return {"error": f"No billing evidence found for encounter {encounter_id}."}

    record = matches.iloc[0]
    return {
        "encounter_id": str(record["Id"]),
        "encounter_class": str(record["ENCOUNTERCLASS"]),
        "total_claim_cost": float(record["TOTAL_CLAIM_COST"]),
        "payer_coverage": float(record["PAYER_COVERAGE"]),
        "patient_payment": float(record["PATIENT_PAYMENT"]),
        "payer_payment_ratio": float(record["PAYER_PAYMENT_RATIO"]),
        "num_priced_procedures": int(record["NUM_PRICED_PROCEDURES"]),
        "avg_procedure_cost": float(record["AVG_PROCEDURE_COST"]),
        "max_procedure_cost": float(record["MAX_PROCEDURE_COST"]),
        "median_cost_for_encounterclass": float(record["MEDIAN_COST_FOR_ENCOUNTERCLASS"]),
        "claim_cost_deviation": float(record["CLAIM_COST_DEVIATION"]),
        "high_acuity_proc_in_wellness": bool(record["HIGH_ACUITY_PROC_IN_WELLNESS"]),
        "num_priced_procedures": int(record["NUM_PRICED_PROCEDURES"]),
        # Include the total procedure cost used in the ratio.
        "total_procedure_cost": float(record["TOTAL_PROCEDURE_COST"]),
        "avg_procedure_cost": float(record["AVG_PROCEDURE_COST"]),
        "max_procedure_cost": float(record["MAX_PROCEDURE_COST"]),
        "median_cost_for_encounterclass": float(record["MEDIAN_COST_FOR_ENCOUNTERCLASS"]),
        # Preserve the legacy field for compatibility.
        "claim_cost_deviation": float(record["CLAIM_COST_DEVIATION"]),
        # Explicitly expose the correct meaning.
        "procedure_cost_to_class_median_ratio": float(record["CLAIM_COST_DEVIATION"]),
        "ratio_definition": (
            "TOTAL_PROCEDURE_COST / MEDIAN_COST_FOR_ENCOUNTERCLASS. "
            "This is a unitless ratio, not a percentage deviation "
            "or proof of overbilling."
        ),

        "cost_comparison_note": (
            "Claim totals and procedure-cost statistics may represent "
            "different pricing concepts. Their difference alone "
            "does not establish overbilling or failed reconciliation."
        ),

        "high_acuity_proc_in_wellness": bool(record["HIGH_ACUITY_PROC_IN_WELLNESS"]),
    }