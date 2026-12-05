
from functools import lru_cache
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw" / "synthea"


@lru_cache(maxsize=1)
def load_policy_context_data():
    """Load the raw clinical records once."""
    encounters = pd.read_csv(
        RAW_DIR / "encounters.csv",
        dtype=str,
    ).fillna("")

    procedures = pd.read_csv(
        RAW_DIR / "procedures.csv",
        dtype=str,
    ).fillna("")

    conditions = pd.read_csv(
        RAW_DIR / "conditions.csv",
        dtype=str,
    ).fillna("")

    return encounters, procedures, conditions


def build_policy_context(encounter_id: str) -> dict:
    """
    Build encounter-specific context for policy retrieval.

    Raw clinical codes are not assumed to be CPT/HCPCS codes.
    This function only collects facts; it does not determine
    Medicare policy applicability.
    """
    encounters, procedures, conditions = (
        load_policy_context_data()
    )

    encounter = encounters[
        encounters["Id"] == encounter_id
    ]

    if encounter.empty:
        return {
            "encounter_id": encounter_id,
            "context_status": "encounter_not_found",
            "procedures": [],
            "conditions": [],
        }

    row = encounter.iloc[0]

    encounter_procedures = procedures[
        procedures["ENCOUNTER"] == encounter_id
    ]

    encounter_conditions = conditions[
        conditions["ENCOUNTER"] == encounter_id
    ]

    procedure_details = [
        {
            "code": p["CODE"],
            "description": p["DESCRIPTION"],
            "reason_description": (
                p["REASONDESCRIPTION"] or None
            ),
        }
        for _, p in encounter_procedures.iterrows()
    ]

    condition_details = [
        {
            "code": c["CODE"],
            "description": c["DESCRIPTION"],
        }
        for _, c in encounter_conditions.iterrows()
    ]

    return {
        "encounter_id": encounter_id,
        "context_status": (
            "available"
            if procedure_details
            else "no_procedures"
        ),
        "encounter_class": row["ENCOUNTERCLASS"],
        "encounter_description": row["DESCRIPTION"],
        "encounter_reason": (
            row["REASONDESCRIPTION"] or None
        ),
        "procedures": procedure_details,
        "conditions": condition_details,
        "code_system_verified": False,
    }
