
from app.tools.billing_tools import get_billing_evidence
from app.tools.clinical_tools import get_clinical_evidence
from app.tools.coding_tools import get_ml_risk_score


def collect_evidence_node(state: dict) -> dict:
    """
    Collect essential evidence before the LLM evaluates an encounter.

    Tool failures are recorded rather than silently ignored.
    Policy evidence will be evaluated in a separate step.
    """
    encounter_id = state["encounter_id"]

    evidence_tools = {
        "billing_evidence": get_billing_evidence,
        "clinical_evidence": get_clinical_evidence,
        "ml_risk_score": get_ml_risk_score,
    }

    updates = {
        "evidence_errors": {},
    }

    successful = 0

    for field, evidence_tool in evidence_tools.items():
        try:
            result = evidence_tool.invoke({
                "encounter_id": encounter_id
            })

            if not isinstance(result, dict):
                raise ValueError("Tool returned an unexpected format.")

            if result.get("error"):
                raise ValueError(str(result["error"]))

            updates[field] = result
            successful += 1

        except Exception as exc:
            updates["evidence_errors"][field] = (
                f"{type(exc).__name__}: {exc}"
            )

    # Policy applicability has not been evaluated yet.
    updates["evidence_collection_status"] = (
        "partial" if successful > 0 else "failed"
    )

    return updates
