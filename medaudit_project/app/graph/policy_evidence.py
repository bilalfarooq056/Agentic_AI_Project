
from app.graph.policy_candidates import select_policy_candidates
from app.tools.policy_tools import get_policy_guidance



def finalize_policy_collection(
    state: dict,
    records: list[dict],
    new_errors: dict | None = None,
) -> dict:
    """
    Determine overall evidence collection status.

    Complete means collection finished successfully,
    not that compliance or policy applicability is established.
    """
    errors = {
        **(state.get("evidence_errors") or {}),
        **(new_errors or {}),
    }

    core_fields = (
        "billing_evidence",
        "clinical_evidence",
        "ml_risk_score",
    )

    successful = sum(
        isinstance(state.get(field), dict)
        and not state[field].get("error")
        for field in core_fields
    )

    policy_problem = any(
        record.get("status") in {
            "insufficient_context",
            "retrieval_error",
        }
        for record in records
    )

    if successful == 0:
        status = "failed"
    elif successful < len(core_fields) or errors or policy_problem:
        status = "partial"
    else:
        status = "complete"

    return {
        "policy_evidence": records,
        "evidence_errors": errors,
        "evidence_collection_status": status,
    }

def collect_policy_evidence_node(state: dict) -> dict:
    """
    Retrieve candidate policy excerpts for an encounter.

    Retrieved excerpts are supporting references only.
    Medicare coverage and policy applicability are NOT
    determined by this node.
    """
    encounter_id = state["encounter_id"]

    selection = select_policy_candidates(encounter_id)

    records = []
    errors = {}

    # Handle missing clinical context.
    if selection["context_status"] != "available":
        return finalize_policy_collection(
            state,
            [{
                "status": "insufficient_context",
                "reason": selection["context_status"],
                "applicability_verified": False,
            }],
        )

    candidates = selection["candidates"]

    # No procedure matched our currently supported policy topics.
    if not candidates:
        return finalize_policy_collection(
            state,
            [{
                "status": "no_policy_topic_matched",
                "reason": (
                    "No procedure matched the policy topics "
                    "supported by the current selector. "
                    "This does not establish coverage or compliance."
                ),
                "applicability_verified": False,
            }],
        )

    for candidate in candidates:
        topic = candidate["topic"]
        expected_id = candidate["expected_policy_id"]

        record = {
            "topic": topic,
            "expected_policy_id": expected_id,
            "matched_procedures": candidate[
                "matched_procedures"
            ],
            "applicability_verified": False,
            "status": "not_checked",
            "excerpts": [],
        }

        try:
            results = get_policy_guidance.invoke({
                "query": candidate["query"],
                "top_k": 3,
            })

            # Keep excerpts from the intended policy only.
            matched = [
                item for item in results
                if item["policy_id"] == expected_id
            ]

            record["excerpts"] = matched

            record["status"] = (
                "candidate_excerpts_retrieved"
                if matched
                else "no_matching_excerpt"
            )

        except Exception as exc:
            record["status"] = "retrieval_error"
            errors[topic] = (
                f"{type(exc).__name__}: {exc}"
            )

        records.append(record)

    policy_errors = {
        f"policy_{topic}": error
        for topic, error in errors.items()
    }

    return finalize_policy_collection(
        state,
        records,
        new_errors=policy_errors,
    )

    if errors:
        updates["evidence_errors"] = {
            **(state.get("evidence_errors") or {}),
            **{
                f"policy_{topic}": error
                for topic, error in errors.items()
            },
        }

    return updates
