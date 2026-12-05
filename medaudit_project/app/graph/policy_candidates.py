
from app.graph.policy_context import build_policy_context


# Conservative mappings between clinical descriptions
# and policy topics available in our small CMS/HHS corpus.
#
# These mappings are for document retrieval only.
# They do not establish Medicare policy applicability.

POLICY_RULES = {
    "pulmonary_function": {
        "keywords": (
            "respiratory function",
            "spirometry",
            "pulmonary function",
        ),
        "policy_id": "LCD-L34247",
        "query": (
            "Medicare coverage requirements for "
            "pulmonary function testing including spirometry"
        ),
    },
    "bone_density": {
        "keywords": (
            "bone density",
            "bone mineral density",
        ),
        "policy_id": "150.3",
        "query": (
            "Medicare coverage requirements for bone density scan"
        ),
    },
    "hiv_screening": {
        "keywords": (
            "human immunodeficiency virus",
            "hiv screening",
            "hiv antigen",
        ),
        "policy_id": "210.7",
        "query": (
            "Medicare coverage requirements for HIV antigen screening"
        ),
    },
    "sti_screening": {
        "keywords": (
            "chlamydia",
            "gonorrhea",
            "syphilis",
        ),
        "policy_id": "210.10",
        "query": (
            "Medicare coverage requirements for "
            "chlamydia and gonorrhea screening"
        ),
    },
}


def select_policy_candidates(encounter_id: str) -> dict:
    """
    Select possible policy topics from actual procedure descriptions.

    This is a conservative, extensible first-pass selector.
    A candidate is not proof that a policy applies.
    """
    context = build_policy_context(encounter_id)

    if context["context_status"] != "available":
        return {
            "encounter_id": encounter_id,
            "context_status": context["context_status"],
            "candidates": [],
        }

    candidates = []

    for topic, rule in POLICY_RULES.items():
        matched_procedures = []

        for procedure in context["procedures"]:
            description = procedure["description"].lower()

            if any(
                keyword in description
                for keyword in rule["keywords"]
            ):
                matched_procedures.append(procedure)

        if matched_procedures:
            candidates.append({
                "topic": topic,
                "expected_policy_id": rule["policy_id"],
                "query": rule["query"],
                "matched_procedures": matched_procedures,
                "applicability_verified": False,
            })

    return {
        "encounter_id": encounter_id,
        "context_status": "available",
        "candidates": candidates,
    }
