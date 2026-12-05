from typing import Literal, NotRequired

from langgraph.graph import MessagesState


class AuditState(MessagesState):
    """
    State carried through the healthcare compliance audit graph.

    MessagesState provides:
        messages

    Additional fields track the audit itself.
    """

    encounter_id: str

    audit_status: Literal[
        "investigating",
        "conclusive",
        "inconclusive",
        "needs_human_review",
    ]

    audit_recommendation: str

    confidence: float

    iteration: int


    assessment_validation: NotRequired[dict]
    agent_error: NotRequired[str | None]
    # Structured evidence collected by LangGraph
    billing_evidence: NotRequired[dict]
    clinical_evidence: NotRequired[dict]
    ml_risk_score: NotRequired[dict]
    policy_evidence: NotRequired[list[dict]]

    # Evidence collection tracking
    evidence_collection_status: NotRequired[
        Literal["not_started", "complete", "partial", "failed"]
    ]
    evidence_errors: NotRequired[dict[str, str]]


    max_iterations: int