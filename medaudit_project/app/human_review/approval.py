from langchain_core.messages import HumanMessage
from langgraph.types import interrupt


def human_review_node(state: dict) -> dict:
    """
    Pauses the graph and hands the agent's conclusion to a human
    compliance manager. Resumes with whatever the human decided.

    Expected resume payload (sent from Streamlit via Command(resume=...)):
        {"action": "approve"}
        or
        {"action": "more_evidence", "feedback": "some note from the reviewer"}
    """
    last_message = state["messages"][-1]

    validation = state.get("assessment_validation")

    decision = interrupt({
        "encounter_id": state.get("encounter_id"),
        "agent_conclusion": last_message.content,
        "assessment_validation": validation,
    })


    # Validate the human review decision first.
    if (
        not isinstance(decision, dict)
        or decision.get("action")
        not in {"approve", "more_evidence", "reject"}
    ):
        raise ValueError(
            "Invalid human review decision. "
            "Expected approve, more_evidence, or reject."
        )

    # Reject the assessment and close the automated review.
    if decision["action"] == "reject":
        return {
            "audit_status": "inconclusive",
            "audit_recommendation": (
                "Human review was closed without approving an automated assessment. "
                "Manual follow-up is required."
            ),
        }


    if decision.get("action") == "approve":

        if state.get("audit_status") == "inconclusive":
            raise ValueError(
                "Cannot approve an incomplete investigation. "
                "Manual follow-up is required."
            )


        if (
            not isinstance(validation, dict)
            or validation.get("passed") is not True
        ):
            raise ValueError(
                "Cannot approve: assessment validation is "
                "missing or failed. Review the validation "
                "issues and request further investigation."
            )

        return {"audit_status": "conclusive"}

    # Do not restart automated investigation after its limit.
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 6)

    if iteration >= max_iterations:
        return {
            "audit_status": "inconclusive",
            "audit_recommendation": (
                "Reviewer requested additional evidence, but "
                "the automated investigation limit was reached. "
                "Manual investigation is required."
            ),
        }

    feedback = decision.get("feedback", "Reviewer requested more evidence.")
    return {
        "messages": [
            HumanMessage(
                content=f"Compliance manager feedback: {feedback} "
                        f"Please gather additional evidence before concluding again."
            )
        ],
        "audit_status": "investigating",
    }