
from langchain_core.messages import AIMessage, ToolMessage


def iteration_limit_node(state: dict) -> dict:
    """
    Safely stop an investigation that has reached its iteration limit.

    Resolve pending tool calls without executing them, and explain
    the limitation before sending the case to human review.
    """
    last_message = state["messages"][-1]
    pending_calls = getattr(last_message, "tool_calls", []) or []

    messages = []

    # Resolve each pending tool-call ID explicitly.
    for call in pending_calls:
        messages.append(
            ToolMessage(
                content=(
                    "NOT_EXECUTED: Investigation iteration limit "
                    "was reached. No evidence was returned."
                ),
                tool_call_id=call["id"],
                name=call["name"],
            )
        )

    messages.append(
        AIMessage(
            content=(
                "INVESTIGATION INCOMPLETE\n\n"
                "The maximum number of investigation iterations "
                "was reached while additional tool calls were "
                "pending.\n\n"
                "Those pending requests were not executed. "
                "The available evidence has not been fully "
                "assessed, so no definitive compliance "
                "conclusion can be made.\n\n"
                "Recommended action: Human compliance review "
                "and additional investigation if necessary."
            )
        )
    )

    return {
        "messages": messages,
        "audit_status": "inconclusive",
        "audit_recommendation": (
            "Manual review required: investigation limit reached."
        ),
    }
