import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
import json
from app.agents.audit_agent import TOOLS, agent_node
from app.graph.state import AuditState
from app.human_review.approval import human_review_node
from app.graph.iteration_limit import iteration_limit_node
from app.graph.assessment_validator import assessment_validation_node
from app.graph.policy_evidence import collect_policy_evidence_node
from app.graph.evidence_collector import collect_evidence_node
tool_node = ToolNode(TOOLS)



def route_after_agent(state: dict) -> str:
    # Skip validation/retries if Ollama could not produce an assessment.
    if state.get("agent_error"):
        return "human_review"

    last_message = state["messages"][-1]
    has_tool_calls = bool(
        getattr(last_message, "tool_calls", None)
    )

    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 6)

    if has_tool_calls:
        if iteration < max_iterations:
            return "tools"
        return "iteration_limit"

    return "assessment_validation"



def route_after_validation(state: dict) -> str:
    """
    Retry a failed assessment while iterations remain.

    Passing assessments proceed to human review.
    Failed assessments are retried up to the existing
    iteration limit, then sent to human review with
    unresolved validation issues.
    """
    validation = state.get("assessment_validation") or {}

    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 6)

    if validation.get("passed") is True:
        return "human_review"

    if iteration < max_iterations:
        return "audit_agent"

    return "human_review"


def route_after_review(state: dict) -> str:
    """
    Route after human review.

    Stop when approved or when further automated
    investigation is no longer possible.
    """
    status = state.get("audit_status")
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 6)


    # Approved or rejected/inconclusive reviews must terminate.
    if status in {"conclusive", "inconclusive"}:
        return END

    # Only an active investigation returns to the agent.
    return "audit_agent"




builder = StateGraph(AuditState)


builder.add_node("collect_policy_evidence", collect_policy_evidence_node)
builder.add_node("collect_evidence", collect_evidence_node)
builder.add_node("audit_agent", agent_node)
builder.add_node("assessment_validation", assessment_validation_node)
builder.add_node("tools", tool_node)
builder.add_node("iteration_limit", iteration_limit_node)
builder.add_node("human_review", human_review_node)
builder.add_edge(START, "collect_evidence")
builder.add_edge("collect_evidence", "collect_policy_evidence")
builder.add_edge("collect_policy_evidence", "audit_agent")

builder.add_conditional_edges(
    "audit_agent",
    route_after_agent,
    {
        "tools": "tools",
        "iteration_limit": "iteration_limit",
        "assessment_validation": "assessment_validation",
        "human_review": "human_review",
    },
)

builder.add_conditional_edges(
    "assessment_validation",
    route_after_validation,
    {
        "audit_agent": "audit_agent",
        "human_review": "human_review",
    },
)

builder.add_edge("iteration_limit", "human_review")

builder.add_edge("tools", "audit_agent")

builder.add_conditional_edges(
    "human_review",
    route_after_review,
    {"audit_agent": "audit_agent", END: END},
)

# Persist LangGraph review checkpoints across application restarts.
# This database may contain encounter evidence and reviewer text: keep it local.
_CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / ".medaudit"
_CHECKPOINT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
_CHECKPOINT_DIR.chmod(0o700)
_CHECKPOINT_DB = _CHECKPOINT_DIR / "audit_checkpoints.sqlite3"
_CHECKPOINT_CONN = sqlite3.connect(str(_CHECKPOINT_DB), check_same_thread=False, timeout=30)
_CHECKPOINT_DB.chmod(0o600)
_CHECKPOINTER = SqliteSaver(_CHECKPOINT_CONN)
audit_graph = builder.compile(checkpointer=_CHECKPOINTER)