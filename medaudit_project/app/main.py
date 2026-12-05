"""
app/main.py

MedAudit - Healthcare Compliance Audit Agent UI

Run from project root:

    streamlit run app/main.py

This UI:
- Uses the existing audit_graph backend.
- Streams LangGraph execution events live.
- Detects actual tool calls from LangChain messages.
- Shows actual graph node execution.
- Handles LangGraph human-review interrupts.
- Resumes the SAME graph thread after human review.
- Does not fabricate evidence or execution events.
"""
from __future__ import annotations
# MEDAUDIT_QUICKFIX_V1
# MEDAUDIT_FINAL_UI_PATCH_V1

from uuid import uuid4
import html
import json
import textwrap
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.graph.audit_graph import audit_graph
from app.reports.audit_export import save_audit_snapshot

# ================================================================
# PAGE CONFIG
# ================================================================

st.set_page_config(
    page_title="MedAudit | Compliance Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)



# ================================================================
# HTML / MARKDOWN RENDERING
# ================================================================

_original_markdown = st.markdown

def _markdown(body, *args, **kwargs):
    if isinstance(body, str):
        body = textwrap.dedent(body)

    if kwargs.pop("unsafe_allow_html", False):
        return st.html(body)

    return _original_markdown(body, *args, **kwargs)

st.markdown = _markdown


# ================================================================
# CSS
# ================================================================

st.markdown(
    """
    <style>

    :root {
        --navy: #173f7a;
        --blue: #2f5baa;
        --blue-soft: #edf4ff;

        --green: #3e9b82;
        --green-soft: #edf9f5;

        --orange: #d9822b;
        --orange-soft: #fff6e9;

        --red: #d95757;
        --red-soft: #fff0f0;

        --ink: #202938;
        --muted: #6f7887;

        --line: #e4e7ec;
        --panel: #ffffff;
        --bg: #f6f8fb;
    }

    .stApp {
        background: var(--bg);
    }

    [data-testid="stHeader"] {
        background: rgba(246,248,251,0.95);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.1rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }

    .brand {
        padding: 0.4rem 0.3rem 1.2rem 0.3rem;
        border-bottom: 1px solid var(--line);
        margin-bottom: 1.1rem;
    }

    .brand-name {
        font-size: 1.28rem;
        font-weight: 800;
        color: var(--ink);
    }

    .brand-sub {
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 0.15rem;
    }

    .nav-label {
        color: #9aa1ad;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        margin: 1rem 0 0.45rem 0.2rem;
    }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.8rem;
    }

    .page-title {
        font-size: 1.85rem;
        line-height: 1.1;
        font-weight: 800;
        color: var(--ink);
    }

    .page-subtitle {
        color: var(--muted);
        margin-top: 0.3rem;
        font-size: 0.92rem;
    }

    .status-chip {
        display: inline-block;
        padding: 0.42rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
    }

    .chip-blue {
        color: var(--blue);
        background: var(--blue-soft);
    }

    .chip-green {
        color: #27755f;
        background: var(--green-soft);
    }

    .chip-orange {
        color: #9a5a17;
        background: var(--orange-soft);
    }

    .chip-red {
        color: #a93b3b;
        background: var(--red-soft);
    }

    .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 1px 2px rgba(20, 35, 60, 0.03);
    }

    .panel-title {
        color: var(--ink);
        font-size: 1.08rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }

    .panel-subtitle {
        color: var(--muted);
        font-size: 0.8rem;
        margin-bottom: 0.9rem;
    }

    .metric {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 13px;
        padding: 1rem;
        min-height: 112px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 600;
    }

    .metric-value {
        color: var(--ink);
        font-size: 1.25rem;
        font-weight: 800;
        margin-top: 0.35rem;
    }

    .metric-note {
        color: var(--muted);
        font-size: 0.72rem;
        margin-top: 0.35rem;
    }

    .conclusion {
        background: #ffffff;
        border: 1px solid var(--line);
        border-left: 5px solid var(--orange);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin: 1rem 0;
    }

    .conclusion-label {
        color: var(--muted);
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.06em;
    }

    .conclusion-title {
        color: var(--ink);
        font-size: 1.45rem;
        font-weight: 850;
        margin-top: 0.25rem;
    }

    .conclusion-text {
        color: #4f5969;
        font-size: 0.92rem;
        line-height: 1.55;
        margin-top: 0.45rem;
    }

    .evidence-card {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 13px;
        padding: 1rem;
        min-height: 175px;
    }

    .evidence-card h4 {
        margin: 0;
        color: var(--ink);
        font-size: 0.98rem;
    }

    .evidence-card p {
        color: var(--muted);
        font-size: 0.81rem;
        line-height: 1.45;
    }

    .evidence-tag {
        display: inline-block;
        border-radius: 999px;
        padding: 0.2rem 0.5rem;
        font-size: 0.67rem;
        font-weight: 800;
        margin-bottom: 0.55rem;
    }

    .flow-wrap {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.15rem;
    }

    .flow {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.35rem;
        flex-wrap: wrap;
        margin-top: 0.8rem;
    }

    .flow-node {
        background: #f8fafc;
        border: 1px solid #dfe4eb;
        border-radius: 11px;
        padding: 0.7rem 0.8rem;
        text-align: center;
        min-width: 110px;
        color: var(--ink);
        font-size: 0.76rem;
        font-weight: 750;
    }

    .flow-node.primary {
        background: var(--blue-soft);
        border-color: #c7d8fa;
        color: var(--blue);
    }

    .flow-node.policy {
        background: var(--green-soft);
        border-color: #c8e8de;
        color: #27755f;
    }

    .flow-node.review {
        background: var(--orange-soft);
        border-color: #f0d6b4;
        color: #9a5a17;
    }

    .flow-node.active {
        box-shadow: 0 0 0 3px rgba(47,91,170,0.12);
    }

    .arrow {
        color: #9ba3af;
        font-weight: 800;
        font-size: 1rem;
    }

    .trace {
        border-left: 2px solid #dce2eb;
        margin: 0.7rem 0 0.2rem 0.45rem;
        padding-left: 1rem;
    }

    .trace-item {
        margin: 0.65rem 0;
        color: #4f5969;
        font-size: 0.82rem;
        position: relative;
    }

    .trace-dot {
        position: absolute;
        left: -1.38rem;
        top: 0.32rem;
        width: 0.55rem;
        height: 0.55rem;
        border-radius: 50%;
        background: var(--green);
        border: 2px solid #ffffff;
        box-shadow: 0 0 0 1px #cdd5df;
    }

    .trace-dot.active {
        background: var(--blue);
    }

    .trace-dot.pending {
        background: var(--orange);
    }

    .trace-title {
        font-weight: 650;
        color: var(--ink);
    }

    .trace-meta {
        color: var(--muted);
        font-size: 0.7rem;
        margin-top: 0.12rem;
    }

    .plain-answer {
        background: #f8fafc;
        border-radius: 11px;
        padding: 0.9rem 1rem;
        color: #4d5665;
        line-height: 1.55;
        font-size: 0.86rem;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ================================================================
# SESSION STATE
# ================================================================

DEFAULTS: dict[str, Any] = {
    "thread_id": None,
    "current_encounter": None,
    "last_result": None,
    "final_result": None,
    "interrupt_payload": None,
    "tool_trace": [],
    "node_trace": [],
    "active_node": "",
    "audit_running": False,
    "audit_error": None,
    "reviewer_feedback": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ================================================================
# GENERIC HELPERS
# ================================================================

def safe_text(value: Any) -> str:
    """Convert arbitrary graph values to readable text."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if hasattr(value, "content"):
        content = getattr(value, "content", "")
        return str(content)

    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(
                value,
                indent=2,
                default=str,
            )
        except Exception:
            return str(value)

    return str(value)


def get_state_value(
    state: dict[str, Any] | None,
    names: list[str],
    default: Any = None,
) -> Any:
    """Find the first populated state key."""

    if not isinstance(state, dict):
        return default

    for name in names:
        if name in state:
            value = state[name]

            if value is not None and value != "" and value != []:
                return value

    return default


def latest_message(state: dict[str, Any] | None) -> str:
    """Return the latest readable LangChain message."""

    if not isinstance(state, dict):
        return ""

    messages = state.get("messages", [])

    if not isinstance(messages, list):
        return ""

    for message in reversed(messages):
        text = safe_text(message)

        if text.strip():
            return text

    return ""


def extract_interrupt(state: dict[str, Any] | None) -> Any:
    """
    Extract LangGraph interrupt payload.

    LangGraph may expose interrupts under:
        __interrupt__
    """

    if not isinstance(state, dict):
        return None

    interrupts = state.get("__interrupt__")

    if not interrupts:
        return None

    try:
        first = interrupts[0]

        if hasattr(first, "value"):
            return first.value

        if isinstance(first, dict):
            return first.get("value", first)

        return first

    except Exception:
        return interrupts


def message_tool_name(message: Any) -> str:
    """
    Extract a tool name from different LangChain message shapes.
    """

    for attr in (
        "name",
        "tool_name",
    ):
        value = getattr(message, attr, None)

        if value:
            return str(value)

    if isinstance(message, dict):

        for key in (
            "name",
            "tool_name",
        ):
            value = message.get(key)

            if value:
                return str(value)

    return ""


def extract_tool_calls(message: Any) -> list[str]:
    """Extract tool names from AI tool calls."""

    detected: list[str] = []

    tool_calls = getattr(
        message,
        "tool_calls",
        None,
    )

    if not isinstance(tool_calls, list):
        return detected

    for call in tool_calls:

        if not isinstance(call, dict):
            continue

        name = call.get("name")

        if not name:
            function = call.get(
                "function",
                {},
            )

            if isinstance(function, dict):
                name = function.get("name")

        if name:
            detected.append(str(name))

    return detected


# ================================================================
# TOOL / NODE PRESENTATION
# ================================================================

TOOL_LABELS = {
    "get_clinical_evidence": "Clinical evidence retrieved",
    "get_billing_evidence": "Billing evidence retrieved",
    "get_ml_risk_score": "ML risk score computed",
    "get_policy_guidance": "Policy guidance retrieved",
}

TOOL_ICONS = {
    "get_clinical_evidence": "🩺",
    "get_billing_evidence": "💰",
    "get_ml_risk_score": "🤖",
    "get_policy_guidance": "📚",
}


def classify_node(name: str) -> tuple[str, str, str]:
    """
    Convert an actual graph node/tool name into UI metadata.

    This does NOT claim that a node executed.
    It only determines how an already-observed event should look.
    """

    lowered = name.lower()

    if "billing" in lowered:
        return "💰", "Billing", ""

    if "clinical" in lowered:
        return "🩺", "Clinical", ""

    if "risk" in lowered or "ml" in lowered:
        return "🤖", "Risk Model", ""

    if "policy" in lowered or "rag" in lowered:
        return "📚", "Policy RAG", "policy"

    if (
        "audit" in lowered
        or "assessment" in lowered
        or "decision" in lowered
        or "agent" in lowered
    ):
        return "🧠", "AI Assessment", "primary"

    if (
        "human" in lowered
        or "review" in lowered
    ):
        return "👤", "Human Review", "review"

    return "⚙️", name.replace("_", " ").title(), ""


# ================================================================
# EXECUTION TRACE EXTRACTION
# ================================================================

def record_node(node_name: str) -> None:
    """Store an actual graph node execution exactly once."""

    if not node_name:
        return

    if node_name.startswith("__"):
        return

    if node_name not in st.session_state.node_trace:
        st.session_state.node_trace.append(node_name)


def record_tool(tool_name: str) -> None:
    """Store an actual detected tool execution exactly once."""

    if not tool_name:
        return

    if tool_name not in st.session_state.tool_trace:
        st.session_state.tool_trace.append(tool_name)


def inspect_messages(messages: Any) -> None:
    """
    Inspect actual LangChain messages from graph updates.

    Tool names are recorded only when actually present.
    """

    if not isinstance(messages, list):
        return

    for message in messages:

        tool_name = message_tool_name(message)

        if tool_name:
            record_tool(tool_name)

        for detected in extract_tool_calls(message):
            record_tool(detected)


def extract_tool_trace(state: dict[str, Any] | None) -> list[str]:
    """
    Recover tool names from final graph state.

    This is only a compatibility fallback for graphs that expose
    tool messages in the final state.
    """

    found: list[str] = []

    if not isinstance(state, dict):
        return found

    messages = state.get(
        "messages",
        [],
    )

    if not isinstance(messages, list):
        return found

    for message in messages:

        name = message_tool_name(message)

        if name:
            found.append(name)

        found.extend(
            extract_tool_calls(message)
        )

    # preserve order
    return list(dict.fromkeys(found))


# ================================================================
# LIVE FLOW RENDERER
# ================================================================

def render_live_flow(
    placeholder: Any,
    *,
    active_node: str = "",
    finished: bool = False,
) -> None:
    """
    Render the flow from ACTUAL observed graph events.

    No fixed Billing -> Clinical -> Risk -> Policy sequence
    is injected here.
    """

    observed: list[tuple[str, str, str]] = []

    # Encounter is the input supplied by the user.
    if st.session_state.current_encounter:
        observed.append(
            (
                "🏥",
                "Encounter",
                "primary",
            )
        )

    # Actual tools.
    for tool_name in st.session_state.tool_trace:

        icon = TOOL_ICONS.get(
            tool_name,
            "⚙️",
        )

        label = TOOL_LABELS.get(
            tool_name,
            tool_name.replace("_", " ").title(),
        )

        css_class = ""

        if "policy" in tool_name.lower():
            css_class = "policy"

        observed.append(
            (
                icon,
                label,
                css_class,
            )
        )

    # Actual graph nodes that were observed.
    for node_name in st.session_state.node_trace:

        # Avoid duplicating tool nodes if graph node has same semantic name.
        if any(
            node_name.lower() in tool.lower()
            or tool.lower() in node_name.lower()
            for tool in st.session_state.tool_trace
        ):
            continue

        icon, label, css_class = classify_node(
            node_name
        )

        observed.append(
            (
                icon,
                label,
                css_class,
            )
        )

    # Human review is only added when an actual interrupt exists.
    if st.session_state.interrupt_payload:
        observed.append(
            (
                "👤",
                "Human Review",
                "review",
            )
        )

    # If graph finished without interrupt, assessment is represented
    # only if it was actually observed.
    if finished and not st.session_state.interrupt_payload:

        assessment_seen = any(
            "assessment" in node.lower()
            or "decision" in node.lower()
            or "audit" in node.lower()
            for node in st.session_state.node_trace
        )

        if not assessment_seen:
            observed.append(
                (
                    "🧠",
                    "Final Result",
                    "primary",
                )
            )

    if not observed:
        placeholder.html(
            """
            <div class="flow-wrap">
                <div class="panel-title">
                    Live Execution
                </div>

                <div class="panel-subtitle">
                    Waiting for the audit graph to start...
                </div>

                <div class="flow">
                    <div class="flow-node active">
                        ⏳<br>Waiting
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    flow_html = """
    <div class="flow-wrap">

        <div class="panel-title">
            Live Execution
        </div>

        <div class="panel-subtitle">
            Events below are generated from the running audit graph.
        </div>

        <div class="flow">
    """

    for index, (
        icon,
        label,
        css_class,
    ) in enumerate(observed):

        if index > 0:
            flow_html += """
                <div class="arrow">→</div>
            """

        active_class = ""

        if active_node:
            active_lower = active_node.lower()

            if (
                label.lower() in active_lower
                or active_lower in label.lower()
            ):
                active_class = " active"

        classes = (
            "flow-node"
            + (
                f" {css_class}"
                if css_class
                else ""
            )
            + active_class
        )

        flow_html += f"""
            <div class="{classes}">
                {html.escape(icon)}<br>
                {html.escape(label)}
            </div>
        """

    # Show the currently executing graph node if it has not
    # already been represented.
    if active_node:

        already_visible = any(
            active_node.lower() in label.lower()
            or label.lower() in active_node.lower()
            for _, label, _ in observed
        )

        if not already_visible:

            flow_html += """
                <div class="arrow">→</div>
            """

            flow_html += f"""
                <div class="flow-node active">
                    ⏳<br>
                    {html.escape(active_node)}
                </div>
            """

    flow_html += """
        </div>
    </div>
    """

    placeholder.html(flow_html)



# ================================================================
# LIVE TRACE RENDERER
# ================================================================

def render_live_trace(
    placeholder: Any,
    *,
    active_node: str = "",
) -> None:

    trace_html = """
    <div class="panel">

        <div class="panel-title">
            Audit Trace
        </div>

        <div class="panel-subtitle">
            Actual execution events captured from the audit graph
        </div>

        <div class="trace">
    """

    if st.session_state.current_encounter:

        trace_html += """
            <div class="trace-item">
                <span class="trace-dot"></span>

                <div class="trace-title">
                    🏥 Encounter loaded
                </div>

                <div class="trace-meta">
                    Audit input received
                </div>
            </div>
        """

    for node_name in st.session_state.node_trace:

        icon, label, _ = classify_node(
            node_name
        )

        trace_html += f"""
            <div class="trace-item">

                <span class="trace-dot"></span>

                <div class="trace-title">
                    {html.escape(icon)}
                    {html.escape(label)}
                </div>

                <div class="trace-meta">
                    Graph node: {html.escape(node_name)}
                </div>

            </div>
        """

    for tool_name in st.session_state.tool_trace:

        icon = TOOL_ICONS.get(
            tool_name,
            "⚙️",
        )

        label = TOOL_LABELS.get(
            tool_name,
            tool_name.replace("_", " ").title(),
        )

        trace_html += f"""
            <div class="trace-item">

                <span class="trace-dot"></span>

                <div class="trace-title">
                    {html.escape(icon)}
                    {html.escape(label)}
                </div>

                <div class="trace-meta">
                    Tool: {html.escape(tool_name)}
                </div>

            </div>
        """

    if active_node:

        trace_html += f"""
            <div class="trace-item">

                <span class="trace-dot active"></span>

                <div class="trace-title">
                    ⏳ Executing
                </div>

                <div class="trace-meta">
                    {html.escape(active_node)}
                </div>

            </div>
        """

    if st.session_state.interrupt_payload:

        trace_html += """
            <div class="trace-item">

                <span class="trace-dot pending"></span>

                <div class="trace-title">
                    👤 Human review — pending decision
                </div>

                <div class="trace-meta">
                    Graph execution paused at an interrupt
                </div>

            </div>
        """

    trace_html += """
        </div>
    </div>
    """

    placeholder.html(trace_html)


# ================================================================
# LIVE UI
# ================================================================

def render_live_audit_ui(
    *,
    trace_placeholder: Any,
    flow_placeholder: Any,
    active_node: str = "",
    finished: bool = False,
) -> None:

    render_live_flow(
        flow_placeholder,
        active_node=active_node,
        finished=finished,
    )

    render_live_trace(
        trace_placeholder,
        active_node=active_node,
    )


# ================================================================
# RISK FORMAT
# ================================================================

def format_risk_score(value: Any) -> str:

    if value in (
        None,
        "",
        [],
    ):
        return "Not available"

    try:

        score = float(value)

        if 0 <= score <= 1:
            score *= 100

        return f"{score:.1f}%"

    except (
        TypeError,
        ValueError,
    ):

        return safe_text(value)


def evidence_was_run(
    tool_trace: list[str],
    tool_name: str,
) -> bool:

    return tool_name.lower() in {
        str(x).lower()
        for x in tool_trace
    }


# ================================================================
# RESET
# ================================================================

def reset_audit() -> None:

    for key, value in DEFAULTS.items():

        if isinstance(value, list):
            st.session_state[key] = []

        else:
            st.session_state[key] = value


# ================================================================
# RUN NEW AUDIT
# ================================================================

def run_audit(
    encounter_id: str,
) -> None:

    encounter_id = encounter_id.strip()

    if not encounter_id:
        return

    # ------------------------------------------------------------
    # Reset audit-specific state
    # ------------------------------------------------------------

    st.session_state.thread_id = f"audit-{encounter_id}-{uuid4().hex}"

    st.session_state.current_encounter = (
        encounter_id
    )

    st.session_state.last_result = None
    st.session_state.final_result = None
    st.session_state.interrupt_payload = None

    st.session_state.tool_trace = []
    st.session_state.node_trace = []

    st.session_state.active_node = ""
    st.session_state.audit_error = None
    st.session_state.audit_running = True




    # ------------------------------------------------------------
    # LangGraph configuration
    # ------------------------------------------------------------

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }

    input_state = {
        "messages": [
            HumanMessage(
                content=(
                    f"Please audit encounter "
                    f"{encounter_id} "
                    f"for clinical, billing and policy compliance review."
                )
            )
        ],
        "encounter_id": encounter_id,
        "audit_status": "investigating",
        "iteration": 0,
        "max_iterations": 6,
    }

    # ------------------------------------------------------------
    # Persistent live UI containers
    # ------------------------------------------------------------

    flow_placeholder = st.empty()

    trace_placeholder = st.empty()

    render_live_audit_ui(
        flow_placeholder=flow_placeholder,
        trace_placeholder=trace_placeholder,
        active_node="Starting audit graph...",
        finished=False,
    )

    final_state: dict[str, Any] = {}

    # ------------------------------------------------------------
    # REAL LANGGRAPH STREAM
    # ------------------------------------------------------------

    try:

        for event in audit_graph.stream(
            input_state,
            config=config,
            stream_mode="updates",
        ):

            # ----------------------------------------------------
            # Safety
            # ----------------------------------------------------

            if not isinstance(event, dict):
                continue

            # ----------------------------------------------------
            # Handle interrupt events
            #
            # Depending on LangGraph version/configuration,
            # __interrupt__ can appear as a stream update.
            # ----------------------------------------------------

            interrupt_value = extract_interrupt(
                event
            )

            if interrupt_value is not None:

                st.session_state.interrupt_payload = (
                    interrupt_value
                )

                final_state.update(
                    event
                )

                render_live_audit_ui(
                    flow_placeholder=flow_placeholder,
                    trace_placeholder=trace_placeholder,
                    active_node="Human Review",
                    finished=False,
                )

                continue

            # ----------------------------------------------------
            # Process actual graph node updates
            # ----------------------------------------------------

            for node_name, node_update in event.items():

                if node_name == "__interrupt__":
                    continue

                record_node(
                    str(node_name)
                )

                st.session_state.active_node = (
                    str(node_name)
                )

                # ------------------------------------------------
                # Merge graph state
                # ------------------------------------------------

                if isinstance(
                    node_update,
                    dict,
                ):

                    final_state.update(
                        node_update
                    )

                    # --------------------------------------------
                    # Actual LangChain messages
                    # --------------------------------------------

                    inspect_messages(
                        node_update.get(
                            "messages",
                            [],
                        )
                    )

                # ------------------------------------------------
                # LIVE RENDER
                # ------------------------------------------------

                render_live_audit_ui(
                    flow_placeholder=flow_placeholder,
                    trace_placeholder=trace_placeholder,
                    active_node=str(node_name),
                    finished=False,
                )

        # --------------------------------------------------------
        # Stream completed
        # --------------------------------------------------------


        st.session_state.active_node = ""

        # Retrieve the actual checkpointed graph state.
        snapshot = audit_graph.get_state(config)

        if snapshot is not None:
            final_state = dict(snapshot.values or {})

        # Recover tool calls from the full message history.
        for tool_name in extract_tool_trace(final_state):
            record_tool(tool_name)

        # Prefer the checkpoint's pending interrupts.
        pending_interrupts = (
            getattr(snapshot, "interrupts", ())
            if snapshot is not None
            else ()
        )

        if pending_interrupts:
            st.session_state.interrupt_payload = (
                pending_interrupts[0].value
            )
            st.session_state.final_result = None
        elif st.session_state.interrupt_payload:
            # Preserve an interrupt already captured while streaming.
            st.session_state.final_result = None
        else:
            st.session_state.interrupt_payload = None
            st.session_state.final_result = final_state


        # --------------------------------------------------------
        # Recover any tool calls exposed only in final state
        # --------------------------------------------------------

        recovered_tools = extract_tool_trace(
            final_state
        )

        for tool_name in recovered_tools:

            record_tool(
                tool_name
            )

        # --------------------------------------------------------
        # Interrupt may exist in final stream state
        # --------------------------------------------------------

        st.session_state.last_result = (
            final_state
        )

        st.session_state.audit_running = False

        # --------------------------------------------------------
        # Final render
        # --------------------------------------------------------

        render_live_audit_ui(
            flow_placeholder=flow_placeholder,
            trace_placeholder=trace_placeholder,
            active_node="",
            finished=True,
        )

    except Exception as exc:

        st.session_state.audit_running = False

        st.session_state.audit_error = str(
            exc
        )

        render_live_audit_ui(
            flow_placeholder=flow_placeholder,
            trace_placeholder=trace_placeholder,
            active_node="Execution error",
            finished=False,
        )

        st.error(
            f"Audit graph execution failed: {exc}"
        )


# ================================================================
# RESUME HUMAN REVIEW
# ================================================================

def resume_audit(
    decision: str,
    feedback: str = "",
) -> bool:

    if not st.session_state.thread_id:

        st.error(
            "No active audit thread exists."
        )

        return False

    if not st.session_state.interrupt_payload:

        st.warning(
            "There is no pending human-review interrupt."
        )

        return False

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }

    resume_value = {
        "action": decision,
        "feedback": feedback.strip(),
    }

    # ------------------------------------------------------------
    # Clear interrupt locally.
    #
    # The graph itself remains persisted through thread_id.
    # ------------------------------------------------------------

    previous_interrupt = st.session_state.interrupt_payload
    st.session_state.interrupt_payload = None

    st.session_state.audit_running = True
    st.session_state.audit_error = None

    flow_placeholder = st.empty()
    trace_placeholder = st.empty()

    render_live_audit_ui(
        flow_placeholder=flow_placeholder,
        trace_placeholder=trace_placeholder,
        active_node="Resuming audit graph...",
        finished=False,
    )

    final_state: dict[str, Any] = {}

    try:

        # --------------------------------------------------------
        # IMPORTANT:
        # Resume the existing LangGraph execution.
        #
        # Do NOT start a new HumanMessage here.
        # --------------------------------------------------------

        for event in audit_graph.stream(
            Command(
                resume=resume_value
            ),
            config=config,
            stream_mode="updates",
        ):

            if not isinstance(event, dict):
                continue

            interrupt_value = extract_interrupt(
                event
            )

            if interrupt_value is not None:

                st.session_state.interrupt_payload = (
                    interrupt_value
                )

                final_state.update(
                    event
                )

                render_live_audit_ui(
                    flow_placeholder=flow_placeholder,
                    trace_placeholder=trace_placeholder,
                    active_node="Human Review",
                    finished=False,
                )

                continue

            for node_name, node_update in event.items():

                if node_name == "__interrupt__":
                    continue

                record_node(
                    str(node_name)
                )

                st.session_state.active_node = (
                    str(node_name)
                )

                if isinstance(
                    node_update,
                    dict,
                ):

                    final_state.update(
                        node_update
                    )

                    inspect_messages(
                        node_update.get(
                            "messages",
                            [],
                        )
                    )

                render_live_audit_ui(
                    flow_placeholder=flow_placeholder,
                    trace_placeholder=trace_placeholder,
                    active_node=str(node_name),
                    finished=False,
                )

        # --------------------------------------------------------
        # Recover final tools
        # --------------------------------------------------------

        for tool_name in extract_tool_trace(
            final_state
        ):

            record_tool(
                tool_name
            )

        # Recover authoritative checkpoint after resume.
        snapshot = audit_graph.get_state(config)
        if snapshot is not None:
            final_state = dict(snapshot.values or {})

        pending_interrupts = getattr(snapshot, "interrupts", ()) if snapshot else ()
        if pending_interrupts:
            st.session_state.interrupt_payload = pending_interrupts[0].value
            st.session_state.final_result = None
        elif st.session_state.interrupt_payload:
            # Preserve interrupt found in streamed events.
            st.session_state.final_result = None
        else:
            st.session_state.interrupt_payload = None
            st.session_state.final_result = final_state

        st.session_state.last_result = (
            final_state
        )

        st.session_state.audit_running = False
        st.session_state.active_node = ""

        render_live_audit_ui(
            flow_placeholder=flow_placeholder,
            trace_placeholder=trace_placeholder,
            active_node="",
            finished=True,
        )

        return True

    except Exception as exc:

        st.session_state.audit_running = False
        st.session_state.active_node = ""
        st.session_state.audit_error = str(
            exc
        )

        # Approval rejection or a transient failure must not erase the
        # pending review state from the UI.
        try:
            snapshot = audit_graph.get_state(config)
            pending = getattr(snapshot, "interrupts", ()) if snapshot else ()
            if snapshot is not None:
                st.session_state.last_result = dict(snapshot.values or {})
            st.session_state.interrupt_payload = (
                pending[0].value if pending else previous_interrupt
            )
        except Exception:
            st.session_state.interrupt_payload = previous_interrupt

        st.error(
            f"Could not resume audit graph: {exc}"
        )
        return False


# ================================================================
# SIDEBAR
# ================================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-name">
                🛡️ MedAudit
            </div>

            <div class="brand-sub">
                Healthcare Compliance Intelligence
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="nav-label">AUDIT</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Audit navigation",
        [
            "Audit Case",
            "Evidence & Analysis",
            "Review & Decision",
        ],
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="nav-label">SYSTEM</div>',
        unsafe_allow_html=True,
    )

    provider = "OLLAMA · LLAMA3.1"
    st.caption("Model backend: local Ollama / llama3.1")

    st.divider()


    st.divider()

    st.caption("Restore a saved audit")
    if st.session_state.thread_id:
        st.caption("Current full thread ID — save this for restart recovery")
        st.code(st.session_state.thread_id, language="text")
    st.caption("An encounter ID alone cannot restore a saved checkpoint.")

    restore_thread_id = st.text_input(
        "Full audit thread ID (not encounter ID)",
        placeholder="audit-<encounter-id>-<unique-suffix>",
    )

    if st.button(
        "Restore Pending Review",
        use_container_width=True,
    ):
        thread_id = restore_thread_id.strip()

        if not thread_id:
            st.warning("Enter the full audit thread ID.")
        elif not thread_id.startswith("audit-"):
            st.error("Enter the full ID beginning with audit-, not the encounter ID.")
        else:
            config = {
                "configurable": {
                    "thread_id": thread_id
                }
            }

            snapshot = audit_graph.get_state(config)

            if snapshot is None or not snapshot.values:
                st.error("Saved audit not found.")

            elif not snapshot.interrupts:
                st.warning(
                    "This audit has no pending human review."
                )

            else:
                values = dict(snapshot.values)

                st.session_state.thread_id = thread_id
                st.session_state.current_encounter = (
                    values.get("encounter_id")
                )
                st.session_state.last_result = values
                st.session_state.final_result = None
                st.session_state.interrupt_payload = (
                    snapshot.interrupts[0].value
                )
                st.session_state.audit_running = False
                st.session_state.audit_error = None
                st.session_state.node_trace = []
                st.session_state.tool_trace = []

                st.rerun()


    if st.button(
        "＋ New Audit",
        use_container_width=True,
    ):

        reset_audit()

        st.rerun()


# ================================================================
# HEADER
# ================================================================

encounter = (
    st.session_state.current_encounter
    or "No case selected"
)

has_case = (
    encounter != "No case selected"
)

st.markdown(
    f"""
    <div class="topbar">

        <div>

            <div class="page-title">
                Compliance Intelligence
            </div>

            <div class="page-subtitle">
                Evidence-based review of healthcare encounters
                with human oversight.
            </div>

        </div>

        <div>

            <span class="status-chip chip-blue">
                AI PROVIDER ·
                {html.escape(provider.upper())}
            </span>

        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ================================================================
# QUICK AUDIT BAR
# ================================================================

q1, q2, q3 = st.columns(
    [
        2.4,
        1,
        1,
    ]
)

with q1:

    quick_id = st.text_input(
        "Encounter ID",
        value=(
            encounter
            if has_case
            else ""
        ),
        placeholder="Enter encounter ID",
        label_visibility="collapsed",
    )


with q2:
    if st.button(
        "🔎 Analyze Encounter",
        disabled=not quick_id.strip()
        or st.session_state.audit_running,
        use_container_width=True,
    ):
        run_audit(
            quick_id.strip()
        )

        st.rerun()


with q3:

    if st.button(
        "↻ Reset",
        use_container_width=True,
    ):

        reset_audit()

        st.rerun()


# ================================================================
# EMPTY STATE
# ================================================================

if not has_case:

    st.markdown(
        """
        <div class="panel"
             style="
                 margin-top:1rem;
                 text-align:center;
                 padding:3rem;
             ">

            <div style="font-size:2.5rem;">
                🏥
            </div>

            <div style="
                font-size:1.35rem;
                font-weight:800;
                margin-top:0.6rem;
            ">
                Start a compliance audit
            </div>

            <div style="
                color:#6f7887;
                max-width:650px;
                margin:0.5rem auto;
            ">
                Enter an encounter ID above.
                The audit graph will gather clinical,
                billing, statistical-risk and policy
                evidence before human review.
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.stop()


# ================================================================
# CURRENT RESULT
# ================================================================

result = (
    st.session_state.last_result
    or st.session_state.final_result
    or {}
)

payload = (
    st.session_state.interrupt_payload
    or {}
)


# ================================================================
# DISPLAY DATA
# ================================================================

conclusion = (
    payload.get(
        "agent_conclusion"
    )
    if isinstance(payload, dict)
    else ""
)

if not conclusion:

    conclusion = (
        latest_message(result)
        or "The audit agent is evaluating the available evidence."
    )


backend_status = (result.get("audit_status") if isinstance(result, dict) else None)
if st.session_state.interrupt_payload:
    audit_status = "PENDING HUMAN REVIEW"
elif backend_status == "conclusive":
    audit_status = "ASSESSMENT APPROVED BY HUMAN"
elif backend_status == "inconclusive":
    audit_status = "INCONCLUSIVE — MANUAL FOLLOW-UP"
elif st.session_state.audit_running:
    audit_status = "IN PROGRESS"
elif st.session_state.audit_error:
    audit_status = "ERROR"
else:
    audit_status = "REVIEW STATUS UNVERIFIED"

clinical_raw = get_state_value(
    result,
    [
        "clinical_evidence",
        "clinical_findings",
        "clinical",
    ],
    "",
)

billing_raw = get_state_value(
    result,
    [
        "billing_evidence",
        "billing_findings",
        "billing",
    ],
    "",
)

ml_raw = get_state_value(
    result,
    [
        "ml_risk_score",
        "risk_score",
        "model_risk_score",
        "ml",
        "risk",
    ],
    "",
)

policy_raw = get_state_value(
    result,
    [
        "policy_evidence",
        "policy_guidance",
        "policy",
        "retrieved_policy",
    ],
    "",
)



# Evidence is collected directly by LangGraph nodes.
# Do not depend on legacy LLM tool-call messages.

clinical_ran = (
    isinstance(clinical_raw, dict)
    and bool(clinical_raw)
)

billing_ran = (
    isinstance(billing_raw, dict)
    and bool(billing_raw)
)

risk_ran = (
    isinstance(ml_raw, dict)
    and ml_raw.get("ml_mismatch_probability") is not None
)

# A no_policy_topic_matched result still means
# policy selection was evaluated.
policy_ran = (
    isinstance(policy_raw, list)
    and len(policy_raw) > 0
)

risk_display = format_risk_score(
    ml_raw.get("ml_mismatch_probability")
    if isinstance(ml_raw, dict)
    else None
)



# ================================================================
# CASE CONCLUSION
# ================================================================
status_text = safe_text(audit_status)
conclusion_text = safe_text(conclusion)

validation = result.get("assessment_validation") if isinstance(result, dict) else None
if not isinstance(validation, dict) and isinstance(payload, dict):
    validation = payload.get("assessment_validation")
validation = validation if isinstance(validation, dict) else {}
validation_passed = validation.get("passed") is True

with st.container(border=True):
    st.caption(f"AUDIT ASSESSMENT · {encounter}")
    st.subheader(status_text)
    st.markdown(conclusion_text.replace("$", r"\$"))


# Independently display unresolved structured evidence flags.
unresolved_flags = []

if isinstance(clinical_raw, dict):
    if clinical_raw.get("clinical_mismatch") is True:
        unresolved_flags.append("Clinical mismatch")

if isinstance(billing_raw, dict):
    if billing_raw.get("high_acuity_proc_in_wellness") is True:
        unresolved_flags.append("High-acuity procedure in wellness")

if isinstance(ml_raw, dict):
    if ml_raw.get("ml_flagged") is True:
        unresolved_flags.append("ML mismatch risk flag")

if unresolved_flags:
    st.warning(
        "Potential concerns requiring review: "
        + ", ".join(unresolved_flags)
        + ". These signals do not prove noncompliance."
    )

    if backend_status == "conclusive":
        st.info(
            "The reviewer approved the AI assessment. "
            "The flagged concerns have not necessarily been resolved."
        )


if st.session_state.audit_running:
    st.info("Audit processing — assessment validation pending.")

elif backend_status == "inconclusive" and not st.session_state.interrupt_payload:
    st.info(
        "Review closed without approval. "
        "Manual follow-up is required."
    )

elif validation:
    if validation_passed:
        st.success(
            "Assessment passed the implemented validation checks "
            "(not a compliance determination)."
        )
    else:
        st.error(
            "Assessment validation failed. "
            "Human approval is blocked."
        )
        for issue in validation.get("issues", []):
            st.write(f"• {issue}")

else:
    st.warning(
        "Assessment validation is missing; "
        "approval must remain blocked."
    )

# Key source-of-truth findings, independent of Llama's wording.
if isinstance(clinical_raw, dict) or isinstance(billing_raw, dict):
    st.markdown("#### Verified structured signals")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        mismatch = clinical_raw.get("clinical_mismatch") if isinstance(clinical_raw, dict) else None
        st.metric("Clinical mismatch flag", "Yes" if mismatch is True else "No" if mismatch is False else "Unavailable")
    with s2:
        completeness = clinical_raw.get("evidence_completeness_score") if isinstance(clinical_raw, dict) else None
        st.metric("Processed evidence completeness", f"{completeness:.0%}" if isinstance(completeness, (int, float)) else "Unavailable")
    with s3:
        high_acuity = billing_raw.get("high_acuity_proc_in_wellness") if isinstance(billing_raw, dict) else None
        st.metric("Wellness high-acuity flag", "Yes" if high_acuity is True else "No" if high_acuity is False else "Unavailable")
    with s4:
        coverage = clinical_raw.get("procedure_reason_coverage") if isinstance(clinical_raw, dict) else None
        st.metric("Documented procedure reasons", f"{coverage:.0%}" if isinstance(coverage, (int, float)) else "Unavailable")

# ================================================================

# METRICS
# ================================================================

m1, m2, m3, m4 = st.columns(4)


with m1:

    value = (
        "Evaluated"
        if clinical_ran
        else "Not run"
    )

    note = (
        "Clinical evidence collected"
        if clinical_ran
        else "Clinical evidence unavailable"
    )

    st.markdown(
        f"""
        <div class="metric">

            <div class="metric-label">
                Clinical Review
            </div>

            <div class="metric-value">
                🩺 {value}
            </div>

            <div class="metric-note">
                {html.escape(note)}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with m2:

    value = (
        "Evaluated"
        if billing_ran
        else "Not run"
    )

    note = (
        "Billing evidence collected"
        if billing_ran
        else "Billing evidence unavailable"
    )

    st.markdown(
        f"""
        <div class="metric">

            <div class="metric-label">
                Billing Review
            </div>

            <div class="metric-value">
                💰 {value}
            </div>

            <div class="metric-note">
                {html.escape(note)}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with m3:

    value = (
        risk_display
        if risk_ran
        else "Not run"
    )

    note = (
        "ML risk score computed"
        if risk_ran
        else "ML risk score unavailable"
    )

    st.markdown(
        f"""
        <div class="metric">

            <div class="metric-label">
                Statistical Risk
            </div>

            <div class="metric-value">
                🤖 {html.escape(value)}
            </div>

            <div class="metric-note">
                {html.escape(note)}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with m4:

    value = (
        "Evaluated"
        if policy_ran
        else "Not run"
    )

    note = (
        "Policy selection evaluated"
        if policy_ran
        else "Policy evidence unavailable"
    )

    st.markdown(
        f"""
        <div class="metric">

            <div class="metric-label">
                Policy Evidence
            </div>

            <div class="metric-value">
                📚 {value}
            </div>

            <div class="metric-note">
                {html.escape(note)}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ================================================================
# PAGE 1 — AUDIT CASE
# ================================================================

if page == "Audit Case":

    left, right = st.columns(
        [
            1.35,
            0.85,
        ]
    )

    with left:

        st.markdown(
            """
            <div class="panel">

                <div class="panel-title">
                    What does this result mean?
                </div>

                <div class="panel-subtitle">
                    Plain-language explanation for
                    clinical and compliance professionals.
                </div>

                <div class="plain-answer">
                    The system does not make the final
                    compliance decision. It gathers evidence
                    from the configured tools, identifies
                    possible inconsistencies, retrieves
                    relevant policy guidance, and presents
                    the resulting assessment for human review.
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='height:0.8rem'></div>",
            unsafe_allow_html=True,
        )

        e1, e2 = st.columns(2)

        with e1:
            with st.container(border=True):
                st.markdown("#### 🩺 Clinical Evidence")
                if isinstance(clinical_raw, dict) and clinical_raw:
                    st.json(clinical_raw, expanded=False)
                else:
                    st.info("Clinical evidence unavailable.")

        with e2:
            with st.container(border=True):
                st.markdown("#### 💰 Billing Evidence")
                if isinstance(billing_raw, dict) and billing_raw:
                    st.json(billing_raw, expanded=False)
                else:
                    st.info("Billing evidence unavailable.")

    with right:

        st.markdown(
            """
            <div class="panel">

                <div class="panel-title">
                    Decision in plain language
                </div>

                <div class="panel-subtitle">
                    Current state of the audit.
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.interrupt_payload:

            st.warning(
                "The audit graph is waiting for an authorized "
                "human-review decision."
            )

        elif st.session_state.final_result:

            if backend_status == "conclusive":
                st.success("Human-approved assessment. This is not an autonomous compliance determination.")
            elif backend_status == "inconclusive":
                st.warning("Investigation ended inconclusively; manual follow-up is required.")
            else:
                st.warning("Graph returned without a pending review interrupt; verify audit lifecycle state.")

        elif st.session_state.audit_running:

            st.info(
                "The audit graph is currently executing."
            )

        else:

            st.info(
                "No final graph result is currently available."
            )

        st.caption(
            "ML risk is supporting evidence only. "
            "Policy evidence should be inspected before "
            "a compliance determination."
        )


# ================================================================
# PAGE 2 — EVIDENCE
# ================================================================

elif page == "Evidence & Analysis":

    st.markdown(
        """
        <div class="panel-title">
            Evidence & Analysis
        </div>

        <div class="panel-subtitle">
            Inspect the evidence actually exposed by the audit graph.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 🩺 Clinical")
        st.json(clinical_raw if isinstance(clinical_raw, dict) else {}, expanded=False)
    with c2:
        st.markdown("#### 💰 Billing")
        st.json(billing_raw if isinstance(billing_raw, dict) else {}, expanded=False)
    with c3:
        st.markdown("#### 🤖 ML Risk")
        st.json(ml_raw if isinstance(ml_raw, dict) else {}, expanded=False)

    # ------------------------------------------------------------
    # REAL EXECUTION FLOW
    # ------------------------------------------------------------

    flow_placeholder = st.empty()

    render_live_flow(
        flow_placeholder,
        active_node=(
            st.session_state.active_node
        ),
        finished=bool(
            st.session_state.final_result
        ),
    )

    st.markdown(
        "<div style='height:1rem'></div>",
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(
        [
            1.2,
            0.8,
        ]
    )

    with g1:

        st.markdown(
            """
            <div class="panel">

                <div class="panel-title">
                    Actual Graph Nodes
                </div>

                <div class="panel-subtitle">
                    Nodes observed during this audit execution.
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.node_trace:

            for node in st.session_state.node_trace:

                icon, label, _ = classify_node(
                    node
                )

                st.markdown(
                    f"""
                    **{icon} {label}**

                    Graph node: `{node}`
                    """
                )

        else:

            st.info(
                "No graph nodes have been captured yet."
            )

    with g2:

        st.markdown(
            """
            <div class="panel">

                <div class="panel-title">
                    Policy Evidence
                </div>

                <div class="panel-subtitle">
                    Retrieved policy evidence exposed by the graph.
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        if policy_raw:

            st.code(
                safe_text(
                    policy_raw
                )[:10000],
                language="text",
            )

        else:

            st.info(
                "No policy evidence value is currently "
                "exposed by the graph state."
            )

    with st.expander("Raw audit graph state", expanded=False):

        st.json(
            result
        )


# ================================================================
# PAGE 3 — HUMAN REVIEW
# ================================================================

else:

    st.markdown(
        """
        <div class="panel-title">
            Review & Decision
        </div>

        <div class="panel-subtitle">
            The AI provides an assessment; the authorized
            human reviewer makes the final decision.
        </div>
        """,
        unsafe_allow_html=True,
    )



    # ------------------------------------------------------------
    # INTERRUPT PRESENT
    # ------------------------------------------------------------

    if st.session_state.interrupt_payload:

        st.info("Review required. Refer to the validation status above before taking action.")

        feedback = st.text_area(
            "Follow-up investigation query",
            placeholder=(
                "Tell the AI what to investigate further, "
                "which findings to reconsider, and what "
                "you want in the revised assessment."
            ),
            key="reviewer_feedback_box",
        )

        r1, r2, r3 = st.columns(3)

        # BUTTON 1: Approve
        with r1:
            if st.button(
                "✅ Approve Assessment",
                use_container_width=True,
                disabled=(
                    not validation_passed
                    or backend_status == "inconclusive"
                ),
            ):
                if resume_audit("approve", feedback):
                    st.rerun()

        # BUTTON 2: Investigate further
        with r2:
            if st.button(
                "🔍 Investigate More",
                use_container_width=True,
                disabled=not feedback.strip(),
            ):
                if resume_audit("more_evidence", feedback):
                    st.rerun()

        # BUTTON 3: Reject assessment
        with r3:
            if st.button(
                "❌ Reject & Close",
                use_container_width=True,
            ):
                if resume_audit("reject", feedback):
                    st.rerun()


    # ------------------------------------------------------------
    # FINAL RESULT
    # ------------------------------------------------------------

    elif st.session_state.final_result:

        if backend_status == "conclusive":
            st.success("Assessment was approved by a human reviewer.")
        elif backend_status == "inconclusive":
            st.warning("Inconclusive: manual investigation is required.")
        else:
            st.warning("Graph ended without a recorded human approval; inspect status.")

        with st.expander(
            "Raw graph result (technical details)",
            expanded=False,
        ):
            st.json(st.session_state.final_result)
# 4f41385b-e848-4c05-86f6-90f79bdb5ba4
    # ------------------------------------------------------------
    # RUNNING
    # ------------------------------------------------------------

    elif st.session_state.audit_running:

        st.info(
            "The audit graph is currently running."
        )

    else:

        st.info(
            "No human-review interrupt is currently pending."
        )



# ================================================================
# AUDIT REPORT EXPORT
# ================================================================

if (
    isinstance(result, dict)
    and result.get("encounter_id")
    and st.session_state.thread_id
    and not st.session_state.audit_running
    and (
        st.session_state.interrupt_payload
        or st.session_state.final_result
    )
):
    with st.expander("📄 Save Audit Report", expanded=False):

        report_label = st.text_input(
            "Report label",
            value="Audit assessment",
            key="report_label",
        )

        include_queries = st.checkbox(
            "Include reviewer queries (synthetic cases only)",
            value=False,
            key="include_report_queries",
        )

        if st.button(
            "Generate Report + Audit Log",
            key="generate_audit_report",
        ):
            try:
                log_path, report_path = save_audit_snapshot(
                    result,
                    thread_id=st.session_state.thread_id,
                    pending_review=bool(
                        st.session_state.interrupt_payload
                    ),
                    label=report_label,
                    node_trace=st.session_state.node_trace,
                    include_reviewer_queries=include_queries,
                )

                st.session_state["last_audit_export"] = {
                    "thread_id": st.session_state.thread_id,
                    "log": str(log_path),
                    "report": str(report_path),
                }

                st.success("Audit report and log saved.")

            except Exception as exc:
                st.error(f"Report generation failed: {exc}")

        saved = st.session_state.get("last_audit_export")

        if (
            saved
            and saved["thread_id"] == st.session_state.thread_id
        ):
            from pathlib import Path

            log_file = Path(saved["log"])
            report_file = Path(saved["report"])

            if log_file.is_file() and report_file.is_file():
                st.download_button(
                    "Download Audit Log (JSON)",
                    data=log_file.read_bytes(),
                    file_name=log_file.name,
                    mime="application/json",
                )

                st.download_button(
                    "Download Audit Report (Markdown)",
                    data=report_file.read_bytes(),
                    file_name=report_file.name,
                    mime="text/markdown",
                )



# ================================================================
# GLOBAL LIVE TRACE
# ================================================================

st.markdown(
    "<div style='height:1rem'></div>",
    unsafe_allow_html=True,
)

global_trace_placeholder = st.empty()

render_live_trace(
    global_trace_placeholder,
    active_node=(
        st.session_state.active_node
    ),
)


# ================================================================
# FOOTER
# ================================================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#9aa1ad;
        font-size:0.72rem;
        margin-top:2rem;
    ">
        MedAudit · Evidence-based compliance decision support ·
        Human review remains the final authority
    </div>
    """,
    unsafe_allow_html=True,
)
