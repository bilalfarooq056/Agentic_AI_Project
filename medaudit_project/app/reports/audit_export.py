"""MedAudit: explicit audit snapshot exports for synthetic demonstration cases.

Copy to app/reports/audit_export.py. No extra pip dependencies.
Never export real patient data, credentials, or private reviewer text to a public repository.
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _message_parts(message: Any) -> tuple[str, str]:
    if isinstance(message, dict):
        return str(message.get("type") or message.get("role") or ""), _plain(message.get("content"))
    return str(getattr(message, "type", "")), _plain(getattr(message, "content", ""))


def _format(value: Any) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _pct(value: Any) -> str:
    try:
        return f"{100 * float(value):.1f}%"
    except (TypeError, ValueError):
        return "Not available"


def _policy_summary(items: Any) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return summaries
    for item in items:
        if not isinstance(item, dict):
            continue
        summaries.append({
            "topic": item.get("topic"),
            "expected_policy_id": item.get("expected_policy_id"),
            "status": item.get("status"),
            "applicability_verified": item.get("applicability_verified", False),
            "matched_procedures": item.get("matched_procedures"),
        })
    return summaries


def save_audit_snapshot(
    state: Mapping[str, Any],
    *,
    thread_id: str,
    pending_review: bool,
    output_root: str | Path = "outputs",
    include_reviewer_queries: bool = False,
    node_trace: list[str] | None = None,
    label: str = "",
) -> tuple[Path, Path]:
    """Save a timestamped JSON log and Markdown report. Call only on user action.

    Intended for synthetic portfolio examples; do not use for PHI without
    appropriate access controls, consent, retention and redaction processes.
    """
    if not isinstance(state, Mapping) or not state.get("encounter_id"):
        raise ValueError("A completed or paused audit state with encounter_id is required")
    if not thread_id:
        raise ValueError("A unique audit thread ID is required")

    c = state.get("clinical_evidence") or {}
    b = state.get("billing_evidence") or {}
    ml = state.get("ml_risk_score") or {}
    validation = state.get("assessment_validation") or {}
    for val in (c, b, ml, validation):
        if not isinstance(val, dict):
            raise ValueError("Expected structured clinical, billing, ML and validation dictionaries")

    status = state.get("audit_status")
    if pending_review:
        lifecycle = "PENDING HUMAN REVIEW"
    elif status == "conclusive":
        lifecycle = "ASSESSMENT APPROVED BY HUMAN"
    elif status == "inconclusive":
        lifecycle = "INCONCLUSIVE — MANUAL FOLLOW-UP"
    else:
        lifecycle = "ENDED — STATUS REQUIRES INSPECTION"

    assessments: list[str] = []
    reviewer_queries: list[str] = []
    for message in state.get("messages") or []:
        kind, content = _message_parts(message)
        if kind in {"ai", "assistant"} and content.strip():
            assessments.append(content.strip()[:20000])
        if include_reviewer_queries and kind in {"human", "user"} and content.startswith("Compliance manager feedback:"):
            reviewer_queries.append(content.strip()[:5000])

    clinical = {
        "evidence_status": c.get("evidence_status"),
        "clinical_mismatch": c.get("clinical_mismatch"),
        "procedure_reason_coverage": c.get("procedure_reason_coverage"),
        "processed_evidence_completeness_score": c.get("evidence_completeness_score"),
        "weak_relationship_ratio": c.get("weak_relationship_ratio"),
    }
    billing = {
        "encounter_class": b.get("encounter_class"),
        "high_acuity_proc_in_wellness": b.get("high_acuity_proc_in_wellness"),
        "procedure_cost_to_class_median_ratio": b.get("procedure_cost_to_class_median_ratio"),
        "total_procedure_cost": b.get("total_procedure_cost"),
    }
    ml_summary = {
        "ml_mismatch_probability": ml.get("ml_mismatch_probability"),
        "ml_flagged": ml.get("ml_flagged"),
        "threshold_used": ml.get("threshold_used"),
    }

    now = datetime.now(timezone.utc)
    data = {
        "schema_version": "1.0",
        "exported_at_utc": now.isoformat(),
        "label": label.strip()[:100],
        "encounter_id": state.get("encounter_id"),
        "thread_id": thread_id,
        "lifecycle_status": lifecycle,
        "backend_audit_status": status,
        "agent_error_type": state.get("agent_error"),
        "iteration": state.get("iteration"),
        "max_iterations": state.get("max_iterations"),
        "validation": {"passed": validation.get("passed"), "issues": validation.get("issues") or []},
        "clinical_evidence_summary": clinical,
        "billing_evidence_summary": billing,
        "ml_risk_summary": ml_summary,
        "policy_candidates": _policy_summary(state.get("policy_evidence")),
        "assessment_versions": assessments,
        "reviewer_follow_up_queries": reviewer_queries,
        "observed_graph_nodes": list(node_trace or []),
        "note": "AI assessment approval is not a clinical or legal compliance determination. RAG policy applicability is unverified unless stated otherwise.",
    }
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", _plain(state["encounter_id"]))[:80]
    stem = f"{safe_id}_{now.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(3)}"
    root = Path(output_root)
    logs_dir = root / "audit_logs"
    reports_dir = root / "audit_reports"
    logs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{stem}.json"
    report_path = reports_dir / f"{stem}.md"

    lines = [
        "# MedAudit — Audit Snapshot",
        "",
        f"**Label:** {_format(data['label'])}",
        f"**Encounter ID:** `{data['encounter_id']}`",
        f"**Audit thread:** `{thread_id}`",
        f"**Export time (UTC):** {data['exported_at_utc']}",
        f"**Review status:** **{lifecycle}**",
        f"**Assessment attempts recorded:** {len(assessments)}",
        "",
        "> Human approval accepts the *assessment*; it does not certify clinical or billing compliance.",
        "",
        "## Structured findings",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Clinical evidence status | {_format(clinical['evidence_status'])} |",
        f"| Clinical mismatch | {_format(clinical['clinical_mismatch'])} |",
        f"| Procedure reason coverage | {_pct(clinical['procedure_reason_coverage'])} |",
        f"| Processed evidence completeness | {_pct(clinical['processed_evidence_completeness_score'])} |",
        f"| Wellness high-acuity flag | {_format(billing['high_acuity_proc_in_wellness'])} |",
        f"| Procedure cost / class median (unitless) | {_format(billing['procedure_cost_to_class_median_ratio'])} |",
        f"| ML mismatch probability | {_pct(ml_summary['ml_mismatch_probability'])} |",
        f"| ML flagged | {_format(ml_summary['ml_flagged'])} |",
        "",
        "## Validation",
        "",
        f"- Passed implemented checks: **{_format(validation.get('passed'))}**",
    ]
    for issue in validation.get("issues") or []:
        lines.append(f"- Issue: {_plain(issue).replace(chr(10), ' ')[:500]}")
    lines.extend(["", "## Observed graph nodes", ""])
    if node_trace:
        lines.extend(f"- `{node}`" for node in node_trace)
    else:
        lines.append("- Not included in this snapshot.")
    lines.extend(["", "## Policy candidates", ""])
    policies = data["policy_candidates"]
    if policies:
        for p in policies:
            lines.append(
                f"- Topic: {_format(p['topic'])}; policy: {_format(p['expected_policy_id'])}; "
                f"status: {_format(p['status'])}; applicability verified: {_format(p['applicability_verified'])}"
            )
    else:
        lines.append("- No policy candidates recorded in the exported state.")
    if reviewer_queries:
        lines.extend(["", "## Reviewer follow-up instructions", ""])
        for i, q in enumerate(reviewer_queries, 1):
            lines.extend([f"### Query {i}", "", q, ""])
    lines.extend(["", "## AI assessments and reassessments", ""])
    if assessments:
        for i, assessment in enumerate(assessments, 1):
            lines.extend([f"### Assessment {i}", "", assessment.replace("$", r"\$"), ""])
    else:
        lines.append("No AI assessment is available in this snapshot.")
    lines.extend(["", "## Limitations", "", "- Evidence comes from the processed encounter fields; it may not represent a complete clinical record.", "- ML is supporting evidence only.", "- Policy retrieval is not independent applicability verification.", "- Further investigation here means reassessment of available evidence unless external evidence is actually collected.", ""])

    log_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path, report_path
