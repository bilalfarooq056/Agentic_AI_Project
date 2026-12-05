
import re

from langchain_core.messages import AIMessage


def assessment_validation_node(state: dict) -> dict:
    """
    LangGraph node that validates the AI assessment.

    Stores detected reasoning problems in graph state
    for subsequent review and routing decisions.

    A passing result does not guarantee full factual accuracy.
    """
    validation_result = validate_assessment(state)

    return {
        "assessment_validation": validation_result
    }


def validate_assessment(state: dict) -> dict:
    """
    Check an AI-generated assessment against known evidence.

    This is an initial rule-based validator, not a complete
    factual accuracy or compliance verification system.
    """

    assessment = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, AIMessage)
            and isinstance(message.content, str)
            and message.content.strip()
        ),
        "",
    )

    issues = []

    clinical = state.get("clinical_evidence") or {}
    billing = state.get("billing_evidence") or {}
    ml = state.get("ml_risk_score") or {}
    policy = state.get("policy_evidence")

    def contains(pattern):
        return bool(
            re.search(
                pattern,
                assessment,
                flags=re.IGNORECASE | re.DOTALL,
            )
        )

    if not assessment:
        issues.append("Missing AI assessment.")

    # A retrieved policy status list is not null evidence.

    # Detect false claims that policy evidence was not collected.
    # Do not flag correct statements such as "is not null".
    if policy is not None and contains(
        r"policy[_ ]evidence[^\n.]{0,120}?"
        r"(?:\b(?:is|was)\s+null\b|"
        r"\b(?:has|had)\s+not\s+(?:yet\s+)?been\s+collected\b)"
    ):
        issues.append(
            "Assessment incorrectly states that policy "
            "evidence is null or has not been collected."
        )


    # Procedure-reason coverage is documentation coverage.
    if clinical and contains(
        r"procedure_reason_coverage.{0,150}"
        r"(?:no coverage for the procedure|"
        r"not covered by medicare|"
        r"no insurance coverage)"
    ):
        issues.append(
            "Procedure reason coverage was confused "
            "with insurance coverage."
        )

    # Collected evidence should not be categorically dismissed.
    if billing and contains(
        r"billing evidence.{0,100}"
        r"(?:not relevant|irrelevant|"
        r"does not provide any relevant)"
    ):
        issues.append(
            "Billing evidence was dismissed despite "
            "being available."
        )

    if ml and contains(
        r"ml(?:[- ]risk)?(?: score| evidence)?.{0,100}"
        r"(?:not relevant|irrelevant)"
    ):
        issues.append(
            "ML evidence was dismissed despite "
            "being available."
        )


    # Check whether key numerical evidence was reported.
    # These checks support review; they do not prove that
    # the numbers were interpreted correctly.


    # Check numerical presence using actual numeric values,
    # not string representations of rounded numbers.

    ratio = billing.get("procedure_cost_to_class_median_ratio")

    if ratio is not None:
        ratio = float(ratio)

        reported_numbers = [
            float(match.group())
            for match in re.finditer(
                r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)",
                assessment,
            )
        ]

        ratio_present = any(
            abs(number - ratio) <= 0.0006
            for number in reported_numbers
        )

        if not ratio_present:
            issues.append(
                "Assessment omits the numerical "
                "procedure-cost-to-class-median ratio."
            )


    probability = ml.get("ml_mismatch_probability")

    if probability is not None:
        probability = float(probability)

        probability_representations = [
            f"{probability:.3f}",
            f"{probability:.4f}",
            f"{probability * 100:.1f}%",
        ]

        if not any(
            value in assessment
            for value in probability_representations
        ):
            issues.append(
                "Assessment omits the numerical "
                "ML mismatch probability."
            )


    # Validate numbers associated with specific evidence fields.
    def extract_labeled_number(label_pattern):
        match = re.search(
            rf"(?:{label_pattern})"
            r"\s*(?:(?:is|was|equals|approximately|about)\s+|[:=]\s*)*"
            r"(-?\d+(?:\.\d+)?)\s*(%)?",
            assessment,
            flags=re.IGNORECASE,
        )

        if not match:
            return None

        value = float(match.group(1))

        if match.group(2):
            value /= 100

        return value

    # Check reported billing ratio.
    actual_ratio = billing.get(
        "procedure_cost_to_class_median_ratio"
    )

    reported_ratio = extract_labeled_number(
        r"procedure[-_ ]cost[-_ ]to[-_ ]class[-_ ]median[-_ ]ratio"
    )

    if actual_ratio is not None and reported_ratio is not None:
        actual_ratio = float(actual_ratio)

        tolerance = max(0.0006, abs(actual_ratio) * 0.01)

        if abs(reported_ratio - actual_ratio) > tolerance:
            issues.append(
                "Incorrect billing ratio: "
                f"reported {reported_ratio}, "
                f"expected approximately {actual_ratio:.4f}."
            )

    # Check reported ML mismatch probability.
    actual_probability = ml.get(
        "ml_mismatch_probability"
    )

    reported_probability = extract_labeled_number(
        r"ml[-_ ]mismatch[-_ ]probability"
    )

    if (
        actual_probability is not None
        and reported_probability is not None
    ):
        actual_probability = float(actual_probability)

        if abs(reported_probability - actual_probability) > 0.0006:
            issues.append(
                "Incorrect ML mismatch probability: "
                f"reported {reported_probability}, "
                f"expected approximately {actual_probability:.4f}."
            )


    # Detect unsupported investigation recommendations
    # based on a below-median cost ratio when no other
    # structured concern is flagged.

    cost_ratio = billing.get(
        "procedure_cost_to_class_median_ratio"
    )

    no_other_flags = (
        clinical.get("clinical_mismatch") is False
        and clinical.get("evidence_completeness_score") == 1.0
        and billing.get("high_acuity_proc_in_wellness") is False
        and ml.get("ml_flagged") is False
    )

    if (
        cost_ratio is not None
        and 0 <= float(cost_ratio) < 1.0
        and no_other_flags
        and contains(
            r"(?:\blow\b|\bbelow[- ]median\b)"
            r"[^.]{0,250}"
            r"\b(?:may|might|could)\s+"
            r"(?:indicate|suggest|warrant)"
            r"[^.]{0,100}"
            r"\bfurther investigation\b"
        )
    ):
        issues.append(
            "Below-median cost ratio was used to justify "
            "further investigation without another flagged "
            "structured concern."
        )


    # Detect incorrect use of a fully satisfied processed
    # completeness score as evidence of incompleteness.

    completeness = clinical.get(
        "evidence_completeness_score"
    )

    if completeness is not None and float(completeness) == 1.0:
        if contains(
            r"\bclinical (?:evidence|documentation) is incomplete\b"
            r"[^\n]{0,100}\b(?:as|because|due to)\b"
            r"[^\n]{0,100}\bevidence_completeness_score\b"
        ):
            issues.append(
                "Assessment incorrectly uses a completeness "
                "score of 1.0 to support an incomplete "
                "clinical-evidence finding. Relationship "
                "strength and documentation completeness "
                "must be evaluated separately."
            )


    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "verified_facts": {
            "clinical_status": clinical.get("evidence_status"),
            "procedure_reason_coverage": clinical.get(
                "procedure_reason_coverage"
            ),
            "billing_cost_ratio": billing.get(
                "procedure_cost_to_class_median_ratio"
            ),
            "ml_probability": ml.get(
                "ml_mismatch_probability"
            ),
            "policy_statuses": [
                item.get("status")
                for item in (policy or [])
            ],
        },
    }
