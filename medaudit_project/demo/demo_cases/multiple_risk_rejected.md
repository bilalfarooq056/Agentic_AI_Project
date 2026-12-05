# MedAudit — Audit Snapshot

> **Synthetic, precomputed demonstration.** The human reviewer rejected this assessment. Automated validation passed, but manual follow-up is required. AI-generated assumptions, including claims about record completeness, are not independently verified.


**Label:** Multiple Risk Signals - Human Rejected
**Encounter ID:** `4f41385b-e848-4c05-86f6-90f79bdb5ba4`
**Export time (UTC):** 2026-12-05T09:36:33.308785+00:00
**Review status:** **INCONCLUSIVE — MANUAL FOLLOW-UP**
**Assessment attempts recorded:** 1

> Human approval accepts the *assessment*; it does not certify clinical or billing compliance.

## Structured findings

| Check | Value |
|---|---|
| Clinical evidence status | REASON_DOES_NOT_MATCH |
| Clinical mismatch | Yes |
| Procedure reason coverage | 33.3% |
| Processed evidence completeness | 50.0% |
| Wellness high-acuity flag | Yes |
| Procedure cost / class median (unitless) | 84.45645409243156 |
| ML mismatch probability | 35.3% |
| ML flagged | Yes |

## Validation

- Passed implemented checks: **Yes**

## Observed graph nodes

- Not included in this snapshot.

## Policy candidates

- Topic: bone_density; policy: 150.3; status: candidate_excerpts_retrieved; applicability verified: No

## AI assessments and reassessments

### Assessment 1

**Audit Conclusion:**

**Verdict:** Potential clinical compliance concern

**Key Evidence:**

* Clinical evidence: procedure_reason_coverage = 0.3333333333333333 (33.33% of procedures have a documented procedure-specific reason)
* Clinical evidence: evidence_status = REASON_DOES_NOT_MATCH (the documented encounter reason does not match the diagnosis according to the available clinical evidence)
* Clinical evidence: clinical_mismatch = true (an important signal that requires investigation)
* Clinical evidence: evidence_completeness_score = 0.5 (the clinical record is incomplete)
* Billing evidence: procedure_cost_to_class_median_ratio = 84.45645409243156 (the total procedure cost exceeds the encounter-class median)
* ML risk score: ml_mismatch_probability = 0.3533 (a supporting statistical signal only)

**Interpretation:**

The clinical evidence indicates that there may be a clinical compliance concern. The procedure_reason_coverage is low, indicating that only 33.33% of procedures have a documented procedure-specific reason. The evidence_status is REASON_DOES_NOT_MATCH, which suggests that the documented encounter reason does not match the diagnosis. The clinical_mismatch flag is true, indicating that there may be a discrepancy between the documented reason and the diagnosis. Additionally, the evidence_completeness_score is 0.5, indicating that the clinical record is incomplete.

The billing evidence shows that the total procedure cost exceeds the encounter-class median, which may indicate overbilling. However, this alone is not sufficient to establish a billing anomaly or compliance concern.

The ML risk score indicates a potential mismatch, but this is a supporting statistical signal only and should not override direct clinical or billing evidence.

**Policy Grounding:**

No directly applicable policy was found in the policy evidence. The policy topic "bone_density" was matched, but the applicability was not verified.

**Recommended Action:**

Further investigation is required to verify the clinical compliance concern. The clinical record should be reviewed to ensure that all procedures have a documented procedure-specific reason, and the documented encounter reason should be verified to match the diagnosis. Additionally, the billing evidence should be reviewed to ensure that the total procedure cost is accurate and compliant with Medicare requirements.

**Important Limitations/Caveats:**

* The clinical evidence is incomplete, which may impact the accuracy of the clinical compliance concern.
* The billing evidence is based on a unitless ratio, which may not accurately reflect the total procedure cost.
* The ML risk score is a supporting statistical signal only and should not override direct clinical or billing evidence.

**Assumptions:**

* The clinical record is accurate and complete.
* The billing evidence is accurate and compliant with Medicare requirements.
* The ML risk score is a reliable indicator of potential clinical compliance concerns.

Note: This audit conclusion is based on the available evidence and should be reviewed and verified by a human compliance reviewer.


## Limitations

- Evidence comes from the processed encounter fields; it may not represent a complete clinical record.
- ML is supporting evidence only.
- Policy retrieval is not independent applicability verification.
- Further investigation here means reassessment of available evidence unless external evidence is actually collected.
