from langchain_core.tools import tool

from app.rag.retriever import retrieve_policy
MIN_POLICY_SIMILARITY = 0.55

@tool
def get_policy_guidance(query: str, top_k: int = 3) -> list[dict]:
    """
    Use this tool when you need to ground a claim about coverage or
    billing rules in actual CMS/HHS policy text — e.g. to confirm
    whether a service is covered under Medicare, what the documented
    limitations are, or to cite a specific policy in the final report.

    Always call this before citing a policy in the correction report —
    never state a coverage rule from memory alone.

    Args:
        query: A natural-language question about coverage/billing rules,
            e.g. "Is HIV screening covered for Medicare beneficiaries?".
        top_k: How many top-matching policy excerpts to return (default 3).

    Returns:
        A list of dictionaries containing policy text, similarity
        scores, policy IDs, titles, sections, and source URLs.

        Returns an empty list if no retrieved policy meets the
        provisional similarity threshold. This does not establish
        compliance or noncompliance.


    """
    matches = retrieve_policy(query, top_k=top_k)

    # Exclude weak semantic matches.
    # This threshold is provisional, not proof of policy applicability.
    matches = [
        m for m in matches
        if m.score >= MIN_POLICY_SIMILARITY
    ]
    return [
        {

            "text": m.text,
            "score": round(m.score, 4),
            "policy_id": m.policy_id,
            "title": m.title,
            "section": m.section,
            "source_url": m.source_url,
        }
        for m in matches
    ]