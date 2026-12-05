"""
app/rag/retriever.py

Semantic retrieval layer over the verified CMS/HHS policy corpus.

Loads the vector store built by app/rag/embeddings.py and exposes a
retrieve() function that the audit agent's tools can call to ground
its reasoning in real policy text (with citations), instead of the
LLM inventing coverage rules from memory.

Kept deliberately simple (NumPy + cosine similarity, no vector DB)
for transparency and debuggability, matching the design decision made
in notebooks/synthea/07_policy_embeddings.ipynb. Swap in FAISS/Chroma
later behind this same retrieve() interface if the corpus grows.
"""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
EMBEDDINGS_FILE = BASE_DIR / "data" / "processed" / "policies" / "policy_embeddings.npy"
METADATA_FILE = BASE_DIR / "data" / "processed" / "policies" / "policy_embedding_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class PolicyMatch:
    """A single retrieved policy chunk, ready to be cited in a report."""
    chunk_id: int
    text: str
    score: float
    policy_id: str
    policy_type: str
    title: str
    section: str
    source_url: str

    def citation(self) -> str:
        """Short human-readable citation string for use in reports."""
        return f"{self.title} ({self.policy_id}) — {self.section}, {self.source_url}"


class PolicyRetriever:
    """
    Loads the policy vector store once and serves retrieve() calls.

    Usage:
        retriever = PolicyRetriever()
        matches = retriever.retrieve("Is HIV screening covered for Medicare beneficiaries?")
    """

    def __init__(
        self,
        embeddings_file: Path = EMBEDDINGS_FILE,
        metadata_file: Path = METADATA_FILE,
        model_name: str = MODEL_NAME,
    ):
        if not embeddings_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(
                "Policy vector store not found. Run `python -m app.rag.embeddings` "
                f"first (expected {embeddings_file} and {metadata_file})."
            )

        self.vectors = np.load(embeddings_file)

        self.records: list[dict] = []
        with open(metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        if self.vectors.shape[0] != len(self.records):
            raise ValueError(
                "Embedding matrix and metadata are out of sync "
                f"({self.vectors.shape[0]} vectors vs {len(self.records)} records). "
                "Re-run app/rag/embeddings.py."
            )

        self.model = SentenceTransformer(model_name)

    def retrieve(self, query: str, top_k: int = 3) -> list[PolicyMatch]:
        """Return the top_k most semantically relevant policy chunks for a query."""

        # Validate the policy query.
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Policy query must be a non-empty string."
            )

        # Validate how many results are requested.
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= len(self.records)
        ):
            raise ValueError(
                f"top_k must be an integer between "
                f"1 and {len(self.records)}."
            )

        query = query.strip()
        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)


        scores = self.vectors @ query_vector

        # Provisional relevance threshold, calibrated on test queries.
        # A high similarity score does not prove policy applicability.
        min_similarity = 0.55

        eligible_indices = np.flatnonzero(
            scores >= min_similarity
        )

        # Rank only sufficiently similar policy chunks.
        top_indices = eligible_indices[
            np.argsort(scores[eligible_indices])[::-1]
        ][:top_k]


        matches = []
        for idx in top_indices:
            record = self.records[int(idx)]
            meta = record["metadata"]
            matches.append(
                PolicyMatch(
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    score=float(scores[idx]),
                    policy_id=meta["policy_id"],
                    policy_type=meta["policy_type"],
                    title=meta["title"],
                    section=meta["section"],
                    source_url=meta["source_url"],
                )
            )
        return matches


# ---------------------------------------------------------------------------
# Module-level singleton so tools/audit_agent.py can just do:
#   from app.rag.retriever import retrieve_policy
# without managing the model/vector-store lifecycle themselves.
# ---------------------------------------------------------------------------
_retriever: PolicyRetriever | None = None


def get_retriever() -> PolicyRetriever:
    global _retriever
    if _retriever is None:
        _retriever = PolicyRetriever()
    return _retriever


def retrieve_policy(query: str, top_k: int = 3) -> list[PolicyMatch]:
    """Convenience function — this is the one to wrap as a LangGraph tool."""
    return get_retriever().retrieve(query, top_k=top_k)


if __name__ == "__main__":
    # Quick manual smoke test, mirrors the sanity checks in
    # notebooks/synthea/07_policy_embeddings.ipynb section 9.
    test_queries = [
        "Is HIV screening covered for Medicare beneficiaries who meet the screening criteria?",
        "When is bone mineral density testing covered?",
        "What are the coverage limitations for pulmonary function testing?",
        "What services are included in an annual wellness visit?",
        "What are the requirements for medication therapy management under Medicare Part D?",
    ]
    r = get_retriever()
    for q in test_queries:
        print("\nQUERY:", q)
        for m in r.retrieve(q, top_k=3):
            print(f"  [{m.score:.4f}] {m.policy_id} — {m.section}")
