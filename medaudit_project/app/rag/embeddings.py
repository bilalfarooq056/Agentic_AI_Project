"""
app/rag/embeddings.py

Generates dense embeddings for the verified CMS/HHS policy chunks
(produced by notebooks/synthea/06_policy_ingestion.ipynb) and saves
them as a NumPy vector store.

This mirrors notebooks/synthea/07_policy_embeddings.ipynb, ported into
the application layer.

Run this once (or whenever policy_chunks.jsonl changes) to (re)build
the vector store:

    python -m app.rag.embeddings

Requires internet access to huggingface.co the first time it runs
(to download sentence-transformers/all-MiniLM-L6-v2).
"""
from pathlib import Path
import json

import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]  # project root
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "policies" / "policy_chunks.jsonl"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "policies"
EMBEDDINGS_FILE = OUTPUT_DIR / "policy_embeddings.npy"
METADATA_FILE = OUTPUT_DIR / "policy_embedding_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(chunks_file: Path = CHUNKS_FILE) -> list[dict]:
    """Load retrieval-ready policy chunks produced by 06_policy_ingestion."""
    if not chunks_file.exists():
        raise FileNotFoundError(
            f"Missing {chunks_file}. Run 06_policy_ingestion.ipynb first."
        )

    chunks = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError(f"{chunks_file} contained no chunks.")
    if not all("text" in c and "metadata" in c for c in chunks):
        raise ValueError("Every chunk must have a 'text' and 'metadata' field.")

    return chunks


def build_vector_store(
    chunks: list[dict],
    model_name: str = MODEL_NAME,
    embeddings_file: Path = EMBEDDINGS_FILE,
    metadata_file: Path = METADATA_FILE,
) -> tuple[np.ndarray, list[dict]]:
    """
    Embed all chunk texts with a SentenceTransformer model and persist
    the resulting vector matrix + metadata to disk.

    Returns (embeddings, records) so callers can use them immediately
    without a separate load step.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # unit-length vectors -> dot product == cosine similarity
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape[0] == len(chunks)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-4)

    np.save(embeddings_file, embeddings)

    records = []
    with open(metadata_file, "w", encoding="utf-8") as f:
        for idx, chunk in enumerate(chunks):
            record = {
                "chunk_id": idx,
                "text": chunk["text"],
                "metadata": chunk["metadata"],
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return embeddings, records


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} policy chunks from {CHUNKS_FILE}")

    embeddings, records = build_vector_store(chunks)

    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Saved embeddings -> {EMBEDDINGS_FILE}")
    print(f"Saved metadata   -> {METADATA_FILE}")


if __name__ == "__main__":
    main()
