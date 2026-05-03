"""
embeddings_store.py
Builds and manages a FAISS index of page-level PDF text chunks using
sentence-transformers/all-MiniLM-L6-v2.

Each vector corresponds to one page from one NIRF PDF report.
The index supports semantic search that returns raw text chunks
used as context for the RAG pipeline.
"""

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from data_processor import load_or_build_chunks


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FILE = os.path.join(os.path.dirname(__file__), "faiss_chunks_index.bin")
METADATA_FILE = os.path.join(os.path.dirname(__file__), "chunks_metadata.pkl")

_model: SentenceTransformer | None = None
_index = None
_chunks: list[dict] | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def build_chunk_index(force_rebuild: bool = False):
    """
    Build (or load from cache) the FAISS chunk index.
    Returns (index, chunks_list).
    """
    global _index, _chunks

    if (
        not force_rebuild
        and os.path.exists(INDEX_FILE)
        and os.path.exists(METADATA_FILE)
    ):
        _index = faiss.read_index(INDEX_FILE)
        with open(METADATA_FILE, "rb") as f:
            _chunks = pickle.load(f)
        return _index, _chunks

    chunks = load_or_build_chunks()
    model = _get_model()

    texts = [c["embed_text"] for c in chunks]
    print(f"Encoding {len(texts)} chunks…")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product on L2-normalised = cosine sim
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(chunks, f)

    _index = index
    _chunks = chunks
    print(f"Chunk index built: {index.ntotal} vectors, dim {dim}")
    return _index, _chunks


def search_chunks(query: str, top_k: int = 8, max_per_college: int = 2) -> list[dict]:
    """
    Search for the most semantically relevant text chunks.

    Args:
        query: natural language question
        top_k: maximum total chunks to return
        max_per_college: cap on chunks from the same college (for diversity)

    Returns:
        List of chunk dicts, each with an added 'similarity_score' field.
    """
    index, chunks = build_chunk_index()
    model = _get_model()

    q_vec = model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")

    # Over-fetch to allow per-college deduplication
    raw_k = min(top_k * max_per_college * 3, index.ntotal)
    distances, indices = index.search(q_vec, raw_k)

    results: list[dict] = []
    college_counts: dict[str, int] = {}

    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        chunk = dict(chunks[idx])
        ir_id = chunk["ir_id"]
        count = college_counts.get(ir_id, 0)
        if count >= max_per_college:
            continue
        college_counts[ir_id] = count + 1
        chunk["similarity_score"] = float(dist)
        results.append(chunk)
        if len(results) >= top_k:
            break

    return results


if __name__ == "__main__":
    results = search_chunks(
        "IIT with best research funding in South India", top_k=5
    )
    for r in results:
        print(
            f"  [{r['similarity_score']:.3f}] {r['name']} (p{r['page_num']}) "
            f"– Rank {r['nirf_rank']}, {r['state']}"
        )

