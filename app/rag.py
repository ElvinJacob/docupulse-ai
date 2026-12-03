"""Pure-Python Hybrid RAG engine: overlapping chunker, BM25, TF-IDF cosine similarity, and RRF."""

import math
import re
from collections import Counter
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used consistently across BM25 and vector scoring."""
    return TOKEN_RE.findall(text.lower())


def chunk_text(text: str, chunk_size: int = 45, overlap: int = 10) -> list[str]:
    """Split text into overlapping word windows so context is preserved across boundaries."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def _compute_idf(docs_tokens: list[list[str]]) -> dict[str, float]:
    """Compute smoothed inverse document frequency across all stored chunks."""
    n_docs = len(docs_tokens)
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))
    return {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }


def _bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    idf: dict[str, float],
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute Okapi BM25 sparse keyword relevance score."""
    if not doc_tokens or avgdl == 0:
        return 0.0
    tf = Counter(doc_tokens)
    dl = len(doc_tokens)
    score = 0.0
    for term in query_tokens:
        if term not in tf:
            continue
        freq = tf[term]
        term_idf = idf.get(term, 0.0)
        denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
        score += term_idf * ((freq * (k1 + 1.0)) / denom)
    return score


def _tfidf_cosine(
    query_tokens: list[str],
    doc_tokens: list[str],
    idf: dict[str, float],
) -> float:
    """Compute cosine similarity between L2-normalized TF-IDF vectors."""
    if not query_tokens or not doc_tokens:
        return 0.0
    q_tf = Counter(query_tokens)
    d_tf = Counter(doc_tokens)

    q_vec = {t: (cnt / len(query_tokens)) * idf.get(t, 1.0) for t, cnt in q_tf.items()}
    d_vec = {t: (cnt / len(doc_tokens)) * idf.get(t, 1.0) for t, cnt in d_tf.items()}

    dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
    if q_norm == 0 or d_norm == 0:
        return 0.0
    return dot / (q_norm * d_norm)


def hybrid_rank(
    question: str,
    chunk_rows: Iterable[dict],
    top_k: int = 3,
    rrf_k: int = 60,
) -> list[dict]:
    """Rank chunks using BM25 + TF-IDF Cosine fused via Reciprocal Rank Fusion (RRF)."""
    rows = list(chunk_rows)
    if not rows:
        return []

    query_tokens = tokenize(question)
    if not query_tokens:
        return []

    docs_tokens = [tokenize(r["text"]) for r in rows]
    idf = _compute_idf(docs_tokens)
    avgdl = sum(len(t) for t in docs_tokens) / max(1, len(docs_tokens))

    scored = []
    for row, d_tokens in zip(rows, docs_tokens):
        bm25 = _bm25_score(query_tokens, d_tokens, idf, avgdl)
        cosine = _tfidf_cosine(query_tokens, d_tokens, idf)
        scored.append(
            {
                **row,
                "bm25_score": round(bm25, 4),
                "cosine_score": round(cosine, 4),
            }
        )

    # Assign ranks independently for BM25 and Cosine, then fuse with RRF: 1 / (k + rank)
    bm25_order = sorted(scored, key=lambda x: x["bm25_score"], reverse=True)
    cos_order = sorted(scored, key=lambda x: x["cosine_score"], reverse=True)

    bm25_rank = {item["chunk_id"]: idx + 1 for idx, item in enumerate(bm25_order)}
    cos_rank = {item["chunk_id"]: idx + 1 for idx, item in enumerate(cos_order)}

    for item in scored:
        cid = item["chunk_id"]
        rrf = (1.0 / (rrf_k + bm25_rank[cid])) + (1.0 / (rrf_k + cos_rank[cid]))
        item["rrf_score"] = round(rrf, 5)

    # Filter out completely irrelevant chunks where both sparse and dense scores are zero
    relevant = [s for s in scored if s["bm25_score"] > 0 or s["cosine_score"] > 0]
    relevant.sort(key=lambda x: x["rrf_score"], reverse=True)
    return relevant[:top_k]


def synthesize_grounded_answer(question: str, citations: list[dict]) -> tuple[str, bool]:
    """Generate a deterministic grounded summary strictly from retrieved chunks."""
    if not citations:
        return (
            "No matching evidence was found in the indexed knowledge base. "
            "Upload a relevant document or rephrase your query.",
            False,
        )

    top = citations[0]
    supporting = "; ".join(
        f"[{c['document_title']}] {c['snippet']}" for c in citations[:2]
    )
    answer = (
        f"Based on '{top['document_title']}' (RRF {top['rrf_score']:.4f}): "
        f"{top['snippet']} — Grounded context: {supporting}"
    )
    return answer, True
