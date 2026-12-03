"""FastAPI application for DocuPulse AI: Hybrid RAG, Dependency Injection, Rate Limiting & SQL Analytics."""

import os
import sqlite3
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.database import get_db, init_db, seed_sample_docs_if_empty
from app.rag import chunk_text, hybrid_rank, synthesize_grounded_answer
from app.schemas import (
    AnalyticsSummary,
    Citation,
    DocumentCreate,
    DocumentOut,
    QueryRequest,
    QueryResponse,
    TopDocumentStat,
)

# Simple in-memory sliding-window rate limiter (demonstrates 429 protection)
RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQ = 60
_request_timestamps: dict[str, deque[float]] = defaultdict(deque)


def rate_limiter(request: Request) -> None:
    """Sliding-window rate limiter dependency returning HTTP 429 when exceeded."""
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    bucket = _request_timestamps[client_ip]
    while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQ:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again in a minute.",
        )
    bucket.append(now)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and seed starter knowledge base on startup."""
    init_db()
    conn_gen = get_db()
    conn = next(conn_gen)
    try:
        seed_sample_docs_if_empty(conn, chunk_text)
    finally:
        conn_gen.close()
    yield


app = FastAPI(
    title="DocuPulse AI",
    description="Hybrid RAG Workspace & SQL Query Analytics",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/v1/health")
async def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/api/v1/documents", response_model=list[DocumentOut])
async def list_documents(
    q: str = Query(default="", max_length=120),
    db: sqlite3.Connection = Depends(get_db),
    _: None = Depends(rate_limiter),
) -> list[DocumentOut]:
    """List documents with chunk counts in a single JOIN query (zero N+1 queries)."""
    sql = """
        SELECT
            d.id,
            d.title,
            d.category,
            d.created_at,
            COUNT(c.id) AS chunk_count
        FROM documents d
        LEFT JOIN chunks c ON c.document_id = d.id
        WHERE (? = '' OR LOWER(d.title) LIKE ? OR LOWER(d.content) LIKE ? OR LOWER(d.category) LIKE ?)
        GROUP BY d.id
        ORDER BY d.id DESC
    """
    like_term = f"%{q.strip().lower()}%"
    rows = db.execute(sql, (q.strip(), like_term, like_term, like_term)).fetchall()
    return [DocumentOut(**dict(r)) for r in rows]


@app.post("/api/v1/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def create_document(
    payload: DocumentCreate,
    db: sqlite3.Connection = Depends(get_db),
    _: None = Depends(rate_limiter),
) -> DocumentOut:
    """Ingest a document, split it into overlapping chunks, and store both atomically."""
    cur = db.execute(
        "INSERT INTO documents (title, category, content) VALUES (?, ?, ?)",
        (payload.title.strip(), payload.category.strip(), payload.content.strip()),
    )
    doc_id = cur.lastrowid
    doc_chunks = chunk_text(payload.content)
    for idx, text in enumerate(doc_chunks):
        db.execute(
            "INSERT INTO chunks (document_id, chunk_index, text) VALUES (?, ?, ?)",
            (doc_id, idx, text),
        )
    db.commit()

    row = db.execute(
        """
        SELECT d.id, d.title, d.category, d.created_at, COUNT(c.id) AS chunk_count
        FROM documents d
        LEFT JOIN chunks c ON c.document_id = d.id
        WHERE d.id = ?
        GROUP BY d.id
        """,
        (doc_id,),
    ).fetchone()
    return DocumentOut(**dict(row))


@app.post("/api/v1/query", response_model=QueryResponse)
async def query_knowledge_base(
    payload: QueryRequest,
    db: sqlite3.Connection = Depends(get_db),
    _: None = Depends(rate_limiter),
) -> QueryResponse:
    """Execute Hybrid Search (BM25 + TF-IDF Cosine fused via RRF), log latency, and return grounded citations."""
    t0 = time.perf_counter()

    # Single JOIN avoids N+1 queries when fetching chunk + document title
    rows = db.execute(
        """
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.title AS document_title,
            c.text
        FROM chunks c
        INNER JOIN documents d ON d.id = c.document_id
        """
    ).fetchall()

    ranked = hybrid_rank(payload.question, [dict(r) for r in rows], top_k=payload.top_k)
    citations = [
        Citation(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            document_title=r["document_title"],
            snippet=r["text"],
            bm25_score=r["bm25_score"],
            cosine_score=r["cosine_score"],
            rrf_score=r["rrf_score"],
        )
        for r in ranked
    ]

    answer, grounded = synthesize_grounded_answer(
        payload.question, [c.model_dump() for c in citations]
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    top_doc_id = citations[0].document_id if citations else None
    db.execute(
        "INSERT INTO query_logs (user_id, question, top_document_id, latency_ms) VALUES (?, ?, ?, ?)",
        (payload.user_id, payload.question, top_doc_id, latency_ms),
    )
    db.commit()

    return QueryResponse(
        question=payload.question,
        answer=answer,
        grounded=grounded,
        latency_ms=latency_ms,
        citations=citations,
    )


@app.get("/api/v1/analytics", response_model=AnalyticsSummary)
async def get_analytics(
    db: sqlite3.Connection = Depends(get_db),
    _: None = Depends(rate_limiter),
) -> AnalyticsSummary:
    """Compute workspace metrics and rank most-cited documents per category via DENSE_RANK()."""
    totals = db.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM documents) AS total_documents,
            (SELECT COUNT(*) FROM chunks) AS total_chunks,
            (SELECT COUNT(*) FROM query_logs) AS total_queries,
            COALESCE((SELECT ROUND(AVG(latency_ms), 2) FROM query_logs), 0.0) AS avg_latency_ms
        """
    ).fetchone()

    ranked_rows = db.execute(
        """
        WITH doc_hits AS (
            SELECT
                d.id AS document_id,
                d.title,
                d.category,
                COUNT(q.id) AS hit_count
            FROM documents d
            LEFT JOIN query_logs q ON q.top_document_id = d.id
            GROUP BY d.id
        ),
        ranked AS (
            SELECT
                document_id,
                title,
                category,
                hit_count,
                DENSE_RANK() OVER (PARTITION BY category ORDER BY hit_count DESC, document_id ASC) AS rank_in_category
            FROM doc_hits
        )
        SELECT document_id, title, category, hit_count, rank_in_category
        FROM ranked
        ORDER BY hit_count DESC, rank_in_category ASC
        LIMIT 10
        """
    ).fetchall()

    return AnalyticsSummary(
        total_documents=totals["total_documents"],
        total_chunks=totals["total_chunks"],
        total_queries=totals["total_queries"],
        avg_latency_ms=totals["avg_latency_ms"],
        top_documents=[TopDocumentStat(**dict(r)) for r in ranked_rows],
    )


FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
async def serve_index():
    """Serve the React single-page frontend."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
