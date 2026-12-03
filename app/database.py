"""SQLite database layer demonstrating composite indexing, yield-based DI, and window functions."""

import os
import sqlite3
from typing import Generator

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docupulse.db")


def get_db() -> Generator[sqlite3.Connection, None, None]:
    """FastAPI yield dependency that opens a connection per request and closes it cleanly."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create normalized tables and composite indexes if they do not exist."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question TEXT NOT NULL,
                top_document_id INTEGER,
                latency_ms REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (top_document_id) REFERENCES documents(id) ON DELETE SET NULL
            );

            -- Composite index following the Leftmost Prefix Rule for user query history
            CREATE INDEX IF NOT EXISTS idx_query_logs_user_created
                ON query_logs(user_id, created_at DESC);

            -- Foreign-key index to keep JOINs between chunks and documents fast
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                ON chunks(document_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


def seed_sample_docs_if_empty(conn: sqlite3.Connection, chunker_fn) -> None:
    """Populate starter engineering notes so the workspace is ready to query immediately."""
    count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    if count > 0:
        return

    samples = [
        (
            "FastAPI Concurrency & Dependency Injection",
            "Backend",
            (
                "FastAPI runs async def endpoints directly on the asyncio event loop powered by Uvicorn. "
                "Never call blocking synchronous libraries like time.sleep() or requests.get() inside an async def route, "
                "because that freezes the entire event loop. Use httpx.AsyncClient for async HTTP calls. "
                "Plain def routes are automatically offloaded to Starlette's threadpool. "
                "FastAPI Depends() enables reusable dependency injection for JWT auth, rate limiting, and yield-based DB sessions."
            ),
        ),
        (
            "React Hooks & Next.js App Router",
            "Frontend",
            (
                "In React, useEffect cleanup functions such as AbortController.abort() and clearTimeout() prevent race conditions "
                "and memory leaks during debounced search requests. Stable key props allow React's O(n) reconciliation diffing "
                "to reuse DOM nodes accurately. In Next.js App Router, Server Components execute strictly on the server with zero "
                "client bundle JS, while Client Components use 'use client' for hooks and browser interactivity."
            ),
        ),
        (
            "Hybrid RAG & Guardrails Architecture",
            "AI",
            (
                "Production RAG pipelines combine dense vector similarity with sparse BM25 keyword search using Reciprocal Rank Fusion (RRF). "
                "Splitting documents into overlapping chunks (for example 512 tokens with 15% overlap) preserves context across boundaries. "
                "To prevent LLM hallucinations, enforce Pydantic v2 structured JSON schemas, low temperature, and deterministic guardrails."
            ),
        ),
    ]

    for title, category, content in samples:
        cur = conn.execute(
            "INSERT INTO documents (title, category, content) VALUES (?, ?, ?)",
            (title, category, content),
        )
        doc_id = cur.lastrowid
        for idx, chunk_text in enumerate(chunker_fn(content)):
            conn.execute(
                "INSERT INTO chunks (document_id, chunk_index, text) VALUES (?, ?, ?)",
                (doc_id, idx, chunk_text),
            )
    conn.commit()
