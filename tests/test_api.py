"""Pytest integration suite for DocuPulse AI."""

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_seeded_documents():
    with TestClient(app) as client:
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok"}

        docs_res = client.get("/api/v1/documents")
        assert docs_res.status_code == 200
        docs = docs_res.json()
        assert len(docs) >= 3
        assert all(d["chunk_count"] >= 1 for d in docs)


def test_ingest_and_hybrid_rag_query():
    with TestClient(app) as client:
        create_res = client.post(
            "/api/v1/documents",
            json={
                "title": "PostgreSQL Leftmost Prefix Rule",
                "category": "Database",
                "content": (
                    "A composite B-Tree index on (user_id, created_at) accelerates queries filtering on user_id alone "
                    "or user_id plus created_at, because B-Tree traversal follows the leftmost prefix rule."
                ),
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        assert created["chunk_count"] >= 1

        query_res = client.post(
            "/api/v1/query",
            json={"user_id": "elvin", "question": "How does the leftmost prefix rule work for B-Tree index?", "top_k": 3},
        )
        assert query_res.status_code == 200
        body = query_res.json()
        assert body["grounded"] is True
        assert len(body["citations"]) >= 1
        assert body["citations"][0]["document_title"] == "PostgreSQL Leftmost Prefix Rule"


def test_ungrounded_guardrail_and_analytics():
    with TestClient(app) as client:
        miss_res = client.post(
            "/api/v1/query",
            json={"user_id": "elvin", "question": "xyzzy_nonexistent_quantum_banana", "top_k": 3},
        )
        assert miss_res.status_code == 200
        assert miss_res.json()["grounded"] is False
        assert miss_res.json()["citations"] == []

        stats_res = client.get("/api/v1/analytics")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["total_documents"] >= 3
        assert stats["total_queries"] >= 1
        assert len(stats["top_documents"]) >= 1
