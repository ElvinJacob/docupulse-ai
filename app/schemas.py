"""Pydantic v2 request and response schemas for DocuPulse AI."""

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    """Input payload for ingesting a new document into the RAG store."""

    title: str = Field(..., min_length=2, max_length=160)
    category: str = Field(default="Engineering", min_length=2, max_length=60)
    content: str = Field(..., min_length=20, max_length=50000)


class DocumentOut(BaseModel):
    """Serialized document metadata returned by the API."""

    id: int
    title: str
    category: str
    chunk_count: int
    created_at: str


class QueryRequest(BaseModel):
    """Input payload for Hybrid RAG question answering."""

    user_id: str = Field(default="elvin", min_length=1, max_length=64)
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class Citation(BaseModel):
    """Grounded source chunk returned alongside an answer."""

    chunk_id: int
    document_id: int
    document_title: str
    snippet: str
    bm25_score: float
    cosine_score: float
    rrf_score: float


class QueryResponse(BaseModel):
    """Structured RAG response enforcing grounded citations and latency tracking."""

    question: str
    answer: str
    grounded: bool
    latency_ms: float
    citations: list[Citation]


class TopDocumentStat(BaseModel):
    """Analytics row ranked via SQL DENSE_RANK() window function."""

    document_id: int
    title: str
    category: str
    hit_count: int
    rank_in_category: int


class AnalyticsSummary(BaseModel):
    """Aggregated workspace metrics powered by SQL JOINs and window functions."""

    total_documents: int
    total_chunks: int
    total_queries: int
    avg_latency_ms: float
    top_documents: list[TopDocumentStat]
