# DocuPulse AI

Lightweight document search and hybrid retrieval workspace built with FastAPI, SQLite, and React.

## Features

- **Hybrid Search (BM25 + TF-IDF Cosine):** Combines sparse keyword matching and TF-IDF cosine similarity using Reciprocal Rank Fusion (RRF) over overlapping text chunks.
- **Grounded Citations:** Returns ranked source snippets with per-signal scores and refuses to fabricate answers when no matching chunks exist.
- **Document Ingestion & Debounced Filtering:** Upload notes via REST API with automatic chunking, paired with a React search bar using `AbortController` to cancel stale requests.
- **Query Analytics:** Tracks query latency and ranks top-cited documents per category using SQLite window functions (`DENSE_RANK()`) and composite indexes.

## Tech Stack

- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLite
- **Frontend:** React 18, Tailwind CSS
- **Tests:** Pytest

## Setup & Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install fastapi "uvicorn[standard]" pydantic httpx pytest
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

## Run Tests

```bash
pytest -v
```
