# Document Service

A FastAPI service for parsing PDF and DOCX files, creating chunks, indexing them, and searching stored content.

## Prerequisites

- Python 3.11

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
copy .env.example .env
```

## Run

```bash
uvicorn app.main:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health`.
Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Docker

```bash
docker compose up -d --build
```

## API

Use `external_document_id` when a stable document identifier is needed.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/parse -F "file=@manual.pdf"
curl -X POST http://127.0.0.1:8000/api/v1/documents/chunk -F "file=@manual.pdf" -F "external_document_id=document-42"
curl -X POST http://127.0.0.1:8000/api/v1/documents/index -F "file=@manual.pdf" -F "external_document_id=document-42" -F "strategy=hierarchical"
curl "http://127.0.0.1:8000/api/v1/documents/search?query=How%20do%20I%20install%20the%20pump%3F&limit=5&document_id=document-42"
```

## Test

```bash
pytest
```
