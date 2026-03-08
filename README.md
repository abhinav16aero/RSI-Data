# RSI Service: Building Robust Document Ingestion, Extraction & Retrieval Pipelines

Graph-aware extraction and retrieval service for government PDF reports.

## Features

- Layout-preserving text extraction via `pdftotext -bbox-layout`
- Multi-engine table extraction: text-grid heuristics + image-line consensus
- Table key-pair indexing: `(row_key, col_key) -> value`
- Canonical fact generation (`metric`, `value`, `unit`, `period`, dimensions)
- Hybrid retrieval: table key-pairs + graph facts + FTS text search with reranking
- Recursive graph-hierarchical RAG retrieval (seed -> graph expansion -> rerank)
- Built-in local vector index (`vector_chunks` table) for semantic retrieval
- Pluggable vector backend: `sqlite` (default) or `chroma` (optional)
- RAG-style query path with grounded citations
- SQLite persistence with graph lineage edges
- FastAPI endpoints for ingest/query

## Project Layout

- `src/rsi_service/extract/poppler_parser.py`: word/line/block extraction
- `src/rsi_service/extract/table_extractor.py`: table/cell extraction
- `src/rsi_service/extract/image_line_detector.py`: image-line table candidate detector
- `src/rsi_service/extract/keypair_builder.py`: key-pair builder for table cells
- `src/rsi_service/extract/fact_builder.py`: numeric fact builder
- `src/rsi_service/storage.py`: SQL schema + FTS + graph edges
- `src/rsi_service/pipeline.py`: end-to-end orchestration
- `src/rsi_service/api.py`: API server
- `src/rsi_service/cli.py`: CLI entrypoints
- `src/rsi_service/evaluation.py`: cell/QA evaluation harness

## Quick Start

```bash
export PYTHONPATH=src
python3 -m pip install -r requirements.txt
export RSI_GEMINI_API_KEY=<your_api_key>
export RSI_GEMINI_MODEL=gemini-2.5-flash
export RSI_RAG_GENERATOR=gemini
python3 -m rsi_service.cli ingest "echapter.pdf" --document-id doc_economic_survey
python3 -m rsi_service.cli serve --port 8000
```

Optional vector backend selection:

```bash
export RSI_VECTOR_BACKEND=chroma
export RSI_CHROMA_DIR=data/chroma
export RSI_CHROMA_COLLECTION=rsi_chunks
```

If `chromadb` is not installed, the service automatically falls back to `sqlite`.

## API

- `GET /llm/status`
- `POST /ingest` with body `{ "pdf_path": "...", "document_id": "..." }`
- `GET /query/rag?document_id=...&q=...&generator=gemini&strict_generation=true`


Notes:
- After upgrading retrieval graph schema/logic, re-ingest a document once so graph links are refreshed for recursive graph RAG.
- With `generator=gemini`, `strict_generation=true` enforces actual LLM generation. If generation fails, API returns `502` instead of silent fallback.
