# RSI Extraction Service

Graph-aware extraction and retrieval service for government PDF reports.

Detailed technical documentation:
- `docs/RSI_Service_Detailed_Documentation.md`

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
python3 -m rsi_service.cli ingest "IR Year Book 2023-24-English.pdf"
python3 -m rsi_service.cli purge <document_id>
python3 -m rsi_service.cli query <document_id> "passenger earnings 2023-24"
python3 -m rsi_service.cli rag <document_id> "what is passenger earnings in 2023-24"
python3 -m rsi_service.cli evaluate --gold-cells gold.csv --pred-cells pred.csv
python3 -m rsi_service.cli serve --port 8000
```

Optional vector backend selection:

```bash
export RSI_VECTOR_BACKEND=chroma
export RSI_CHROMA_DIR=data/chroma
export RSI_CHROMA_COLLECTION=rsi_chunks
```

If `chromadb` is not installed, the service automatically falls back to `sqlite`.

Gemini-backed RAG generation:

```bash
python3 -m pip install -r requirements.txt
export RSI_GEMINI_API_KEY=<your_api_key>
export RSI_GEMINI_MODEL=gemini-2.5-flash
export RSI_RAG_GENERATOR=gemini
```

## API

- `GET /health`
- `POST /ingest` with body `{ "pdf_path": "...", "document_id": "..." }`
- `GET /query?document_id=...&q=...`
- `GET /query/rag?document_id=...&q=...&generator=gemini&strict_generation=true`
- `GET /llm/status`

Notes:
- After upgrading retrieval graph schema/logic, re-ingest a document once so graph links are refreshed for recursive graph RAG.
- With `generator=gemini`, `strict_generation=true` enforces actual LLM generation. If generation fails, API returns `502` instead of silent fallback.

## Exports

Created under `data/exports/`:

- `<document_id>.json`
- `<document_id>_cells.csv`
- `<document_id>_facts.csv`
- `<document_id>_table_key_values.csv`
- `<document_id>_coord_values.csv` (`(row_idx,col_idx) -> value`)
