from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from .config import DEFAULT_SETTINGS
from .evaluation import run_evaluation
from .pipeline import IngestionPipeline
from .retrieval import RetrievalEngine


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RSI extraction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest a PDF")
    ingest.add_argument("pdf_path", type=Path)
    ingest.add_argument("--document-id", default=None)

    purge = sub.add_parser("purge", help="Delete a document and all derived indexes")
    purge.add_argument("document_id")

    query = sub.add_parser("query", help="Run retrieval query")
    query.add_argument("document_id")
    query.add_argument("question")
    query.add_argument("--limit", type=int, default=10)

    rag = sub.add_parser("rag", help="Run vector-backed RAG query")
    rag.add_argument("document_id")
    rag.add_argument("question")
    rag.add_argument("--limit", type=int, default=5)
    rag.add_argument("--context-k", type=int, default=8)

    serve = sub.add_parser("serve", help="Run FastAPI service")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)

    evaluate = sub.add_parser("evaluate", help="Run extraction/retrieval evaluation")
    evaluate.add_argument("--gold-cells", type=Path, required=True)
    evaluate.add_argument("--pred-cells", type=Path, required=True)
    evaluate.add_argument("--gold-qa", type=Path, default=None)
    evaluate.add_argument("--pred-qa", type=Path, default=None)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "serve":
        from .api import app

        uvicorn.run(app, host=args.host, port=args.port)
        return

    pipeline = IngestionPipeline(DEFAULT_SETTINGS)
    retrieval = RetrievalEngine(
        pipeline.storage,
        embedder=pipeline.embedder,
        vector_index=pipeline.vector_index,
        vector_top_k=DEFAULT_SETTINGS.vector_query_top_k,
    )

    if args.command == "ingest":
        parsed = pipeline.ingest(args.pdf_path, document_id=args.document_id)
        print(
            json.dumps(
                {
                    "document_id": parsed.document_id,
                    "page_count": parsed.page_count,
                    "blocks": len(parsed.blocks),
                    "tables": len(parsed.tables),
                    "facts": len(parsed.facts),
                },
                indent=2,
            )
        )
        return

    if args.command == "purge":
        pipeline.purge_document(args.document_id)
        print(json.dumps({"purged_document_id": args.document_id}, indent=2))
        return

    if args.command == "query":
        result = retrieval.query(args.document_id, args.question, limit=args.limit)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return

    if args.command == "rag":
        result = retrieval.query_rag(
            document_id=args.document_id,
            query=args.question,
            limit=args.limit,
            context_k=args.context_k,
        )
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return

    if args.command == "evaluate":
        result = run_evaluation(
            gold_cells=args.gold_cells,
            pred_cells=args.pred_cells,
            gold_qa=args.gold_qa,
            pred_qa=args.pred_qa,
        )
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return


if __name__ == "__main__":
    main()
