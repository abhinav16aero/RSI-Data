from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DEFAULT_SETTINGS
from .llm import GeminiGenerator
from .pipeline import IngestionPipeline
from .retrieval import RetrievalEngine

app = FastAPI(title="RSI Extraction Service", version="0.1.0")

pipeline = IngestionPipeline(DEFAULT_SETTINGS)
retrieval = RetrievalEngine(
    pipeline.storage,
    embedder=pipeline.embedder,
    vector_index=pipeline.vector_index,
    vector_top_k=DEFAULT_SETTINGS.vector_query_top_k,
)
gemini = GeminiGenerator(model=DEFAULT_SETTINGS.gemini_model, api_key=DEFAULT_SETTINGS.gemini_api_key)


class IngestRequest(BaseModel):
    pdf_path: str = Field(description="Path to source PDF")
    document_id: str | None = Field(default=None)


class IngestResponse(BaseModel):
    document_id: str
    page_count: int
    blocks: int
    tables: int
    facts: int


@app.get("/llm/status")
def llm_status() -> dict[str, str]:
    return gemini.status()


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    path = Path(req.pdf_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    parsed = pipeline.ingest(path, document_id=req.document_id)
    return IngestResponse(
        document_id=parsed.document_id,
        page_count=parsed.page_count,
        blocks=len(parsed.blocks),
        tables=len(parsed.tables),
        facts=len(parsed.facts),
    )


@app.get("/query/rag")
async def query_rag(
    document_id: str,
    q: str,
    limit: int = 5,
    context_k: int = 8,
    generator: str = DEFAULT_SETTINGS.rag_generator,
    strict_generation: bool = True,
) -> dict:
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if generator.lower() == "gemini":
        try:
            return await retrieval.query_rag_llm(
                document_id=document_id,
                query=q,
                llm_call=gemini.generate,
                limit=limit,
                context_k=context_k,
                require_generation=strict_generation,
            )
        except RuntimeError as exc:
            detail = str(exc)
            status = gemini.status()
            last_error = status.get("last_error", "")
            if last_error:
                detail = f"{detail} last_error={last_error}"
            raise HTTPException(status_code=502, detail=detail) from exc
    return retrieval.query_rag(document_id=document_id, query=q, limit=limit, context_k=context_k)


@app.get("/document/{document_id}/stats")
def document_stats(document_id: str) -> dict:
    return pipeline.storage.get_document_stats(document_id)



