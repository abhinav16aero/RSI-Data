import asyncio

from rsi_service.retrieval import RetrievalEngine


class _DummyStorage:
    def search_table_key_values(self, *args, **kwargs):
        return [
            {
                "id": "kv_1",
                "table_id": "tbl_1",
                "cell_id": "c_1",
                "page": 24,
                "row_idx": 1,
                "col_idx": 2,
                "row_key": "passenger earnings",
                "col_key": "2023-24",
                "key_pair": "(passenger earnings, 2023-24)",
                "value_raw": "7276.48",
                "value_num": 7276.48,
                "unit": "crore",
                "period": "2023-24",
                "confidence": 0.92,
                "table_title": "Passenger performance",
                "kv_score": 5.0,
            }
        ]

    def get_graph_facts(self, *args, **kwargs):
        return []

    def get_structured_facts(self, *args, **kwargs):
        return []

    def search_blocks(self, *args, **kwargs):
        return []

    def search_vector_chunks(self, *args, **kwargs):
        return []


async def _ask(engine: RetrievalEngine, llm_text: str | None) -> dict:
    async def llm_call(prompt: str) -> str | None:
        assert ("Question:" in prompt) or ("Query:" in prompt)
        return llm_text

    return await engine.query_rag_llm(
        document_id="doc_1",
        query="what is passenger earnings in 2023-24",
        llm_call=llm_call,
        limit=3,
        context_k=5,
    )


def test_query_rag_llm_uses_llm_answer() -> None:
    engine = RetrievalEngine(_DummyStorage())
    result = asyncio.run(_ask(engine, "Passenger earnings were 7276.48 crore."))
    assert result["generator"] == "llm"
    assert result["generation_meta"]["attempted"] is True
    assert result["generation_meta"]["succeeded"] is True
    assert "7276.48" in result["answer"]
    assert result["citations"]


def test_query_rag_llm_falls_back_when_llm_missing() -> None:
    engine = RetrievalEngine(_DummyStorage())
    result = asyncio.run(_ask(engine, None))
    assert result["generator"] == "heuristic_fallback"
    assert result["generation_meta"]["attempted"] is True
    assert result["generation_meta"]["succeeded"] is False
    assert "Best matched value:" in result["answer"]


def test_query_rag_llm_raises_when_generation_required() -> None:
    engine = RetrievalEngine(_DummyStorage())

    async def llm_call(prompt: str) -> str | None:
        return None

    async def run() -> None:
        await engine.query_rag_llm(
            document_id="doc_1",
            query="what is passenger earnings in 2023-24",
            llm_call=llm_call,
            require_generation=True,
        )

    try:
        asyncio.run(run())
        assert False, "Expected RuntimeError"
    except RuntimeError:
        assert True


def test_query_rag_llm_strict_raises_when_llm_abstains_with_evidence() -> None:
    engine = RetrievalEngine(_DummyStorage())

    async def llm_call(prompt: str) -> str | None:
        return "Insufficient evidence in retrieved context."

    async def run() -> None:
        await engine.query_rag_llm(
            document_id="doc_1",
            query="what is passenger earnings in 2023-24",
            llm_call=llm_call,
            limit=3,
            context_k=5,
            require_generation=True,
        )
    try:
        asyncio.run(run())
        assert False, "Expected RuntimeError"
    except RuntimeError:
        assert True


def test_query_rag_llm_fallbacks_when_llm_abstains_and_not_strict() -> None:
    engine = RetrievalEngine(_DummyStorage())

    async def llm_call(prompt: str) -> str | None:
        return "Insufficient evidence in retrieved context."

    result = asyncio.run(
        engine.query_rag_llm(
            document_id="doc_1",
            query="what is passenger earnings in 2023-24",
            llm_call=llm_call,
            limit=3,
            context_k=5,
            require_generation=False,
        )
    )
    assert result["generator"] == "heuristic_fallback"
    assert result["generation_meta"]["llm_abstained"] is True
    assert result["generation_meta"]["llm_generated"] is False
    assert "Best matched value:" in result["answer"]


def test_query_rag_llm_uses_rescue_generation_after_initial_abstain() -> None:
    engine = RetrievalEngine(_DummyStorage())
    call_count = 0

    async def llm_call(prompt: str) -> str | None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "Insufficient evidence in retrieved context."
        return "Passenger earnings in 2023-24 was 7276.48 crore (page 24)."

    result = asyncio.run(
        engine.query_rag_llm(
            document_id="doc_1",
            query="what is passenger earnings in 2023-24",
            llm_call=llm_call,
            limit=3,
            context_k=5,
            require_generation=True,
        )
    )
    assert result["generator"] == "llm_rescue"
    assert result["generation_meta"]["llm_rescue_attempted"] is True
    assert result["generation_meta"]["llm_rescue_used"] is True
    assert result["generation_meta"]["llm_generated"] is True
    assert "7276.48" in result["answer"]
