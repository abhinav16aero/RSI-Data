from rsi_service.retrieval import RetrievalEngine


class _DummyStorage:
    def get_structured_facts(self, *args, **kwargs):
        return []

    def search_blocks(self, *args, **kwargs):
        return []


def test_query_plan_extracts_period_and_metric() -> None:
    engine = RetrievalEngine(_DummyStorage())
    plan = engine.plan("What was passenger earnings in 2023-24?")
    assert plan.period == "2023-24"
    assert "passenger" in (plan.metric_hint or "")


def test_query_plan_extracts_row_and_col_hints() -> None:
    engine = RetrievalEngine(_DummyStorage())
    plan = engine.plan("value for sleeper class in 2023-24")
    assert "sleeper class" in (plan.row_hint or "")
    assert plan.col_hint == "2023-24"


def test_query_plan_extracts_quantity_row_hint_with_typo_od() -> None:
    engine = RetrievalEngine(_DummyStorage())
    plan = engine.plan("number od wagons in 2022-23")
    assert "number of wagons" in (plan.row_hint or "")
    assert plan.col_hint == "2022-23"


def test_fts_query_contains_metric_token() -> None:
    engine = RetrievalEngine(_DummyStorage())
    fts = engine._fts_query("what is the revenue")
    assert "revenue" in fts


def test_fts_query_uses_and_for_acronym_metric() -> None:
    engine = RetrievalEngine(_DummyStorage())
    plan = engine.plan("net fdi in 2022-23")
    fts = engine._fts_query("net fdi in 2022-23", intent=plan)
    assert "fdi" in fts
    assert "AND" in fts


def test_query_plan_does_not_extract_rs_unit_from_officers_word() -> None:
    engine = RetrievalEngine(_DummyStorage())
    plan = engine.plan("what is the sanctioned strength of medical officers and paramedical staff")
    assert plan.unit is None


def test_score_text_prefers_more_negative_bm25_for_strong_match() -> None:
    engine = RetrievalEngine(_DummyStorage())
    intent = engine.plan("sanctioned strength of medical officers and paramedical staff")
    strong = engine._score_text(
        intent,
        {
            "text": "With a sanctioned strength of 2,572 Medical Officers and 37,087 paramedical staff.",
            "engine_score": -18.3,
        },
    )
    weak = engine._score_text(
        intent,
        {
            "text": "Company registered highest ever Sales and growth over previous year.",
            "engine_score": -0.8,
        },
    )
    assert strong > weak


def test_focus_text_snippet_keeps_period_window() -> None:
    engine = RetrievalEngine(_DummyStorage())
    long_text = (
        "All Gauges Broad Gauge Total number Total capacity Number Average of wagons "
        "1950-51 195 4.14 149 22.6 1960-61 295 6.30 207 23.1 1970-71 368 9.35 271 27.8 "
        "1980-81 387 11.14 299 30.6 1990-91 335 11.50 276 36.9 2000-01 214 10.19 199 48.7 "
        "2010-11 217 12.18 213 56.6 2020-21 287 17.82 286 62.3 2021-22 300 18.61 300 61.7 "
        "2022-23 298 18.73 297 62.9 2023-24 312 19.61 311 62.9"
    )
    snippet = engine._focus_text_snippet(long_text, query="number of wagons in 2022-23", max_chars=120)
    assert "2022-23" in snippet
