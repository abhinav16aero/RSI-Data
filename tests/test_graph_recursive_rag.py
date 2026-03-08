from rsi_service.retrieval import RetrievalEngine


class _GraphStorage:
    def search_table_key_values(self, *args, **kwargs):
        return []

    def get_graph_facts(self, *args, **kwargs):
        return []

    def get_structured_facts(self, *args, **kwargs):
        return []

    def search_blocks(self, *args, **kwargs):
        return []

    def search_vector_chunks(self, *args, **kwargs):
        return []

    def search_graph_nodes(self, *args, **kwargs):
        return [
            {
                "id": "fact::f1",
                "node_type": "fact",
                "label": "passenger earnings",
                "properties": {"value_raw": "7276.48", "period": "2023-24", "unit": "crore"},
                "node_score": 1.0,
            }
        ]

    def get_graph_edges_for_nodes(self, *args, **kwargs):
        return []

    def get_graph_nodes_by_ids(self, *args, **kwargs):
        return [
            {
                "id": "fact::f1",
                "node_type": "fact",
                "label": "passenger earnings",
                "properties": {"value_raw": "7276.48", "period": "2023-24", "unit": "crore"},
            }
        ]


def test_recursive_graph_rag_returns_graph_context() -> None:
    engine = RetrievalEngine(_GraphStorage())
    result = engine.query_rag("doc_1", "what is passenger earnings in 2023-24", limit=3, context_k=5)

    assert result["retrieval"]["mode"] == "graph_recursive"
    assert any(item["type"] == "graph_context" for item in result["retrieval"]["answers"])
    assert "7276.48" in result["answer"]
