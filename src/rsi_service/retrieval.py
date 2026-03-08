from __future__ import annotations

import re
from typing import Awaitable, Callable

from .config import DEFAULT_SETTINGS
from .query_parser import QueryIntent, QueryParser
from .storage import Storage
from .vector_index import VectorIndex
from .vector_store import HashingEmbedder


class RetrievalEngine:
    def __init__(
        self,
        storage: Storage,
        embedder: HashingEmbedder | None = None,
        vector_index: VectorIndex | None = None,
        vector_top_k: int | None = None,
    ) -> None:
        self.storage = storage
        self.parser = QueryParser()
        self.embedder = embedder or HashingEmbedder(dim=DEFAULT_SETTINGS.vector_dim)
        self.vector_index = vector_index
        self.vector_top_k = vector_top_k or DEFAULT_SETTINGS.vector_query_top_k

    def plan(self, query: str) -> QueryIntent:
        return self.parser.parse(query)

    def query(self, document_id: str, query: str, limit: int = 10) -> dict:
        intent = self.plan(query)
        fetch_limit = max(20, limit * 5)

        table_hits = self.storage.search_table_key_values(
            document_id=document_id,
            row_like=intent.row_hint,
            col_like=intent.col_hint,
            metric_like=intent.metric_hint,
            period=intent.period,
            unit=intent.unit,
            numeric_only=True,
            limit=fetch_limit,
        )

        graph_facts = self.storage.get_graph_facts(
            document_id=document_id,
            metric_like=intent.metric_hint,
            period=intent.period,
            limit=fetch_limit,
        )

        fact_hits = self.storage.get_structured_facts(
            document_id=document_id,
            metric_like=intent.metric_hint,
            period=intent.period,
            limit=fetch_limit,
        )

        text_hits = self.storage.search_blocks(
            document_id=document_id,
            query=self._fts_query(intent.raw_query, intent=intent),
            limit=fetch_limit,
        )
        vector_hits: list[dict] = []
        if self.vector_index:
            vector_hits = self.vector_index.search(
                document_id=document_id,
                query_embedding=self.embedder.encode(intent.raw_query),
                limit=max(limit, self.vector_top_k),
            )
        else:
            vector_hits = self.storage.search_vector_chunks(
                document_id=document_id,
                query_embedding=self.embedder.encode(intent.raw_query),
                limit=max(limit, self.vector_top_k),
            )

        answers: list[dict] = []
        seen_ids: set[tuple[str, str]] = set()

        for item in table_hits:
            answer = {
                "type": "table_key_value",
                "id": item["id"],
                "table_id": item["table_id"],
                "cell_id": item["cell_id"],
                "page": item["page"],
                "row_key": item["row_key"],
                "col_key": item["col_key"],
                "key_pair": item["key_pair"],
                "value": item["value_num"] if item["value_num"] is not None else item["value_raw"],
                "value_raw": item["value_raw"],
                "unit": item.get("unit"),
                "period": item.get("period"),
                "table_title": item.get("table_title"),
                "confidence": item.get("confidence", 0.0),
                "engine_score": item.get("kv_score", 0),
            }
            answer["score"] = self._score_table_key_value(intent, answer)
            answers.append(answer)
            seen_ids.add(("table_key_value", answer["id"]))

        for fact in graph_facts:
            key = ("graph_fact", fact["id"])
            if key in seen_ids:
                continue
            dimensions = fact.get("dimensions") or {}
            answer = {
                "type": "graph_fact",
                "id": fact["id"],
                "metric": fact["metric"],
                "value": fact["value_num"] if fact["value_num"] is not None else fact["value_raw"],
                "value_raw": fact["value_raw"],
                "unit": fact.get("unit"),
                "period": fact.get("period"),
                "page": fact.get("page"),
                "table_id": fact.get("table_id"),
                "cell_id": fact.get("cell_id"),
                "dimensions": dimensions,
                "engine_score": fact.get("graph_score", 0),
            }
            answer["score"] = self._score_fact(intent, answer)
            answers.append(answer)
            seen_ids.add(key)

        for fact in fact_hits:
            key = ("fact", fact["id"])
            if ("graph_fact", fact["id"]) in seen_ids:
                continue
            dimensions = fact.get("dimensions") or {}
            answer = {
                "type": "fact",
                "id": fact["id"],
                "metric": fact["metric"],
                "value": fact["value_num"] if fact["value_num"] is not None else fact["value_raw"],
                "value_raw": fact["value_raw"],
                "unit": fact.get("unit"),
                "period": fact.get("period"),
                "page": fact.get("page"),
                "table_id": fact.get("table_id"),
                "cell_id": fact.get("cell_id"),
                "dimensions": dimensions,
                "engine_score": 0,
            }
            answer["score"] = self._score_fact(intent, answer)
            answers.append(answer)
            seen_ids.add(key)

        for hit in text_hits:
            key = ("text", hit["id"])
            if key in seen_ids:
                continue
            answer = {
                "type": "text",
                "id": hit["id"],
                "block_id": hit["id"],
                "page": hit["page"],
                "text": hit["text"],
                "engine_score": hit["score"],
            }
            answer["score"] = self._score_text(intent, answer)
            answers.append(answer)
            seen_ids.add(key)

        has_structured_hits = bool(table_hits or graph_facts or fact_hits)
        if intent.mode != "structured" or not has_structured_hits:
            for hit in vector_hits:
                key = ("vector", hit["id"])
                if key in seen_ids:
                    continue
                answer = {
                    "type": "vector",
                    "id": hit["id"],
                    "source_type": hit["source_type"],
                    "source_id": hit["source_id"],
                    "page": hit.get("page"),
                    "text": hit.get("text", ""),
                    "engine_score": hit.get("vector_score", 0.0),
                }
                answer["score"] = self._score_vector(intent, answer)
                answers.append(answer)
                seen_ids.add(key)

        answers.sort(key=lambda a: a["score"], reverse=True)

        return {
            "query": intent.raw_query,
            "mode": intent.mode,
            "decomposition": {
                "metric_hint": intent.metric_hint,
                "row_hint": intent.row_hint,
                "col_hint": intent.col_hint,
                "period": intent.period,
                "unit": intent.unit,
            },
            "answers": answers[:limit],
        }

    def query_rag(self, document_id: str, query: str, limit: int = 5, context_k: int = 8) -> dict:
        retrieval = self._recursive_graph_retrieval(
            document_id=document_id,
            query=query,
            limit=limit,
            context_k=context_k,
        )
        return self._build_rag_payload(
            query=query,
            retrieval=retrieval,
            limit=limit,
            context_k=context_k,
            answer_text=None,
            generator="heuristic",
        )

    async def query_rag_llm(
        self,
        document_id: str,
        query: str,
        llm_call: Callable[[str], Awaitable[str | None]],
        limit: int = 5,
        context_k: int = 8,
        require_generation: bool = False,
    ) -> dict:
        retrieval = self._recursive_graph_retrieval(
            document_id=document_id,
            query=query,
            limit=limit,
            context_k=context_k,
        )
        attempts = 0
        llm_answer: str | None = None
        has_query_evidence = self._has_query_evidence(query=query, retrieval=retrieval)
        force_best_effort = False
        saw_llm_output = False
        last_llm_output: str | None = None
        llm_abstained = False
        llm_generated = False
        llm_rescue_attempted = False
        llm_rescue_used = False
        tried_context = [context_k, context_k + 8, context_k + 16]
        seen: set[int] = set()
        for k in tried_context:
            if k in seen or k <= 0:
                continue
            seen.add(k)
            attempts += 1
            prompt = self._build_rag_prompt(
                query=query,
                retrieval=retrieval,
                context_k=k,
                force_best_effort=force_best_effort,
            )
            candidate = await llm_call(prompt)
            if candidate and candidate.strip():
                saw_llm_output = True
                last_llm_output = candidate.strip()
                if self._is_insufficient_answer(candidate) and has_query_evidence:
                    force_best_effort = True
                    llm_abstained = True
                    llm_answer = None
                    continue
                llm_answer = candidate
                llm_generated = True
                break

        if llm_abstained and has_query_evidence:
            llm_rescue_attempted = True
            attempts += 1
            rescue_prompt = self._build_rag_rescue_prompt(
                query=query,
                retrieval=retrieval,
                context_k=min(context_k, 6),
            )
            rescue = await llm_call(rescue_prompt)
            if rescue and rescue.strip():
                saw_llm_output = True
                last_llm_output = rescue.strip()
                if not self._is_insufficient_answer(rescue):
                    llm_answer = rescue.strip()
                    llm_generated = True
                    llm_rescue_used = True

        if not llm_answer and saw_llm_output and last_llm_output and not (llm_abstained and has_query_evidence):
            # Gemini generated a valid abstention response. Treat this as generation success
            # rather than a transport/runtime failure.
            llm_answer = last_llm_output

        if require_generation and not llm_generated:
            raise RuntimeError(
                "LLM generation failed after retries. "
                "Try reducing `context_k` and `limit`, or check LLM API quota/safety response."
            )

        if llm_generated:
            generator = "llm_rescue" if llm_rescue_used else "llm"
        elif llm_answer and self._is_insufficient_answer(llm_answer):
            generator = "llm_abstained"
        else:
            generator = "heuristic_fallback"
        return self._build_rag_payload(
            query=query,
            retrieval=retrieval,
            limit=limit,
            context_k=context_k,
            answer_text=llm_answer,
            generator=generator,
            generation_meta={
                "attempted": True,
                "attempts": attempts,
                "succeeded": bool(llm_generated and llm_answer and llm_answer.strip()),
                "llm_abstained": llm_abstained,
                "llm_generated": llm_generated,
                "llm_rescue_attempted": llm_rescue_attempted,
                "llm_rescue_used": llm_rescue_used,
                "has_query_evidence": has_query_evidence,
            },
        )

    def _build_rag_payload(
        self,
        query: str,
        retrieval: dict,
        limit: int,
        context_k: int,
        answer_text: str | None,
        generator: str,
        generation_meta: dict | None = None,
    ) -> dict:
        top_answers = retrieval["answers"][:limit]
        final_answer = answer_text.strip() if answer_text and answer_text.strip() else self._fallback_answer_text(retrieval, context_k=context_k)

        citations = []
        for item in top_answers:
            citations.append(
                {
                    "type": item["type"],
                    "id": item["id"],
                    "page": item.get("page"),
                    "table_id": item.get("table_id"),
                    "cell_id": item.get("cell_id"),
                    "source_id": item.get("source_id"),
                }
            )

        return {
            "query": query,
            "answer": final_answer,
            "citations": citations,
            "generator": generator,
            "generation_meta": generation_meta or {"attempted": False, "attempts": 0, "succeeded": False},
            "retrieval": retrieval,
        }

    def _recursive_graph_retrieval(self, document_id: str, query: str, limit: int, context_k: int) -> dict:
        base = self.query(document_id=document_id, query=query, limit=max(limit * 4, context_k * 4))
        if not hasattr(self.storage, "get_graph_edges_for_nodes") or not hasattr(self.storage, "get_graph_nodes_by_ids"):
            return base

        seed_scores = self._seed_node_scores(query, base.get("answers", []), document_id=document_id, context_k=context_k)
        if not seed_scores:
            return base

        scored_nodes = dict(seed_scores)
        frontier = dict(seed_scores)
        visited: set[str] = set()
        depth = 2
        branch_k = max(8, context_k)
        graph_trace: list[dict] = []

        for hop in range(depth):
            frontier_ids = [node_id for node_id in frontier if node_id not in visited]
            if not frontier_ids:
                break
            visited.update(frontier_ids)
            edges = self.storage.get_graph_edges_for_nodes(document_id=document_id, node_ids=frontier_ids, limit=branch_k * 40)
            if not edges:
                break

            candidate_scores: dict[str, float] = {}
            candidate_relation: dict[str, str] = {}
            candidate_parent: dict[str, str] = {}
            frontier_set = set(frontier_ids)
            for edge in edges:
                source_id = edge.get("source_id")
                target_id = edge.get("target_id")
                relation = str(edge.get("relation") or "")
                if source_id in frontier_set and target_id not in visited:
                    parent_id = source_id
                    neighbor_id = target_id
                elif target_id in frontier_set and source_id not in visited:
                    if relation == "CONTAINS":
                        continue
                    parent_id = target_id
                    neighbor_id = source_id
                else:
                    continue
                if str(neighbor_id).startswith("doc::"):
                    continue
                parent_score = float(frontier.get(parent_id, 0.0))
                score = parent_score * 0.66 + self._relation_weight(relation)
                if score <= candidate_scores.get(neighbor_id, -1e9):
                    continue
                candidate_scores[neighbor_id] = score
                candidate_relation[neighbor_id] = relation
                candidate_parent[neighbor_id] = parent_id

            if not candidate_scores:
                break

            nodes = self.storage.get_graph_nodes_by_ids(document_id=document_id, node_ids=list(candidate_scores.keys()))
            node_by_id = {node["id"]: node for node in nodes}
            for node_id, base_score in list(candidate_scores.items()):
                node = node_by_id.get(node_id)
                if not node:
                    continue
                affinity = self._node_query_affinity(query=query, node=node)
                combined = base_score + affinity
                if combined > scored_nodes.get(node_id, -1e9):
                    scored_nodes[node_id] = combined
                candidate_scores[node_id] = combined

            ordered_new = sorted(candidate_scores.items(), key=lambda kv: kv[1], reverse=True)
            frontier = {node_id: score for node_id, score in ordered_new[: branch_k * 2]}

            graph_trace.append(
                {
                    "hop": hop + 1,
                    "expanded_from": frontier_ids[:branch_k],
                    "new_nodes": [
                        {
                            "node_id": node_id,
                            "score": round(score, 4),
                            "relation": candidate_relation.get(node_id),
                            "parent": candidate_parent.get(node_id),
                        }
                        for node_id, score in ordered_new[:branch_k]
                    ],
                }
            )

        seed_ids = set(seed_scores.keys())
        top_node_ids = [node_id for node_id, _ in sorted(scored_nodes.items(), key=lambda kv: kv[1], reverse=True)[: context_k * 4]]
        top_nodes = self.storage.get_graph_nodes_by_ids(document_id=document_id, node_ids=top_node_ids)
        node_by_id = {item["id"]: item for item in top_nodes}

        graph_answers: list[dict] = []
        for node_id in top_node_ids:
            node = node_by_id.get(node_id)
            if not node:
                continue
            node_type = str(node.get("node_type") or "")
            if node_type in {"document", "period", "unit"}:
                continue
            if node_id in seed_ids and node_type == "block":
                continue
            context_text = self._graph_node_to_context(node)
            if not context_text:
                continue
            score = 2.8 + float(scored_nodes.get(node_id, 0.0)) * 0.9
            properties = node.get("properties") or {}
            graph_answers.append(
                {
                    "type": "graph_context",
                    "id": node_id,
                    "node_type": node.get("node_type"),
                    "page": properties.get("page"),
                    "text": context_text,
                    "engine_score": float(scored_nodes.get(node_id, 0.0)),
                    "score": score,
                }
            )

        merged = self._merge_answers(graph_answers, base.get("answers", []))
        retrieval = dict(base)
        retrieval["mode"] = "graph_recursive"
        retrieval["answers"] = merged[: max(limit * 3, context_k * 3)]
        retrieval["graph_trace"] = graph_trace
        retrieval["seed_nodes"] = [
            {"node_id": node_id, "score": round(score, 4)}
            for node_id, score in sorted(seed_scores.items(), key=lambda kv: kv[1], reverse=True)[: context_k]
        ]
        return retrieval

    def _fallback_answer_text(self, retrieval: dict, context_k: int) -> str:
        structured = [a for a in retrieval["answers"] if a["type"] in {"table_key_value", "graph_fact", "fact"}]
        if structured:
            primary = structured[0]
            value = primary.get("value")
            unit = primary.get("unit") or ""
            page = primary.get("page")
            answer_text = f"Best matched value: {value} {unit}".strip()
            if page is not None:
                answer_text += f" (page {page})"
            return answer_text

        text_candidates = [a for a in retrieval["answers"] if a["type"] == "text"][:2]
        if text_candidates:
            snippets = [candidate.get("text", "")[:240] for candidate in text_candidates]
            return " ".join(snippets).strip()

        graph_candidates = [a for a in retrieval["answers"] if a["type"] == "graph_context"][:2]
        if graph_candidates:
            snippets = [candidate.get("text", "")[:240] for candidate in graph_candidates]
            return " ".join(snippets).strip()

        vector_candidates = [a for a in retrieval["answers"] if a["type"] == "vector"][:context_k]
        if vector_candidates:
            snippets = [candidate.get("text", "")[:240] for candidate in vector_candidates[:2]]
            return " ".join(snippets).strip()
        return "No grounded answer found in extracted content."

    def _build_rag_prompt(self, query: str, retrieval: dict, context_k: int, force_best_effort: bool = False) -> str:
        contexts = self._select_prompt_contexts(query=query, retrieval=retrieval, context_k=context_k)
        context_lines: list[str] = []
        for idx, item in enumerate(contexts, start=1):
            context_lines.append(f"{idx}. {self._answer_to_context_line(item, query=query)}")
        context_block = "\n".join(context_lines) if context_lines else "No context found."
        instruction = (
            "You are a factual QA assistant. "
            "Answer ONLY using the context below. "
            "If context is insufficient, say exactly: 'Insufficient evidence in retrieved context.'"
        )
        if force_best_effort:
            instruction = (
                "You are a factual QA assistant. "
                "Answer ONLY using the context below. "
                "If any context line contains the target entity/metric/year, provide the best supported answer from those lines. "
                "Use 'Insufficient evidence in retrieved context.' ONLY when no line is relevant."
            )
        return (
            f"{instruction}\n\n"
            f"Question: {query}\n\n"
            "Context:\n"
            f"{context_block}\n\n"
            "Return concise answer with key number and unit when available."
        )

    def _build_rag_rescue_prompt(self, query: str, retrieval: dict, context_k: int) -> str:
        contexts = self._select_prompt_contexts(query=query, retrieval=retrieval, context_k=max(4, context_k))
        intent = self.plan(query)

        scored: list[tuple[float, str]] = []
        for item in contexts:
            line = self._answer_to_context_line(item, query=query)
            row_overlap = self._phrase_overlap(intent.row_hint, line)
            metric_overlap = self._phrase_overlap(intent.metric_hint, line)
            col_overlap = self._phrase_overlap(intent.col_hint or intent.period, line)
            has_period = 1.0 if intent.period and intent.period in line else 0.0
            has_number = 1.0 if any(ch.isdigit() for ch in line) else 0.0
            score = 2.8 * row_overlap + 2.4 * metric_overlap + 2.0 * col_overlap + 1.2 * has_period + has_number
            scored.append((score, line))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        lines = [line for _, line in scored if line][: max(3, min(6, context_k))]
        if not lines:
            lines = [self._answer_to_context_line(item, query=query) for item in contexts[: max(2, context_k)]]

        evidence_block = "\n".join(f"- {line}" for line in lines)
        return (
            "You are a strict data extraction assistant.\n"
            "Use ONLY the evidence lines below.\n"
            "If at least one line is relevant to the query, answer with ONE sentence containing the exact value and year.\n"
            "If no line is relevant, reply exactly: 'Insufficient evidence in retrieved context.'\n\n"
            f"Query: {query}\n"
            f"Hints: metric={intent.metric_hint or ''}; row={intent.row_hint or ''}; period={intent.period or ''}; column={intent.col_hint or ''}\n\n"
            "Evidence lines:\n"
            f"{evidence_block}\n\n"
            "Answer format: <metric/entity> in <period> was <value> <unit if available> (page <n if known>)."
        )

    def _answer_to_context_line(self, item: dict, query: str | None = None) -> str:
        item_type = item.get("type")
        page = item.get("page")
        page_suffix = f" [page {page}]" if page is not None else ""
        if item_type == "table_key_value":
            return (
                f"(table) row={item.get('row_key')} | col={item.get('col_key')} | "
                f"value={item.get('value_raw')} | unit={item.get('unit') or ''}{page_suffix}"
            )
        if item_type in {"graph_fact", "fact"}:
            return (
                f"(fact) metric={item.get('metric')} | value={item.get('value_raw')} | "
                f"unit={item.get('unit') or ''} | period={item.get('period') or ''}{page_suffix}"
            )
        if item_type == "vector":
            return f"(vector) {self._focus_text_snippet(str(item.get('text', '')), query=query)}{page_suffix}"
        if item_type == "graph_context":
            return f"(graph:{item.get('node_type')}) {self._focus_text_snippet(str(item.get('text', '')), query=query)}{page_suffix}"
        return f"(text) {self._focus_text_snippet(str(item.get('text', '')), query=query)}{page_suffix}"

    def _focus_text_snippet(self, text: str, query: str | None, max_chars: int = 560) -> str:
        clean = " ".join((text or "").split())
        if not clean:
            return ""
        if len(clean) <= max_chars:
            return clean
        if not query:
            return clean[:max_chars]

        period_match = re.search(r"\b\d{4}(?:[-/]\d{2,4})?\b", query)
        focus_terms: list[str] = []
        if period_match:
            focus_terms.append(period_match.group(0))
        focus_terms.extend([tok for tok in self._semantic_tokens(query) if len(tok) >= 4])

        lower_clean = clean.lower()
        best_idx = -1
        for term in focus_terms:
            idx = lower_clean.find(term.lower())
            if idx >= 0:
                best_idx = idx
                break
        if best_idx < 0:
            return clean[:max_chars]

        half = max_chars // 2
        start = max(0, best_idx - half)
        end = min(len(clean), start + max_chars)
        if end - start < max_chars:
            start = max(0, end - max_chars)
        return clean[start:end]

    def _seed_node_scores(self, query: str, answers: list[dict], document_id: str, context_k: int) -> dict[str, float]:
        seeds: dict[str, float] = {}
        branch_k = max(8, context_k)
        for item in answers[: branch_k * 2]:
            score = float(item.get("score", item.get("engine_score", 0.0)))
            for node_id in self._answer_seed_node_ids(item):
                seeds[node_id] = max(seeds.get(node_id, -1e9), score)

        if hasattr(self.storage, "search_graph_nodes"):
            direct_nodes = self.storage.search_graph_nodes(
                document_id=document_id,
                query=query,
                limit=branch_k,
            )
            for node in direct_nodes:
                node_id = node.get("id")
                if not node_id:
                    continue
                seeds[node_id] = max(seeds.get(node_id, -1e9), 1.5 + float(node.get("node_score", 0.0)) * 1.8)
        return seeds

    def _answer_seed_node_ids(self, item: dict) -> list[str]:
        out: list[str] = []
        item_type = item.get("type")
        if item_type == "table_key_value":
            out.append(f"table_kv::{item.get('id')}")
        if item_type in {"fact", "graph_fact"}:
            out.append(f"fact::{item.get('id')}")
        table_id = item.get("table_id")
        cell_id = item.get("cell_id")
        if table_id:
            out.append(f"table::{table_id}")
        if cell_id:
            out.append(f"cell::{cell_id}")
        if item_type == "text" and item.get("id"):
            out.append(f"block::{item.get('id')}")
        if item_type == "vector":
            source_type = str(item.get("source_type") or "")
            source_id = str(item.get("source_id") or "")
            if source_type == "fact" and source_id:
                out.append(f"fact::{source_id}")
            elif source_type == "table_kv" and source_id:
                out.append(f"table_kv::{source_id}")
            elif source_type == "block" and source_id:
                out.append(f"block::{source_id.split(':', 1)[0]}")
        return [node_id for node_id in out if node_id and "None" not in node_id]

    def _relation_weight(self, relation: str) -> float:
        weights = {
            "HAS_KEY_VALUE": 1.7,
            "HAS_FACT": 1.6,
            "DERIVED_FROM": 1.4,
            "HAS_CELL": 1.1,
            "HAS_METRIC": 1.3,
            "HAS_PERIOD": 1.0,
            "HAS_UNIT": 0.9,
            "CONTAINS": 0.8,
            "NEXT": 0.3,
        }
        return float(weights.get(relation, 0.5))

    def _node_query_affinity(self, query: str, node: dict) -> float:
        node_type = str(node.get("node_type") or "")
        if node_type in {"document", "period", "unit"}:
            return -0.8
        properties = node.get("properties") or {}
        props_text = ""
        if isinstance(properties, dict):
            parts = [
                properties.get("row_key"),
                properties.get("col_key"),
                properties.get("table_title"),
                properties.get("value_raw"),
                properties.get("period"),
                properties.get("row_header"),
                properties.get("col_header"),
                properties.get("block_type"),
            ]
            props_text = " ".join(str(part) for part in parts if part)
        hay = f"{node.get('label', '')} {props_text}"
        q_tokens = set(self._semantic_tokens(query))
        n_tokens = set(self._semantic_tokens(hay))
        if not q_tokens or not n_tokens:
            return 0.0
        overlap = len(q_tokens & n_tokens)
        return 1.4 * overlap / max(1, len(q_tokens))

    def _graph_node_to_context(self, node: dict) -> str:
        node_type = str(node.get("node_type") or "")
        label = str(node.get("label") or "")
        props = node.get("properties") or {}

        if node_type == "table_kv":
            return (
                f"Table value: row={props.get('row_key')}, col={props.get('col_key')}, "
                f"value={props.get('value_raw')}, unit={props.get('unit') or ''}, "
                f"period={props.get('period') or ''}, table={props.get('table_title') or ''}"
            )
        if node_type == "fact":
            return (
                f"Fact: metric={label}, value={props.get('value_raw')}, unit={props.get('unit') or ''}, "
                f"period={props.get('period') or ''}"
            )
        if node_type == "cell":
            row_header = str(props.get("row_header") or "").strip()
            col_header = str(props.get("col_header") or "").strip()
            if not row_header and not col_header:
                return ""
            return (
                f"Cell: row={row_header}, col={col_header}, "
                f"value={label}, unit={props.get('unit') or ''}"
            )
        if node_type == "table":
            return f"Table: {label}"
        if node_type == "block":
            if len(self._semantic_tokens(label)) < 3:
                return ""
            return label
        if node_type in {"metric", "period", "unit"}:
            return f"{node_type}: {label}"
        return label

    def _merge_answers(self, graph_answers: list[dict], base_answers: list[dict]) -> list[dict]:
        merged: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for item in graph_answers + base_answers:
            key = (str(item.get("type")), str(item.get("id")))
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
        merged.sort(key=lambda item: float(item.get("score", item.get("engine_score", 0.0))), reverse=True)
        return merged

    def _is_insufficient_answer(self, text: str) -> bool:
        value = " ".join((text or "").strip().lower().split())
        return value == "insufficient evidence in retrieved context."

    def _has_query_evidence(self, query: str, retrieval: dict) -> bool:
        contexts = self._select_prompt_contexts(query=query, retrieval=retrieval, context_k=8)
        q_tokens = set(self._semantic_tokens(query))
        if not q_tokens:
            return bool(contexts)
        for item in contexts:
            text = str(item.get("text") or self._answer_to_context_line(item, query=query))
            if not text:
                continue
            tokens = set(self._semantic_tokens(text))
            overlap = len(q_tokens & tokens) / max(1, len(q_tokens))
            if overlap >= 0.30 and any(ch.isdigit() for ch in text):
                return True
        return False

    def _select_prompt_contexts(self, query: str, retrieval: dict, context_k: int) -> list[dict]:
        answers = list(retrieval.get("answers", []))
        q_tokens = set(self._semantic_tokens(query))

        def kind_bonus(item: dict) -> float:
            kind = str(item.get("type") or "")
            if kind in {"table_key_value", "graph_fact", "fact"}:
                return 3.5
            if kind == "graph_context":
                return 2.0
            if kind == "vector":
                return 1.0
            return 0.5

        scored: list[tuple[float, dict]] = []
        for item in answers:
            text = str(item.get("text", ""))
            tokens = set(self._semantic_tokens(text))
            overlap = len(q_tokens & tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            has_number = 1.0 if any(ch.isdigit() for ch in text) else 0.0
            base_score = float(item.get("score", item.get("engine_score", 0.0)))
            total = base_score + kind_bonus(item) + 2.2 * overlap + 0.8 * has_number
            scored.append((total, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        out: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for _, item in scored:
            key = (str(item.get("type")), str(item.get("id")))
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            if len(out) >= max(1, context_k):
                break
        return out

    def _semantic_tokens(self, text: str) -> list[str]:
        stop = {
            "what",
            "is",
            "the",
            "for",
            "in",
            "of",
            "and",
            "value",
            "values",
            "table",
            "data",
            "show",
            "give",
            "with",
        }
        return [
            tok
            for tok in self._tokens(text)
            if len(tok) > 2 and not tok.isdigit() and tok not in stop
        ]

    def _score_table_key_value(self, intent: QueryIntent, answer: dict) -> float:
        score = 4.0
        score += float(answer.get("engine_score", 0))
        score += 1.5 * float(answer.get("confidence", 0.0))
        score += 0.8 if answer.get("value") is not None and answer.get("value") != "" and isinstance(answer.get("value"), (int, float)) else -0.4
        score += 2.8 * self._phrase_overlap(intent.row_hint, answer.get("row_key", ""))
        score += 2.8 * self._phrase_overlap(intent.col_hint, answer.get("col_key", ""))
        score += 2.0 * self._phrase_overlap(intent.metric_hint, f"{answer.get('table_title', '')} {answer.get('row_key', '')} {answer.get('col_key', '')}")
        if intent.period and answer.get("period") == intent.period:
            score += 2.0
        if intent.unit and answer.get("unit") and intent.unit.lower() in str(answer.get("unit", "")).lower():
            score += 1.0
        return score

    def _score_fact(self, intent: QueryIntent, answer: dict) -> float:
        dimensions = answer.get("dimensions") or {}
        row_text = str(dimensions.get("row_header", ""))
        col_text = str(dimensions.get("col_header", ""))

        score = 2.5
        score += float(answer.get("engine_score", 0))
        score += 3.0 * self._phrase_overlap(intent.metric_hint, answer.get("metric", ""))
        score += 2.2 * self._phrase_overlap(intent.row_hint, row_text)
        score += 2.2 * self._phrase_overlap(intent.col_hint, col_text)
        score += 1.2 * self._phrase_overlap(intent.metric_hint, f"{row_text} {col_text}")
        if intent.period and answer.get("period") == intent.period:
            score += 2.0
        if intent.unit and answer.get("unit") and intent.unit.lower() in str(answer.get("unit", "")).lower():
            score += 1.0
        return score

    def _score_text(self, intent: QueryIntent, answer: dict) -> float:
        text = answer.get("text", "")
        lower_text = text.lower()
        bm25_score = float(answer.get("engine_score", 0.0))
        # SQLite FTS5 bm25 uses lower values for stronger lexical matches.
        score = 1.0 + 0.85 * self._lexical_relevance_from_bm25(bm25_score)
        metric_overlap = self._phrase_overlap(intent.metric_hint, text)
        col_overlap = self._phrase_overlap(intent.col_hint, text)
        row_overlap = self._phrase_overlap(intent.row_hint, text)
        row_weight = 2.2 if self._is_quantity_row_hint(intent.row_hint) else 1.0
        score += 4.0 * metric_overlap
        score += row_weight * row_overlap
        score += 1.8 * col_overlap
        important_metric_tokens = self._important_metric_tokens(intent.metric_hint)
        if important_metric_tokens:
            text_tokens = set(self._tokens(text))
            metric_presence = len(set(important_metric_tokens) & text_tokens) / max(1, len(set(important_metric_tokens)))
            score += 2.2 * metric_presence
            if metric_presence <= 0.0:
                score -= 2.6
        if intent.metric_hint and metric_overlap < 0.45:
            score -= 1.6
        if intent.row_hint and self._is_quantity_row_hint(intent.row_hint) and row_overlap < 0.35:
            score -= 1.4
        if intent.row_hint and self._is_quantity_row_hint(intent.row_hint):
            entity_tokens = self._quantity_entity_tokens(intent.row_hint)
            if entity_tokens:
                text_tokens = set(self._tokens(text))
                entity_overlap = len(set(entity_tokens) & text_tokens) / max(1, len(entity_tokens))
                if entity_overlap < 0.8:
                    score -= 2.2
                else:
                    score += 0.9 * entity_overlap
            if "total number" in lower_text:
                score += 1.4
            if "table" in lower_text:
                score += 0.8
            if any(fin in lower_text for fin in ("crore", "revenue", "sales", "growth")):
                score -= 1.3
        if intent.col_hint and col_overlap < 0.35:
            score -= 0.6
        if len(self._tokens(text)) < 3:
            score -= 1.2
        if len(text.strip()) < 16:
            score -= 1.2
        return score

    def _lexical_relevance_from_bm25(self, bm25_score: float) -> float:
        if bm25_score <= 0.0:
            return min(24.0, -bm25_score)
        return 1.0 / (1.0 + bm25_score)

    def _score_vector(self, intent: QueryIntent, answer: dict) -> float:
        text = answer.get("text", "")
        lower_text = text.lower()
        metric_overlap = self._phrase_overlap(intent.metric_hint, text)
        col_overlap = self._phrase_overlap(intent.col_hint, text)
        row_overlap = self._phrase_overlap(intent.row_hint, text)
        row_weight = 2.0 if self._is_quantity_row_hint(intent.row_hint) else 1.2
        score = 0.5 + 2.5 * float(answer.get("engine_score", 0.0))
        score += 3.2 * metric_overlap
        score += row_weight * row_overlap
        score += 1.4 * col_overlap
        important_metric_tokens = self._important_metric_tokens(intent.metric_hint)
        if important_metric_tokens:
            text_tokens = set(self._tokens(text))
            metric_presence = len(set(important_metric_tokens) & text_tokens) / max(1, len(set(important_metric_tokens)))
            score += 1.8 * metric_presence
            if metric_presence <= 0.0:
                score -= 2.0
        if intent.metric_hint and metric_overlap < 0.45:
            score -= 1.0
        if intent.row_hint and self._is_quantity_row_hint(intent.row_hint) and row_overlap < 0.35:
            score -= 1.0
        if intent.row_hint and self._is_quantity_row_hint(intent.row_hint):
            entity_tokens = self._quantity_entity_tokens(intent.row_hint)
            if entity_tokens:
                text_tokens = set(self._tokens(text))
                entity_overlap = len(set(entity_tokens) & text_tokens) / max(1, len(entity_tokens))
                if entity_overlap < 0.8:
                    score -= 1.6
                else:
                    score += 0.7 * entity_overlap
            if any(fin in lower_text for fin in ("crore", "revenue", "sales", "growth")):
                score -= 0.8
        return score

    def _phrase_overlap(self, hint: str | None, text: str) -> float:
        if not hint:
            return 0.0
        hint_tokens = set(self._tokens(hint))
        if not hint_tokens:
            return 0.0
        text_tokens = set(self._tokens(text))
        if not text_tokens:
            return 0.0
        overlap = len(hint_tokens & text_tokens)
        return overlap / max(1, len(hint_tokens))

    def _tokens(self, text: str) -> list[str]:
        return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 1]

    def _fts_query(self, query: str, intent: QueryIntent | None = None) -> str:
        raw_tokens = self._tokens(query)
        stop = {"what", "is", "the", "of", "in", "for", "and", "to", "a", "an", "show", "give", "me", "od"}
        tokens: list[str] = []
        for tok in raw_tokens:
            if tok in stop:
                continue
            if tok.isdigit():
                if len(tok) >= 4:
                    tokens.append(tok)
                continue
            tokens.append(tok)
        if not tokens:
            return query

        metric_tokens = self._important_metric_tokens(intent.metric_hint if intent else None)
        years = re.findall(r"\b\d{4}\b", query)
        acronym_tokens = [tok for tok in metric_tokens if tok.isalpha() and 2 <= len(tok) <= 4]
        if acronym_tokens:
            required: list[str] = []
            required.extend(acronym_tokens[:1])
            if years:
                required.append(years[0])
            descriptors = [tok for tok in metric_tokens if tok not in required and tok not in {"net", "gross", "total"}]
            if descriptors:
                required.append(descriptors[0])
            if len(required) >= 2:
                return " AND ".join(required)

        selected = tokens
        deduped: list[str] = []
        seen: set[str] = set()
        for token in selected:
            if token in seen:
                continue
            deduped.append(token)
            seen.add(token)
        return " OR ".join(deduped[:10])

    def _is_quantity_row_hint(self, row_hint: str | None) -> bool:
        if not row_hint:
            return False
        value = row_hint.lower().strip()
        return value.startswith("number of ") or value.startswith("count of ") or value.startswith("no of ")

    def _quantity_entity_tokens(self, row_hint: str | None) -> list[str]:
        if not row_hint:
            return []
        value = row_hint.lower().strip()
        for prefix in ("number of ", "count of ", "no of "):
            if value.startswith(prefix):
                remainder = value[len(prefix) :].strip()
                return [tok for tok in self._tokens(remainder) if len(tok) > 2]
        return []

    def _important_metric_tokens(self, metric_hint: str | None) -> list[str]:
        if not metric_hint:
            return []
        generic = {"net", "gross", "total", "number", "value", "values", "rate", "ratio", "share"}
        return [tok for tok in self._tokens(metric_hint) if tok not in generic]
