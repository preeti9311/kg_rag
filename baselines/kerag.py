"""KERAG (Neighborhood KG-RAG, 2025) baseline: Entity-level neighborhood + LLM filtering."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from adapters.base import KGAdapter, Triple
from eval.metrics import contains_answer
from utils.llm import LLMClient, pack_lines_to_budget

from .naive_rag import retrieve_naive_neighbors
from .ranked_rag import JUNK_PREFIXES, SYSTEM_V3

SYSTEM_KERAG_FILTER = (
    "You are filtering knowledge graph relations for question answering. "
    "Given a question and a list of KG relations, return ONLY the relevant relation names, "
    "one per line, up to 10 relations."
)


class KERAGBaseline:
    """Two-stage Neighborhood KG-RAG: 1/2-hop neighborhood -> LLM relation filtering -> QA."""

    def __init__(
        self,
        llm: LLMClient,
        hops: int = 2,
        budget: int = 3000,
        max_new_tokens: int = 64,
        max_filter_relations: int = 80,
    ):
        self.llm = llm
        self.hops = hops
        self.budget = budget
        self.max_new_tokens = max_new_tokens
        self.max_filter_relations = max_filter_relations

    def run_question(
        self,
        qid: str,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        hop1, hop2 = retrieve_naive_neighbors(adapter, seed_entities, hops=self.hops)
        pool: List[Triple] = [
            t for t in (hop1 + hop2) if not t[1].startswith(JUNK_PREFIXES)
        ]
        if not pool:
            return {
                "qid": qid,
                "question": question,
                "entities": list(seed_entities),
                "ctx_triples": 0,
                "ctx_tokens": 0,
                "input_tokens": 0,
                "peak_gpu_gb": 0.0,
                "latency_seconds": 0.0,
                "answer": "I don't know",
                "gold_in_context": False if gold_answers is not None else None,
            }

        unique_rels = sorted({r for _, r, _ in pool})[: self.max_filter_relations]
        filter_gen = self.llm.generate(
            system_prompt=SYSTEM_KERAG_FILTER,
            user_prompt=f"Question: {question}\n\nRelations:\n" + "\n".join(unique_rels),
            max_new_tokens=96,
            do_sample=False,
        )
        selected_raw = {line.strip().lower() for line in filter_gen.text.splitlines() if line.strip()}
        filtered = [t for t in pool if any(r in t[1].lower() for r in selected_raw)]
        if not filtered:
            filtered = pool

        lines = [f"{h} | {r} | {t}" for h, r, t in filtered]
        kept_lines, ctx_tokens = pack_lines_to_budget(lines, self.llm.count_tokens, self.budget)
        ctx = "\n".join(kept_lines)
        gold_in_ctx = (
            any(contains_answer(ctx, g) for g in gold_answers)
            if gold_answers is not None
            else None
        )

        qa_gen = self.llm.generate(
            system_prompt=SYSTEM_V3,
            user_prompt=f"Question: {question}\n\nKnowledge Graph Facts:\n{ctx}\n\nAnswer:",
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        return {
            "qid": qid,
            "question": question,
            "entities": list(seed_entities),
            "ctx_triples": len(kept_lines),
            "ctx_tokens": ctx_tokens,
            "input_tokens": qa_gen.input_tokens,
            "peak_gpu_gb": max(filter_gen.peak_gpu_memory_gb, qa_gen.peak_gpu_memory_gb),
            "latency_seconds": round(filter_gen.latency_seconds + qa_gen.latency_seconds, 4),
            "answer": qa_gen.text,
            "gold_in_context": gold_in_ctx,
        }
