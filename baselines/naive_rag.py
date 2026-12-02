"""Naive KG-RAG baselines (1-hop and 2-hop unranked neighbor retrieval)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from adapters.base import KGAdapter, Triple
from eval.metrics import contains_answer
from utils.llm import LLMClient, pack_lines_to_budget

SYSTEM_NAIVE = (
    "You are a knowledge-grounded question answering assistant. "
    "Answer using ONLY the provided knowledge graph evidence. "
    "Do not use outside knowledge. "
    "If evidence is insufficient, say 'I don't know'. "
    "Keep your answer concise."
)


def retrieve_naive_neighbors(
    adapter: KGAdapter,
    seed_entities: Sequence[str],
    hops: int = 1,
) -> Tuple[List[Triple], List[Triple]]:
    """Retrieve deterministic 1-hop and optional 2-hop neighbors without ranking."""
    hop1_set = set()
    hop1_entities = set()
    for entity in seed_entities:
        for h, r, t in adapter.neighbors(entity):
            hop1_set.add((h, r, t))
            if h == entity:
                hop1_entities.add(t)
            elif t == entity:
                hop1_entities.add(h)

    hop1 = sorted(hop1_set)
    if hops < 2:
        return hop1, []

    hop2_set = set()
    for entity in sorted(hop1_entities):
        for triple in adapter.neighbors(entity):
            if triple not in hop1_set:
                hop2_set.add(triple)
    return hop1, sorted(hop2_set)


class NaiveKGRAGBaseline:
    """Port of Notebook naive_kg_rag (1-hop) and naive_kg_rag_2hop with safe token budgeting."""

    def __init__(
        self,
        llm: LLMClient,
        hops: int = 2,
        context_token_budget: int = 800,
        max_new_tokens: int = 40,
    ):
        self.llm = llm
        self.hops = hops
        self.context_token_budget = context_token_budget
        self.max_new_tokens = max_new_tokens

    def run_question(
        self,
        qid: str,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        hop1, hop2 = retrieve_naive_neighbors(adapter, seed_entities, hops=self.hops)
        ordered = hop1 + hop2
        lines = [f"{h} --[{r}]--> {t}" for h, r, t in ordered]

        # Line-by-line packing avoids tokenizing >131k tokens at once (Notebook Cell 36 fix)
        kept_lines, ctx_tokens = pack_lines_to_budget(
            lines, self.llm.count_tokens, self.context_token_budget
        )
        context = "\n".join(kept_lines)
        gold_in_ctx = (
            any(contains_answer(context, g) for g in gold_answers)
            if gold_answers is not None
            else None
        )

        if not kept_lines:
            return {
                "qid": qid,
                "question": question,
                "entities": list(seed_entities),
                "hop1_triples": len(hop1),
                "hop2_triples": len(hop2),
                "retrieved_triples": len(ordered),
                "ctx_triples": 0,
                "ctx_tokens": 0,
                "input_tokens": 0,
                "answer": "I don't know",
                "latency_seconds": 0.0,
                "peak_gpu_gb": 0.0,
                "gold_in_context": gold_in_ctx,
            }

        user_prompt = (
            f"Question: {question}\n\n"
            f"Knowledge Graph Evidence:\n{context}\n\n"
            "Answer:"
        )
        gen = self.llm.generate(
            system_prompt=SYSTEM_NAIVE,
            user_prompt=user_prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        return {
            "qid": qid,
            "question": question,
            "entities": list(seed_entities),
            "hop1_triples": len(hop1),
            "hop2_triples": len(hop2),
            "retrieved_triples": len(ordered),
            "ctx_triples": len(kept_lines),
            "ctx_tokens": ctx_tokens,
            "input_tokens": gen.input_tokens,
            "answer": gen.text,
            "latency_seconds": gen.latency_seconds,
            "peak_gpu_gb": gen.peak_gpu_memory_gb,
            "gold_in_context": gold_in_ctx,
        }
