"""Think-on-Graph (ToG) baseline: iterative beam search over KG reasoning paths."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from adapters.base import KGAdapter, Triple
from eval.metrics import contains_answer
from utils.llm import LLMClient, pack_lines_to_budget

from .ranked_rag import JUNK_PREFIXES, SYSTEM_V3, lexical_relation_scorer

SYSTEM_TOG_REL = (
    "Select up to {width} relations from the list that are most helpful to answer the question. "
    "Return ONLY the exact relation names, one per line."
)
SYSTEM_TOG_SUFFICIENT = (
    "Given the question and retrieved knowledge graph triples, is the evidence sufficient to answer? "
    "Reply ONLY 'Yes' or 'No'."
)


class ToGBaseline:
    """Beam search on KG paths (width W, depth D) inspired by Sun et al. (ToG)."""

    def __init__(
        self,
        llm: LLMClient,
        width: int = 3,
        depth: int = 2,
        budget: int = 3000,
        max_new_tokens: int = 64,
    ):
        self.llm = llm
        self.width = width
        self.depth = depth
        self.budget = budget
        self.max_new_tokens = max_new_tokens

    def _select_relations(self, question: str, relations: List[str]) -> Tuple[List[str], float, float]:
        if len(relations) <= self.width:
            return relations, 0.0, 0.0
        # Pre-rank to keep prompt bounded on high-degree nodes
        lex = lexical_relation_scorer(question, relations)
        shortlist = sorted(relations, key=lambda r: -lex.get(r, 0.0))[:40]
        gen = self.llm.generate(
            system_prompt=SYSTEM_TOG_REL.format(width=self.width),
            user_prompt=f"Question: {question}\n\nRelations:\n" + "\n".join(shortlist),
            max_new_tokens=64,
            do_sample=False,
        )
        chosen = []
        raw_lines = [x.strip() for x in gen.text.splitlines() if x.strip()]
        for cand in shortlist:
            if any(cand.lower() in line.lower() for line in raw_lines):
                chosen.append(cand)
        if not chosen:
            chosen = shortlist[: self.width]
        return chosen[: self.width], gen.latency_seconds, gen.peak_gpu_memory_gb

    def run_question(
        self,
        qid: str,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        frontier: List[str] = list(seed_entities)
        visited_entities: Set[str] = set(seed_entities)
        collected: List[Triple] = []
        seen_triples: Set[Triple] = set()
        total_latency = 0.0
        max_peak = 0.0

        for hop in range(self.depth):
            if not frontier:
                break
            next_frontier: List[str] = []
            for entity in frontier[: self.width]:
                nbs = [t for t in adapter.neighbors(entity) if not t[1].startswith(JUNK_PREFIXES)]
                rels = sorted({r for _, r, _ in nbs})
                if not rels:
                    continue
                chosen_rels, lat, pk = self._select_relations(question, rels)
                total_latency += lat
                max_peak = max(max_peak, pk)
                chosen_set = set(chosen_rels)

                for h, r, t in nbs:
                    if r in chosen_set and (h, r, t) not in seen_triples:
                        seen_triples.add((h, r, t))
                        collected.append((h, r, t))
                        other = t if h == entity else h
                        if other not in visited_entities:
                            visited_entities.add(other)
                            next_frontier.append(other)

            frontier = next_frontier[: self.width]
            if collected and hop + 1 < self.depth:
                preview = "\n".join(f"{h} | {r} | {t}" for h, r, t in collected[:40])
                suff = self.llm.generate(
                    system_prompt=SYSTEM_TOG_SUFFICIENT,
                    user_prompt=f"Question: {question}\n\nTriples:\n{preview}",
                    max_new_tokens=8,
                    do_sample=False,
                )
                total_latency += suff.latency_seconds
                max_peak = max(max_peak, suff.peak_gpu_memory_gb)
                if suff.text.lower().startswith("yes"):
                    break

        lines = [f"{h} | {r} | {t}" for h, r, t in collected]
        kept_lines, ctx_tokens = pack_lines_to_budget(lines, self.llm.count_tokens, self.budget)
        ctx = "\n".join(kept_lines)
        gold_in_ctx = (
            any(contains_answer(ctx, g) for g in gold_answers)
            if gold_answers is not None
            else None
        )

        if not kept_lines:
            return {
                "qid": qid,
                "question": question,
                "entities": list(seed_entities),
                "ctx_triples": 0,
                "ctx_tokens": 0,
                "input_tokens": 0,
                "peak_gpu_gb": max_peak,
                "latency_seconds": round(total_latency, 4),
                "answer": "I don't know",
                "gold_in_context": gold_in_ctx,
            }

        qa_gen = self.llm.generate(
            system_prompt=SYSTEM_V3,
            user_prompt=f"Question: {question}\n\nKnowledge Graph Facts:\n{ctx}\n\nAnswer:",
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        total_latency += qa_gen.latency_seconds
        max_peak = max(max_peak, qa_gen.peak_gpu_memory_gb)
        return {
            "qid": qid,
            "question": question,
            "entities": list(seed_entities),
            "ctx_triples": len(kept_lines),
            "ctx_tokens": ctx_tokens,
            "input_tokens": qa_gen.input_tokens,
            "peak_gpu_gb": max_peak,
            "latency_seconds": round(total_latency, 4),
            "answer": qa_gen.text,
            "gold_in_context": gold_in_ctx,
        }
