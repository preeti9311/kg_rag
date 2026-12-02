"""Tool-Calling LLM baseline (ReAct-style KG querying over KGAdapter)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from adapters.base import KGAdapter
from eval.metrics import contains_answer
from utils.llm import LLMClient

SYSTEM_TOOL_CALLING = """You are a knowledge-graph agent. You may inspect the KG using tools before answering.
Available actions (output ONE JSON object per turn):
1. {"action": "get_relations", "entity": "<entity_name>"}
2. {"action": "get_triples", "entity": "<entity_name>", "relation_contains": "<substring>"}
3. {"action": "finish", "answer": "<entities separated by ';' or I don't know>"}

Answer ONLY from observed KG triples. If evidence is insufficient, finish with "I don't know"."""


def _parse_action(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except Exception:
            pass
    return {"action": "finish", "answer": text.strip() or "I don't know"}


class ToolCallingKGRAGBaseline:
    """Iterative tool-calling KG-RAG baseline."""

    def __init__(self, llm: LLMClient, max_steps: int = 4, max_triples_per_call: int = 30, max_new_tokens: int = 96):
        self.llm = llm
        self.max_steps = max_steps
        self.max_triples_per_call = max_triples_per_call
        self.max_new_tokens = max_new_tokens

    def run_question(
        self,
        qid: str,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        observed_triples: List[str] = []
        trace: List[str] = [f"Question: {question}", f"Seed entities: {list(seed_entities)}"]
        total_latency = 0.0
        max_peak = 0.0
        last_input_tokens = 0
        final_answer = "I don't know"

        for step in range(self.max_steps):
            prompt = "\n".join(trace) + "\n\nNext action JSON:"
            gen = self.llm.generate(
                system_prompt=SYSTEM_TOOL_CALLING,
                user_prompt=prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            total_latency += gen.latency_seconds
            max_peak = max(max_peak, gen.peak_gpu_memory_gb)
            last_input_tokens = gen.input_tokens
            act = _parse_action(gen.text)
            action_name = str(act.get("action", "")).lower()

            if action_name == "finish":
                final_answer = str(act.get("answer", "I don't know")).strip() or "I don't know"
                break
            elif action_name == "get_relations":
                ent = str(act.get("entity", seed_entities[0] if seed_entities else ""))
                rels = sorted({r for _, r, _ in adapter.neighbors(ent)})[:40]
                trace.append(f"Step {step+1} Action: get_relations({ent}) -> {rels}")
            elif action_name == "get_triples":
                ent = str(act.get("entity", seed_entities[0] if seed_entities else ""))
                substr = str(act.get("relation_contains", "")).lower()
                nbs = adapter.neighbors(ent)
                matched = [
                    f"{h} | {r} | {t}"
                    for h, r, t in nbs
                    if (not substr or substr in r.lower())
                ][: self.max_triples_per_call]
                observed_triples.extend(matched)
                trace.append(f"Step {step+1} Action: get_triples({ent}, {substr}) ->\n" + "\n".join(matched))
            else:
                final_answer = gen.text.strip() or "I don't know"
                break

        ctx_text = "\n".join(observed_triples)
        gold_in_ctx = (
            any(contains_answer(ctx_text, g) for g in gold_answers)
            if gold_answers is not None
            else None
        )
        return {
            "qid": qid,
            "question": question,
            "entities": list(seed_entities),
            "ctx_triples": len(observed_triples),
            "ctx_tokens": self.llm.count_tokens(ctx_text),
            "input_tokens": last_input_tokens,
            "peak_gpu_gb": max_peak,
            "latency_seconds": round(total_latency, 4),
            "answer": final_answer,
            "gold_in_context": gold_in_ctx,
        }
