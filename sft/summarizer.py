"""Module 3 inference: Noise-Resilient Chain-of-Thought (CoT) Summarizer."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

from adapters.base import Triple
from eval.metrics import contains_answer
from utils.llm import LLMClient, pack_lines_to_budget

from .data_builder import SYSTEM_COT_SUMMARIZER
from .verbalizer import verbalize_subgraph

FINAL_ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)


def extract_final_answer(raw_output: str) -> str:
    """Parse concise answer from CoT output (`Final Answer: ...`)."""
    text = (raw_output or "").strip()
    if not text:
        return "I don't know"
    m = FINAL_ANSWER_RE.search(text)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        return ans if ans else "I don't know"
    # Fallback: take last non-empty line if model omitted prefix
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "I don't know"


class CoTSummarizer:
    """Module 3: Subgraph verbalization + CoT reasoning + grounded answer or abstention."""

    def __init__(
        self,
        llm: LLMClient,
        budget: int = 3000,
        max_new_tokens: int = 160,
        bridge_cvt: bool = True,
    ):
        self.llm = llm
        self.budget = budget
        self.max_new_tokens = max_new_tokens
        self.bridge_cvt = bridge_cvt

    def summarize(
        self,
        qid: str,
        question: str,
        triples: Sequence[Triple],
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        lines = verbalize_subgraph(triples, bridge_cvt=self.bridge_cvt)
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
                "ctx_triples": 0,
                "ctx_tokens": 0,
                "input_tokens": 0,
                "peak_gpu_gb": 0.0,
                "latency_seconds": 0.0,
                "raw_cot_output": "Reasoning:\n1. No retrieved evidence.\nFinal Answer: I don't know",
                "answer": "I don't know",
                "gold_in_context": gold_in_ctx,
            }

        user_prompt = f"Question: {question}\n\nKnowledge Graph Evidence:\n{ctx}"
        gen = self.llm.generate(
            system_prompt=SYSTEM_COT_SUMMARIZER,
            user_prompt=user_prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        parsed_ans = extract_final_answer(gen.text)
        return {
            "qid": qid,
            "question": question,
            "ctx_triples": len(kept_lines),
            "ctx_tokens": ctx_tokens,
            "input_tokens": gen.input_tokens,
            "peak_gpu_gb": gen.peak_gpu_memory_gb,
            "latency_seconds": gen.latency_seconds,
            "raw_cot_output": gen.text,
            "answer": parsed_ans,
            "gold_in_context": gold_in_ctx,
        }
