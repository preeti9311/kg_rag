"""Offline SFT dataset builder for Module 3: CoT rationales + refusal triggers + noisy negatives."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from adapters.base import KGAdapter, Triple
from eval.metrics import contains_answer

from .verbalizer import verbalize_subgraph

SYSTEM_COT_SUMMARIZER = """You are a trustworthy knowledge-graph reasoning assistant.
Given a question and knowledge-graph evidence triples, reason step-by-step using ONLY the provided evidence.
Do not use outside knowledge or guess unsupported entities.
Output format:
Reasoning:
1. <supporting triple or evidence check>
2. <conclusion on sufficiency>
Final Answer: <concise answers separated by ';', or "I don't know" if evidence is insufficient>"""


def _supporting_triples(triples: Sequence[Triple], gold_answers: Sequence[str]) -> List[Triple]:
    hits: List[Triple] = []
    for h, r, t in triples:
        text = f"{h} {t}"
        if any(contains_answer(text, g) for g in gold_answers):
            hits.append((h, r, t))
    return hits


def _distractor_triples(triples: Sequence[Triple], gold_answers: Sequence[str]) -> List[Triple]:
    out: List[Triple] = []
    for h, r, t in triples:
        text = f"{h} {t}"
        if not any(contains_answer(text, g) for g in gold_answers):
            out.append((h, r, t))
    return out


def build_cot_sft_examples(
    train_items: Sequence[Dict[str, Any]],
    adapter_factory: Callable[[str], KGAdapter],
    retriever_fn: Callable[[str, Sequence[str], KGAdapter], Sequence[Triple]],
    seed: int = 42,
    max_examples: Optional[int] = None,
    noisy_ratio: float = 0.35,
    refusal_ratio: float = 0.25,
) -> List[Dict[str, Any]]:
    """Construct SFT chat dataset strictly from train split (positives, noisy negatives, refusals)."""
    rng = random.Random(seed)
    examples: List[Dict[str, Any]] = []

    for item in train_items:
        if max_examples is not None and len(examples) >= max_examples:
            break
        if item.get("split", "train") != "train":
            raise ValueError(f"Leakage guard: non-train item {item.get('qid')} passed to SFT builder")

        qid = item["qid"]
        question = item["question"]
        gold = [str(a) for a in item["answer"] if str(a).strip()]
        q_entities = item["q_entity"]
        if not gold or not q_entities:
            continue

        ad = adapter_factory(qid)
        try:
            retrieved = list(retriever_fn(question, q_entities, ad))
        finally:
            if hasattr(ad, "close"):
                ad.close()

        support = _supporting_triples(retrieved, gold)
        distractors = _distractor_triples(retrieved, gold)
        if not support:
            continue

        roll = rng.random()
        if roll < refusal_ratio and distractors:
            # Explicit "I don't know" refusal training case: evidence lacks supporting answer triples
            chosen_triples = distractors[: min(12, len(distractors))]
            rng.shuffle(chosen_triples)
            lines = verbalize_subgraph(chosen_triples)
            assistant_text = (
                "Reasoning:\n"
                f"1. Checked the retrieved triples for {q_entities[0]} against the question.\n"
                "2. None of the provided triples contain grounded evidence answering the question. Evidence insufficient -> abstain.\n"
                "Final Answer: I don't know"
            )
            example_type = "refusal"
        elif roll < refusal_ratio + noisy_ratio and distractors:
            # Noisy-context positive: mix supporting triples with distracting triples
            n_noise = min(len(distractors), max(4, len(support) * 3))
            chosen_triples = support[:6] + rng.sample(distractors, n_noise)
            rng.shuffle(chosen_triples)
            lines = verbalize_subgraph(chosen_triples)
            assistant_text = _format_positive_cot(support[:4], gold)
            example_type = "noisy_positive"
        else:
            # Clean CoT positive
            chosen_triples = support[:8] + distractors[:4]
            lines = verbalize_subgraph(chosen_triples)
            assistant_text = _format_positive_cot(support[:4], gold)
            example_type = "clean_positive"

        user_prompt = (
            f"Question: {question}\n\n"
            f"Knowledge Graph Evidence:\n" + "\n".join(lines)
        )
        examples.append({
            "qid": qid,
            "example_type": example_type,
            "messages": [
                {"role": "system", "content": SYSTEM_COT_SUMMARIZER},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_text},
            ],
        })

    return examples


def _format_positive_cot(support: Sequence[Triple], gold: Sequence[str]) -> str:
    steps = [f"{i}. {h} -> {r} -> {t}" for i, (h, r, t) in enumerate(support, 1)]
    steps.append(f"{len(steps) + 1}. Evidence sufficient -> answer")
    ans_str = "; ".join(dict.fromkeys(gold))
    return "Reasoning:\n" + "\n".join(steps) + f"\nFinal Answer: {ans_str}"


def save_sft_jsonl(examples: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return out
