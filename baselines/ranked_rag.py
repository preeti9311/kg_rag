"""Ranked 2-hop KG-RAG baseline (Notebook v2 & v3)."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adapters.base import KGAdapter, Triple
from eval.metrics import contains_answer
from utils.llm import LLMClient, pack_lines_to_budget

CVT_RE = re.compile(r"^[mg]\.[0-9a-z_]+$")
JUNK_PREFIXES = (
    "freebase.valuenotation",
    "common.topic.image",
    "common.topic.webpage",
    "common.topic.article",
    "common.topic.topic_equivalent_webpage",
    "common.topic.notable_for",
    "common.resource.annotations",
    "common.document",
    "common.topic.subject_of",
    "kg.object_profile",
)

SYSTEM_V2 = (
    "Answer using ONLY the knowledge-graph facts given (format: head | relation | tail). "
    "Reply with the answer entities only, separated by ';', with no sentences. "
    "If the facts do not contain the answer, reply exactly: I don't know"
)

SYSTEM_V3 = """You are a knowledge-graph question answering system.

Answer the question using ONLY the provided knowledge-graph facts.
Do not use your pretrained knowledge or invent information.

Follow these rules:

1. Understand exactly what the question asks for:
   identify the requested entity, property, relationship, category,
   date, location, number, or other answer type.

2. Select only facts relevant to answering that specific question.
   Do not confuse related entities or unrelated facts about the
   same subject.

3. Answer using the values explicitly supported by the relevant facts.
   Do not return the question subject unless it is itself the answer.

4. If multiple answers are requested, return all distinct answers
   supported by the evidence. Do not repeat answers.

5. Prefer readable entity names over opaque knowledge-graph IDs
   when readable names are present in the evidence.
   Never guess the meaning of an opaque ID.

6. If the evidence does not support an answer, reply exactly:
   I don't know

OUTPUT FORMAT:
Return answer entities or values only.
Separate multiple answers using semicolons.
Do not provide explanations, reasoning, or complete sentences."""


class SentenceTransformerRelationScorer:
    """Cached cosine similarity scorer between question and verbalized KG relations."""

    def __init__(self, model_name: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._rel_cache: Dict[str, np.ndarray] = {}

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)

    def score_relations(self, question: str, relations: Sequence[str]) -> Dict[str, float]:
        self._ensure_model()
        rels = list(set(relations))
        if not rels:
            return {}
        qv = self._model.encode([question], normalize_embeddings=True)[0]
        missing = [r for r in rels if r not in self._rel_cache]
        if missing:
            texts = [r.replace("_", " ").replace(".", " ") for r in missing]
            embs = self._model.encode(texts, normalize_embeddings=True, batch_size=256)
            for r, e in zip(missing, embs):
                self._rel_cache[r] = e
        return {r: float(self._rel_cache[r] @ qv) for r in rels}


def lexical_relation_scorer(question: str, relations: Sequence[str]) -> Dict[str, float]:
    """Deterministic token-overlap fallback scorer for offline CPU unit tests."""
    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    out: Dict[str, float] = {}
    for r in set(relations):
        r_tokens = set(re.findall(r"[a-z0-9]+", r.replace("_", " ").replace(".", " ").lower()))
        if not q_tokens or not r_tokens:
            out[r] = 0.0
        else:
            out[r] = len(q_tokens & r_tokens) / (len(q_tokens) ** 0.5 * len(r_tokens) ** 0.5)
    return out


def _other_end(triple: Triple, entity: str) -> str:
    return triple[2] if triple[0] == entity else triple[0]


def retrieve_ranked_triples(
    adapter: KGAdapter,
    question: str,
    seed_entities: Sequence[str],
    rel_scorer: Callable[[str, Sequence[str]], Dict[str, float]],
    n_expand: int = 12,
    max_nb: int = 400,
    cvt_expand_top: int = 40,
) -> List[Tuple[float, Triple]]:
    """Rank 1-hop and 2-hop triples by Sim(Q, r) with CVT-aware expansion (Notebook Cell 41)."""
    def keep(t: Triple) -> bool:
        return not t[1].startswith(JUNK_PREFIXES)

    hop1: Dict[Triple, str] = {}
    for s in seed_entities:
        for t in adapter.neighbors(s):
            if keep(t):
                hop1[t] = s

    scored: List[Tuple[float, Triple]] = []
    if not hop1:
        return scored

    sc1 = rel_scorer(question, [t[1] for t in hop1])
    h1_sorted = sorted(hop1, key=lambda t: -sc1.get(t[1], 0.0))
    scored.extend((sc1.get(t[1], 0.0), t) for t in h1_sorted)

    exp: Dict[str, float] = {}
    for t in h1_sorted[:n_expand]:
        o = _other_end(t, hop1[t])
        exp[o] = max(exp.get(o, 0.0), sc1.get(t[1], 0.0))
    for t in h1_sorted[:cvt_expand_top]:
        o = _other_end(t, hop1[t])
        if CVT_RE.match(o):
            exp[o] = max(exp.get(o, 0.0), sc1.get(t[1], 0.0))

    seen = set(hop1)
    hop2: List[Tuple[float, Triple]] = []
    for e, parent_score in exp.items():
        for t in adapter.neighbors(e)[:max_nb]:
            if t not in seen and keep(t):
                seen.add(t)
                hop2.append((parent_score, t))

    if hop2:
        sc2 = rel_scorer(question, [t[1] for _, t in hop2])
        scored.extend((0.5 * (ps + sc2.get(t[1], 0.0)), t) for ps, t in hop2)

    scored.sort(key=lambda x: -x[0])
    return scored


class RankedKGRAGBaseline:
    """Port of Notebook kg_rag_v2 / kg_rag_v3_prompt."""

    def __init__(
        self,
        llm: LLMClient,
        rel_scorer: Optional[Callable[[str, Sequence[str]], Dict[str, float]]] = None,
        prompt_version: str = "v3",
        budget: int = 3000,
        max_new_tokens: int = 64,
        n_expand: int = 12,
        max_nb: int = 400,
    ):
        self.llm = llm
        self.rel_scorer = rel_scorer or SentenceTransformerRelationScorer().score_relations
        self.prompt_version = prompt_version
        self.system_prompt = SYSTEM_V3 if prompt_version == "v3" else SYSTEM_V2
        self.budget = budget
        self.max_new_tokens = max_new_tokens
        self.n_expand = n_expand
        self.max_nb = max_nb

    def run_question(
        self,
        qid: str,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        scored = retrieve_ranked_triples(
            adapter=adapter,
            question=question,
            seed_entities=seed_entities,
            rel_scorer=self.rel_scorer,
            n_expand=self.n_expand,
            max_nb=self.max_nb,
        )
        lines = [f"{h} | {r} | {t}" for _, (h, r, t) in scored]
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
                "budget": self.budget,
                "n_candidates": len(scored),
                "ctx_triples": 0,
                "ctx_tokens": 0,
                "input_tokens": 0,
                "peak_gpu_gb": 0.0,
                "latency_seconds": 0.0,
                "answer": "I don't know",
                "gold_in_context": gold_in_ctx,
            }

        header = "Knowledge Graph Facts:" if self.prompt_version == "v3" else "Facts:"
        gen = self.llm.generate(
            system_prompt=self.system_prompt,
            user_prompt=f"Question: {question}\n\n{header}\n{ctx}\n\nAnswer:",
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        return {
            "qid": qid,
            "question": question,
            "entities": list(seed_entities),
            "budget": self.budget,
            "n_candidates": len(scored),
            "ctx_triples": len(kept_lines),
            "ctx_tokens": ctx_tokens,
            "input_tokens": gen.input_tokens,
            "peak_gpu_gb": gen.peak_gpu_memory_gb,
            "latency_seconds": gen.latency_seconds,
            "answer": gen.text,
            "gold_in_context": gold_in_ctx,
        }
