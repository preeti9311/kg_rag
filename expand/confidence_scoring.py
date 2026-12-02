"""Edge confidence scoring for Module 2: alpha*Sim(Q, r) + beta*LLM_Eval(Q, e2) + gamma*Centrality(e2)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from adapters.base import KGAdapter, Triple
from baselines.ranked_rag import CVT_RE
from utils.llm import LLMClient

SYSTEM_EDGE_RELEVANCE = (
    "Rate from 0 to 9 how relevant the target entity is for answering the question "
    "(0 = completely irrelevant, 9 = directly relevant). Reply with a SINGLE digit only."
)


@dataclass
class ScoredEdge:
    triple: Triple
    hop: int
    sim_score: float
    llm_score: float
    centrality_score: float
    total_score: float
    kept: bool = True


def merge_duplicate_relations(triples: Iterable[Triple]) -> List[Triple]:
    """Deduplicate exact triples and merge redundant parallel relations between the same (e1, e2)."""
    seen_exact = set()
    grouped: Dict[Tuple[str, str], List[str]] = {}
    for h, r, t in triples:
        triple = (h, r, t)
        if triple in seen_exact:
            continue
        seen_exact.add(triple)
        pair = (h, t)
        grouped.setdefault(pair, [])
        if r not in grouped[pair]:
            grouped[pair].append(r)

    merged: List[Triple] = []
    for (h, t), rels in grouped.items():
        if len(rels) == 1:
            merged.append((h, rels[0], t))
        else:
            # Merge parallel relations into one compact predicate string before scoring
            combined = " / ".join(rels[:3])
            merged.append((h, combined, t))
    return merged


def compute_centrality(degree: int) -> float:
    """Inverse log-degree centrality in (0, 1] to penalize noisy high-degree hubs."""
    d = max(0, int(degree))
    return 1.0 / (1.0 + math.log1p(d))


def llm_eval_entity(
    question: str,
    entity: str,
    relation: str,
    llm: Optional[LLMClient],
    cache: Optional[Dict[str, float]] = None,
) -> float:
    """Single-forward-pass digit-probability entity relevance score in [0, 1] (DEVIATIONS.md)."""
    if CVT_RE.match(entity):
        return 0.55  # Neutral bridge score for intermediate CVT nodes
    key = f"{entity}||{relation}"
    if cache is not None and key in cache:
        return cache[key]

    if llm is None:
        # Lightweight deterministic lexical fallback if LLM is disabled/mocked out
        q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
        e_toks = set(re.findall(r"[a-z0-9]+", f"{entity} {relation}".replace(".", " ").replace("_", " ").lower()))
        val = min(1.0, 0.35 + 0.65 * (len(q_toks & e_toks) / max(1, min(len(q_toks), 4))))
    else:
        prompt = (
            f"Question: {question}\n"
            f"Relation: {relation}\n"
            f"Candidate Entity: {entity}\n"
            "Relevance score (0-9):"
        )
        val = llm.score_digit_relevance(SYSTEM_EDGE_RELEVANCE, prompt)

    if cache is not None:
        cache[key] = val
    return val


def score_edges(
    question: str,
    edges_with_hops: Sequence[Tuple[int, Triple]],
    seed_entities: Sequence[str],
    adapter: KGAdapter,
    rel_scorer: Callable[[str, Sequence[str]], Dict[str, float]],
    llm: Optional[LLMClient] = None,
    alpha: float = 0.4,
    beta: float = 0.3,
    gamma: float = 0.3,
    use_llm_eval: bool = True,
    use_centrality: bool = True,
    llm_preselect_m: int = 20,
    llm_cache: Optional[Dict[str, float]] = None,
    deg_cache: Optional[Dict[str, int]] = None,
) -> List[ScoredEdge]:
    """Score candidate edges using Score(e1, r, e2) = alpha*Sim(Q, r) + beta*LLM_Eval(Q, e2) + gamma*Centrality(e2)."""
    if not edges_with_hops:
        return []

    rels = [r for _, (_, r, _) in edges_with_hops]
    sim_map = rel_scorer(question, rels)

    seed_set = set(seed_entities)

    def target_of(triple: Triple) -> str:
        h, _, t = triple
        if h in seed_set and t not in seed_set:
            return t
        if t in seed_set and h not in seed_set:
            return h
        return t

    # Pre-rank by Sim(Q, r) so expensive LLM_Eval is only run on top-M candidates per call
    with_sim = []
    for hop, triple in edges_with_hops:
        raw_sim = float(sim_map.get(triple[1], 0.0))
        sim_norm = max(0.0, min(1.0, raw_sim))
        with_sim.append((sim_norm, hop, triple))
    with_sim.sort(key=lambda x: -x[0])

    top_for_llm = with_sim[:llm_preselect_m] if llm_preselect_m > 0 else with_sim
    llm_allowed = {triple for _, _, triple in top_for_llm}

    deg_cache = deg_cache if deg_cache is not None else {}
    llm_cache = llm_cache if llm_cache is not None else {}

    scored: List[ScoredEdge] = []
    for sim_norm, hop, triple in with_sim:
        e2 = target_of(triple)
        if use_llm_eval and triple in llm_allowed:
            l_sc = llm_eval_entity(question, e2, triple[1], llm=llm, cache=llm_cache)
        else:
            l_sc = 0.5 if not use_llm_eval else 0.0

        if use_centrality and triple in llm_allowed:
            if e2 not in deg_cache:
                deg_cache[e2] = adapter.degree(e2)
            c_sc = compute_centrality(deg_cache[e2])
        else:
            c_sc = 0.5 if not use_centrality else 0.0

        # Normalize effective weights when sub-components are ablated
        w_a = alpha
        w_b = beta if use_llm_eval else 0.0
        w_g = gamma if use_centrality else 0.0
        w_sum = w_a + w_b + w_g
        if w_sum <= 0:
            total = sim_norm
        else:
            total = (w_a * sim_norm + w_b * l_sc + w_g * c_sc) / w_sum

        scored.append(
            ScoredEdge(
                triple=triple,
                hop=hop,
                sim_score=round(sim_norm, 4),
                llm_score=round(l_sc, 4),
                centrality_score=round(c_sc, 4),
                total_score=round(total, 4),
            )
        )

    scored.sort(key=lambda s: -s.total_score)
    return scored
