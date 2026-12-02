"""Module 2 orchestrator: Iterative 1-hop/2-hop expansion + confidence scoring + dynamic pruning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from adapters.base import KGAdapter, Triple
from baselines.ranked_rag import CVT_RE, JUNK_PREFIXES, SentenceTransformerRelationScorer
from utils.llm import LLMClient

from .confidence_scoring import ScoredEdge, merge_duplicate_relations, score_edges


@dataclass
class ExpansionResult:
    kept_edges: List[ScoredEdge]
    pruned_edges: List[ScoredEdge]
    clean_triples: List[Triple]
    n_candidates_raw: int = 0
    n_candidates_merged: int = 0
    hop1_kept: int = 0
    hop2_kept: int = 0
    frontier_entities: List[str] = field(default_factory=list)


class ConfidenceAwareExpander:
    """Module 2: Confidence-Aware Multi-Hop Expansion with Dynamic Threshold Pruning."""

    def __init__(
        self,
        rel_scorer: Optional[Callable[[str, Sequence[str]], Dict[str, float]]] = None,
        llm: Optional[LLMClient] = None,
        hops: int = 2,
        m_preselect: int = 20,
        k_max: int = 50,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
        threshold: float = 0.5,
        use_llm_eval: bool = True,
        use_centrality: bool = True,
        merge_duplicates: bool = True,
        max_neighbors_per_node: int = 400,
        min_fallback_edges: int = 5,
    ):
        self.rel_scorer = rel_scorer or SentenceTransformerRelationScorer().score_relations
        self.llm = llm
        self.hops = hops
        self.m_preselect = m_preselect
        self.k_max = k_max
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold
        self.use_llm_eval = use_llm_eval
        self.use_centrality = use_centrality
        self.merge_duplicates = merge_duplicates
        self.max_neighbors_per_node = max_neighbors_per_node
        self.min_fallback_edges = min_fallback_edges

    def expand(
        self,
        question: str,
        seed_entities: Sequence[str],
        adapter: KGAdapter,
    ) -> ExpansionResult:
        if not seed_entities:
            return ExpansionResult(kept_edges=[], pruned_edges=[], clean_triples=[])

        llm_cache: Dict[str, float] = {}
        deg_cache: Dict[str, int] = {}

        # -------- Hop 1 --------
        raw_hop1: List[Triple] = []
        for s in seed_entities:
            for t in adapter.neighbors(s):
                if not t[1].startswith(JUNK_PREFIXES):
                    raw_hop1.append(t)

        hop1_triples = (
            merge_duplicate_relations(raw_hop1)
            if self.merge_duplicates
            else list(dict.fromkeys(raw_hop1))
        )
        scored_hop1 = score_edges(
            question=question,
            edges_with_hops=[(1, t) for t in hop1_triples],
            seed_entities=seed_entities,
            adapter=adapter,
            rel_scorer=self.rel_scorer,
            llm=self.llm,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            use_llm_eval=self.use_llm_eval,
            use_centrality=self.use_centrality,
            llm_preselect_m=self.m_preselect,
            llm_cache=llm_cache,
            deg_cache=deg_cache,
        )

        kept_h1 = [e for e in scored_hop1 if e.total_score >= self.threshold]
        # Always expand through top CVT bridges + high-confidence hop-1 entities
        seed_set = set(seed_entities)
        frontier: List[str] = []
        seen_frontier: Set[str] = set(seed_set)

        expansion_candidates = kept_h1 if kept_h1 else scored_hop1[: self.min_fallback_edges]
        for edge in expansion_candidates[: self.m_preselect]:
            h, _, t = edge.triple
            for node in (h, t):
                if node not in seen_frontier:
                    seen_frontier.add(node)
                    frontier.append(node)
        # Ensure top CVT nodes from hop-1 are always expanded
        for edge in scored_hop1[:40]:
            h, _, t = edge.triple
            for node in (h, t):
                if CVT_RE.match(node) and node not in seen_frontier:
                    seen_frontier.add(node)
                    frontier.append(node)

        # -------- Hop 2 --------
        raw_hop2: List[Triple] = []
        hop1_set = set(raw_hop1)
        if self.hops >= 2 and frontier:
            for ent in frontier:
                for t in adapter.neighbors(ent)[: self.max_neighbors_per_node]:
                    if t not in hop1_set and not t[1].startswith(JUNK_PREFIXES):
                        raw_hop2.append(t)

        hop2_triples = (
            merge_duplicate_relations(raw_hop2)
            if self.merge_duplicates
            else list(dict.fromkeys(raw_hop2))
        )
        # Avoid re-scoring exact hop-1 merged triples
        hop1_merged_set = set(hop1_triples)
        hop2_triples = [t for t in hop2_triples if t not in hop1_merged_set]

        scored_hop2 = score_edges(
            question=question,
            edges_with_hops=[(2, t) for t in hop2_triples],
            seed_entities=frontier or list(seed_entities),
            adapter=adapter,
            rel_scorer=self.rel_scorer,
            llm=self.llm,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            use_llm_eval=self.use_llm_eval,
            use_centrality=self.use_centrality,
            llm_preselect_m=self.m_preselect,
            llm_cache=llm_cache,
            deg_cache=deg_cache,
        )

        # Combine and apply dynamic threshold pruning
        all_scored = sorted(scored_hop1 + scored_hop2, key=lambda e: -e.total_score)
        kept = [e for e in all_scored if e.total_score >= self.threshold][: self.k_max]
        if not kept and all_scored and self.min_fallback_edges > 0:
            kept = all_scored[: self.min_fallback_edges]

        kept_set = {e.triple for e in kept}
        pruned = [e for e in all_scored if e.triple not in kept_set]
        for e in kept:
            e.kept = True
        for e in pruned:
            e.kept = False

        return ExpansionResult(
            kept_edges=kept,
            pruned_edges=pruned,
            clean_triples=[e.triple for e in kept],
            n_candidates_raw=len(raw_hop1) + len(raw_hop2),
            n_candidates_merged=len(hop1_triples) + len(hop2_triples),
            hop1_kept=sum(1 for e in kept if e.hop == 1),
            hop2_kept=sum(1 for e in kept if e.hop == 2),
            frontier_entities=frontier,
        )
