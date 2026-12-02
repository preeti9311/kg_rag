"""Module 1 orchestrator: Hybrid Entity Linker (LLM extraction + FAISS dense retrieval + ontology rerank)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from adapters.base import KGAdapter
from utils.llm import LLMClient

from .dense_index import BaseDenseEncoder, CharNgramHashEncoder, DenseAliasIndex
from .mention_extractor import (
    MentionExtraction,
    extract_mentions_with_llm,
    infer_heuristic_types,
    lexical_idf_candidates,
)
from .reranker import RankedCandidate, rerank_candidates


@dataclass
class LinkResult:
    selected_entities: List[str]
    candidates: List[RankedCandidate] = field(default_factory=list)
    extraction: Optional[MentionExtraction] = None


class HybridEntityLinker:
    """Three-stage Hybrid Entity Linker (Module 1)."""

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        dense_encoder: Optional[BaseDenseEncoder] = None,
        top_k: int = 10,
        threshold: float = 0.7,
        use_llm_extraction: bool = True,
        use_dense_faiss: bool = True,
        use_ontology_rerank: bool = True,
        max_selected: int = 3,
    ):
        self.llm = llm
        self.dense_encoder = dense_encoder or CharNgramHashEncoder()
        self.top_k = top_k
        self.threshold = threshold
        self.use_llm_extraction = use_llm_extraction
        self.use_dense_faiss = use_dense_faiss
        self.use_ontology_rerank = use_ontology_rerank
        self.max_selected = max_selected
        self._global_index: Optional[DenseAliasIndex] = None

    def build_global_index(self, adapter: KGAdapter) -> None:
        idx = DenseAliasIndex(encoder=self.dense_encoder)
        idx.build(adapter.aliases())
        self._global_index = idx

    def link(
        self,
        question: str,
        adapter: KGAdapter,
        candidate_pool: Optional[Sequence[str]] = None,
    ) -> LinkResult:
        # Stage 1: LLM mention + type extraction
        if self.use_llm_extraction:
            extraction = extract_mentions_with_llm(question, llm=self.llm)
        else:
            htypes = infer_heuristic_types(question)
            extraction = MentionExtraction(
                mentions=[question],
                entity_types=htypes,
                expected_answer_type=htypes[0] if htypes else "",
            )

        pool = list(candidate_pool) if candidate_pool is not None else []
        if not pool and hasattr(adapter, "subgraph_entities"):
            try:
                pool = list(adapter.subgraph_entities())  # type: ignore[attr-defined]
            except Exception:
                pool = []

        # Lexical + train-alias candidate scores over pool (if pool available)
        lex_scores = (
            lexical_idf_candidates(question, pool, mentions=extraction.mentions, top_k=self.top_k * 2)
            if pool
            else {}
        )

        # Stage 2: Dense FAISS alias retrieval
        dense_scores: Dict[str, float] = {}
        if self.use_dense_faiss:
            queries = extraction.mentions or [question]
            if pool:
                local_idx = DenseAliasIndex(encoder=self.dense_encoder)
                local_idx.build((e, e) for e in pool)
                for eid, sc in local_idx.search(queries, top_k=self.top_k):
                    dense_scores[eid] = sc
            else:
                if self._global_index is None:
                    self.build_global_index(adapter)
                assert self._global_index is not None
                for eid, sc in self._global_index.search(queries, top_k=self.top_k):
                    dense_scores[eid] = sc

        merged_ids = list(dict.fromkeys([*lex_scores.keys(), *dense_scores.keys()]))
        if not merged_ids and pool:
            merged_ids = pool[: self.top_k]

        # Stage 3: Ontology-constrained re-ranking
        ranked = rerank_candidates(
            candidate_ids=merged_ids,
            adapter=adapter,
            dense_scores=dense_scores,
            lexical_scores=lex_scores,
            expected_types=extraction.entity_types,
            threshold=self.threshold,
            use_ontology=self.use_ontology_rerank,
        )

        selected = [c.entity_id for c in ranked if c.score >= self.threshold][: self.max_selected]
        if not selected and ranked:
            # Always keep top-1 fallback so downstream multi-hop expansion can still operate
            selected = [ranked[0].entity_id]

        return LinkResult(selected_entities=selected, candidates=ranked[: self.top_k], extraction=extraction)
