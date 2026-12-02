"""Module 1: Hybrid Entity Linker package."""

from .dense_index import BaseDenseEncoder, CharNgramHashEncoder, ContrieverEncoder, DenseAliasIndex
from .hybrid_linker import HybridEntityLinker, LinkResult
from .mention_extractor import (
    DEFAULT_ALIAS_TO_CANONICAL,
    MentionExtraction,
    extract_mentions_with_llm,
    infer_heuristic_types,
    lexical_idf_candidates,
)
from .reranker import RankedCandidate, compute_ontology_compatibility, rerank_candidates

__all__ = [
    "BaseDenseEncoder",
    "CharNgramHashEncoder",
    "ContrieverEncoder",
    "DEFAULT_ALIAS_TO_CANONICAL",
    "DenseAliasIndex",
    "HybridEntityLinker",
    "LinkResult",
    "MentionExtraction",
    "RankedCandidate",
    "compute_ontology_compatibility",
    "extract_mentions_with_llm",
    "infer_heuristic_types",
    "lexical_idf_candidates",
    "rerank_candidates",
]
