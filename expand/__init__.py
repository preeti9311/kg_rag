"""Module 2: Confidence-Aware Multi-Hop Expansion package."""

from .confidence_scoring import (
    ScoredEdge,
    compute_centrality,
    llm_eval_entity,
    merge_duplicate_relations,
    score_edges,
)
from .expander import ConfidenceAwareExpander, ExpansionResult
from .tuner import tune_module2_hyperparams

__all__ = [
    "ConfidenceAwareExpander",
    "ExpansionResult",
    "ScoredEdge",
    "compute_centrality",
    "llm_eval_entity",
    "merge_duplicate_relations",
    "score_edges",
    "tune_module2_hyperparams",
]
