"""Evaluation package exports."""

from .error_analysis import build_comparison_table, categorize_qa_error, summarize_errors
from .metrics import (
    contains_answer,
    evaluate_entity_linking,
    evaluate_qa_predictions,
    exact_match,
    is_abstention,
    normalize_answer,
    normalize_entity,
    parse_list_field,
    save_evaluation_outputs,
    score_qa_row,
    set_f1,
)

__all__ = [
    "build_comparison_table",
    "categorize_qa_error",
    "contains_answer",
    "evaluate_entity_linking",
    "evaluate_qa_predictions",
    "exact_match",
    "is_abstention",
    "normalize_answer",
    "normalize_entity",
    "parse_list_field",
    "save_evaluation_outputs",
    "score_qa_row",
    "set_f1",
    "summarize_errors",
]
