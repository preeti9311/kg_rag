"""Failure categorization and cross-system comparison utilities."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List

from .metrics import _parse_bool

CVT_ID_RE = re.compile(r"\b[mg]\.[0-9a-z_]{4,}\b")


def categorize_qa_error(row: Dict[str, Any]) -> str:
    """Assign fine-grained error category aligned with Notebook Cell 57 + KG-RAG failure modes."""
    if row.get("M") == 1 or row.get("category") == "Missed":
        if row.get("el_correct") is False:
            return "Entity linking failure (missed)"
        return "Missed / Abstained"

    if row.get("H") == 1 or row.get("category") == "Hallucination":
        ans = str(row.get("answer", ""))
        if CVT_ID_RE.search(ans):
            return "CVT / opaque ID leakage"
        if row.get("el_correct") is False:
            return "Entity linking failure"
        has_gold_ctx = _parse_bool(row.get("gold_in_context", False))
        if has_gold_ctx:
            return "Reasoning / Grounding hallucination"
        return "Retrieval-related hallucination"

    if row.get("A") == 1 and not bool(row.get("strict_all", False)):
        return "Incomplete / Partial answer"

    if row.get("A") == 1:
        return "Correct answer"

    return "Other"


def summarize_errors(scored_rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(scored_rows)
    counts: Counter = Counter()
    for r in rows:
        counts[categorize_qa_error(r)] += 1
    n = max(len(rows), 1)
    return {
        "total": len(rows),
        "counts": dict(counts),
        "percentages": {k: round(v / n * 100.0, 2) for k, v in counts.items()},
    }


def build_comparison_table(summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize summary dicts from multiple systems into report-ready percentage rows."""
    table = []
    for s in summaries:
        table.append({
            "exp_id": s.get("exp_id", ""),
            "method": s.get("method", s.get("Version", "")),
            "dataset": s.get("dataset", ""),
            "split": s.get("split", ""),
            "N": s.get("N", 0),
            "A_pct": round(float(s.get("A", 0.0)) * 100.0, 2),
            "H_pct": round(float(s.get("H", 0.0)) * 100.0, 2),
            "M_pct": round(float(s.get("M", 0.0)) * 100.0, 2),
            "T_pct": round(float(s.get("T", 0.0)) * 100.0, 2),
            "strict_all_pct": round(float(s.get("strict_all", 0.0)) * 100.0, 2),
            "mean_f1_pct": round(float(s.get("mean_f1", 0.0)) * 100.0, 2),
            "mean_latency_s": s.get("mean_latency_s", None),
            "max_peak_gpu_gb": s.get("max_peak_gpu_gb", None),
        })
    return table
