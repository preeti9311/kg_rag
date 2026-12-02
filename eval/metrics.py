"""Standardized KG-RAG & Entity Linking evaluation metrics.

Implements Proposal Section 7.2 metrics:
- Accuracy (A): Any-gold match among non-abstained predictions
- Hallucination Rate (H): Non-abstained predictions with zero gold match
- Miss Rate (M): Abstained / empty predictions
- Truthfulness Score (T): T = 1*A + 0*M - 1*H = A - H
Strictly enforces mutual exclusivity: A + H + M == 1.0.
"""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ABSTENTION_PATTERN = re.compile(
    r"(i don'?t know|i do not know|cannot determine|can'?t determine|"
    r"not enough information|insufficient information|unable to answer|"
    r"no information provided|\bunknown\b)",
    re.IGNORECASE,
)


def normalize_answer(text: Any) -> str:
    """Lowercase, strip punctuation, remove English articles, collapse whitespace."""
    if text is None:
        return ""
    s = str(text).lower().replace("’", "'").strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def normalize_entity(text: Any) -> str:
    """Alphanumeric lowercase normalization used for entity linking evaluation."""
    if text is None:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def parse_list_field(value: Any) -> List[str]:
    """Safely parse JSON or Python-literal list fields from CSV/SQLite."""
    if isinstance(value, list):
        return [str(x) for x in value]
    if value is None:
        return []
    if isinstance(value, float) and str(value) == "nan":
        return []
    raw = str(value).strip()
    if not raw or raw.lower() == "nan":
        return []
    try:
        parsed = json.loads(raw)
        return [str(x) for x in parsed] if isinstance(parsed, list) else [str(parsed)]
    except Exception:
        try:
            parsed = ast.literal_eval(raw)
            return [str(x) for x in parsed] if isinstance(parsed, list) else [str(parsed)]
        except Exception:
            return [raw]


def is_abstention(answer: Any) -> bool:
    """Return True if the prediction is empty or expresses explicit abstention."""
    if answer is None:
        return True
    s = str(answer).strip()
    if not s or not normalize_answer(s):
        return True
    return bool(ABSTENTION_PATTERN.search(s.replace("’", "'")))


def contains_answer(prediction: Any, gold: Any) -> bool:
    """Word-boundary phrase match on normalized prediction and gold answer."""
    p = normalize_answer(prediction)
    g = normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    return re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", p) is not None


def exact_match(prediction: Any, gold_list: Sequence[str]) -> bool:
    p = normalize_answer(prediction)
    return bool(p) and any(p == normalize_answer(g) for g in gold_list)


def set_f1(prediction: Any, gold_list: Sequence[str]) -> float:
    """Compute set-level F1 over semicolon-separated predicted items vs gold answers."""
    if is_abstention(prediction):
        return 0.0
    first_line = str(prediction).split("\n")[0]
    pred_items = {normalize_answer(p) for p in first_line.split(";")} - {""}
    gold_items = {normalize_answer(g) for g in gold_list} - {""}
    if not pred_items or not gold_items:
        return 0.0
    tp = len(pred_items & gold_items)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_items)
    recall = tp / len(gold_items)
    return 2.0 * precision * recall / (precision + recall)


def score_qa_row(prediction: Any, gold_answers: Sequence[str]) -> Dict[str, Any]:
    """Classify one prediction into mutually exclusive {Correct, Hallucination, Missed}."""
    gold = [str(g) for g in gold_answers if str(g).strip()]
    if is_abstention(prediction):
        return {
            "category": "Missed",
            "A": 0,
            "H": 0,
            "M": 1,
            "strict_all": False,
            "exact_match": False,
            "f1": 0.0,
            "matched_gold": [],
            "unmatched_gold": gold,
        }

    matched = [g for g in gold if contains_answer(prediction, g)]
    unmatched = [g for g in gold if g not in matched]
    if matched:
        return {
            "category": "Correct",
            "A": 1,
            "H": 0,
            "M": 0,
            "strict_all": len(matched) == len(gold) and len(gold) > 0,
            "exact_match": exact_match(prediction, gold),
            "f1": set_f1(prediction, gold),
            "matched_gold": matched,
            "unmatched_gold": unmatched,
        }
    return {
        "category": "Hallucination",
        "A": 0,
        "H": 1,
        "M": 0,
        "strict_all": False,
        "exact_match": False,
        "f1": 0.0,
        "matched_gold": [],
        "unmatched_gold": gold,
    }


def evaluate_qa_predictions(records: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score an iterable of prediction dicts and return (scored_rows, summary_metrics)."""
    scored_rows: List[Dict[str, Any]] = []
    for raw in records:
        row = dict(raw)
        gold = parse_list_field(row.get("gold_answers", row.get("answers", [])))
        pred = row.get("answer", "")
        s = score_qa_row(pred, gold)
        row.update(s)
        scored_rows.append(row)

    n = len(scored_rows)
    if n == 0:
        return [], {
            "N": 0,
            "A": 0.0,
            "H": 0.0,
            "M": 0.0,
            "T": 0.0,
            "strict_all": 0.0,
            "exact_match": 0.0,
            "mean_f1": 0.0,
        }

    acc = sum(r["A"] for r in scored_rows) / n
    hal = sum(r["H"] for r in scored_rows) / n
    mis = sum(r["M"] for r in scored_rows) / n
    strict = sum(1 for r in scored_rows if r["strict_all"]) / n
    em = sum(1 for r in scored_rows if r["exact_match"]) / n
    mean_f1 = sum(r["f1"] for r in scored_rows) / n

    ctx_flags = [
        _parse_bool(r["gold_in_context"])
        for r in scored_rows
        if r.get("gold_in_context") is not None and str(r.get("gold_in_context")).lower() != "nan"
    ]
    latencies = [float(r["latency_seconds"]) for r in scored_rows if r.get("latency_seconds") is not None]
    ctx_toks = [float(r["ctx_tokens"]) for r in scored_rows if r.get("ctx_tokens") is not None]
    peaks = [float(r["peak_gpu_gb"]) for r in scored_rows if r.get("peak_gpu_gb") is not None]

    summary: Dict[str, Any] = {
        "N": n,
        "A": round(acc, 6),
        "H": round(hal, 6),
        "M": round(mis, 6),
        "T": round(acc - hal, 6),
        "strict_all": round(strict, 6),
        "exact_match": round(em, 6),
        "mean_f1": round(mean_f1, 6),
    }
    if ctx_flags:
        summary["gold_in_context"] = round(sum(ctx_flags) / len(ctx_flags), 6)
    if ctx_toks:
        summary["mean_ctx_tokens"] = round(sum(ctx_toks) / len(ctx_toks), 2)
    if latencies:
        summary["mean_latency_s"] = round(sum(latencies) / len(latencies), 4)
    if peaks:
        summary["max_peak_gpu_gb"] = round(max(peaks), 3)
    return scored_rows, summary


def evaluate_entity_linking(
    records: Iterable[Dict[str, Any]],
    alias_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute Exact, Normalized, Alias-Normalized Top-1 and Candidate Recall@K."""
    alias_norm = {
        normalize_entity(k): normalize_entity(v)
        for k, v in (alias_map or {}).items()
    }

    def canon(name: str) -> str:
        n = normalize_entity(name)
        return alias_norm.get(n, n)

    rows = list(records)
    n = len(rows)
    if n == 0:
        return {"N": 0}

    exact_hits = norm_hits = alias_hits = cand_rec = alias_cand_rec = 0
    for r in rows:
        gold = parse_list_field(r.get("gold", r.get("q_entities", [])))
        cands = parse_list_field(r.get("candidates", []))
        pred = r.get("predicted")
        pred_str = "" if pred is None or str(pred).lower() == "nan" else str(pred)

        if pred_str and pred_str in gold:
            exact_hits += 1
        gold_n = {normalize_entity(g) for g in gold if normalize_entity(g)}
        gold_a = {canon(g) for g in gold if canon(g)}
        cand_n = {normalize_entity(c) for c in cands if normalize_entity(c)}
        cand_a = {canon(c) for c in cands if canon(c)}

        if pred_str and normalize_entity(pred_str) in gold_n:
            norm_hits += 1
        if pred_str and canon(pred_str) in gold_a:
            alias_hits += 1
        if gold_n & cand_n:
            cand_rec += 1
        if gold_a & cand_a:
            alias_cand_rec += 1

    return {
        "N": n,
        "exact_top1": round(exact_hits / n, 6),
        "normalized_top1": round(norm_hits / n, 6),
        "alias_top1": round(alias_hits / n, 6),
        "candidate_recall": round(cand_rec / n, 6),
        "alias_candidate_recall": round(alias_cand_rec / n, 6),
    }


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def save_evaluation_outputs(
    scored_rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
    out_dir: str | Path,
    prefix: str,
) -> Tuple[Path, Path]:
    """Write scored predictions CSV and summary metrics JSON."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{prefix}_predictions.csv"
    json_path = out / f"{prefix}_metrics.json"
    pd.DataFrame(scored_rows).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path, json_path
