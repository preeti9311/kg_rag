"""Validation-split hyperparameter tuner for Module 2 weights (alpha, beta, gamma, tau)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

from adapters.base import KGAdapter
from eval.metrics import contains_answer

from .expander import ConfidenceAwareExpander


def tune_module2_hyperparams(
    val_items: Sequence[Dict[str, Any]],
    adapter_factory: Callable[[str], KGAdapter],
    rel_scorer: Callable[[str, Sequence[str]], Dict[str, float]],
    weight_grid: Sequence[Tuple[float, float, float]] = (
        (0.4, 0.3, 0.3),
        (0.5, 0.3, 0.2),
        (0.6, 0.2, 0.2),
        (0.5, 0.4, 0.1),
    ),
    tau_grid: Sequence[float] = (0.35, 0.45, 0.50, 0.60),
    llm=None,
) -> Dict[str, Any]:
    """Grid-search (alpha, beta, gamma, tau) on validation split maximizing recall - noise penalty."""
    best_cfg: Dict[str, Any] = {}
    best_obj = -1e9
    history: List[Dict[str, Any]] = []

    for alpha, beta, gamma in weight_grid:
        for tau in tau_grid:
            expander = ConfidenceAwareExpander(
                rel_scorer=rel_scorer,
                llm=llm,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                threshold=tau,
                use_llm_eval=(llm is not None),
            )
            hits = 0
            total_kept = 0
            for item in val_items:
                ad = adapter_factory(item["qid"])
                try:
                    res = expander.expand(item["question"], item["q_entity"], ad)
                finally:
                    if hasattr(ad, "close"):
                        ad.close()
                ctx = "\n".join(f"{h} | {r} | {t}" for h, r, t in res.clean_triples)
                if any(contains_answer(ctx, g) for g in item["answer"]):
                    hits += 1
                total_kept += len(res.clean_triples)

            n = max(len(val_items), 1)
            recall = hits / n
            avg_triples = total_kept / n
            # Balance evidence recall against subgraph compactness
            objective = recall - 0.002 * avg_triples
            record = {
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "tau": tau,
                "context_recall": round(recall, 4),
                "avg_kept_triples": round(avg_triples, 2),
                "objective": round(objective, 4),
            }
            history.append(record)
            if objective > best_obj:
                best_obj = objective
                best_cfg = record

    return {"best": best_cfg, "trials": history}
