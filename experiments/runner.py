"""Config-driven experiment runner with checkpoint/resume and registry integration."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from adapters.base import KGAdapter
from adapters.crag import CRAGAdapter, load_crag_questions
from adapters.dbpedia import DBpediaAdapter, load_head2tail_questions
from adapters.freebase import FreebaseAdapter
from eval.error_analysis import summarize_errors
from eval.metrics import evaluate_qa_predictions, save_evaluation_outputs
from utils.config import ExperimentConfig
from utils.llm import HuggingFaceLLMClient, LLMClient
from utils.paths import REPO_ROOT, RESULTS, default_webqsp_db
from utils.seed import set_seed

from .pipeline import TrustworthyKGRAGPipeline
from .registry import ExperimentRegistry, get_preset_config


def run_experiment(
    cfg: ExperimentConfig,
    llm: LLMClient,
    items: Optional[List[Dict[str, Any]]] = None,
    adapter_factory: Optional[Callable[[Dict[str, Any]], KGAdapter]] = None,
    rel_scorer=None,
    dense_encoder=None,
    out_dir: Optional[str | Path] = None,
    registry: Optional[ExperimentRegistry] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Execute one full experiment with per-question checkpointing, evaluation, and registry export."""
    set_seed(cfg.seed)
    exp_dir = Path(out_dir or Path(RESULTS) / cfg.exp_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / f"{cfg.exp_id}_checkpoint.csv"

    if items is None or adapter_factory is None:
        items, adapter_factory = _load_dataset_items(cfg)

    if cfg.limit is not None:
        items = items[: cfg.limit]

    completed: Dict[str, Dict[str, Any]] = {}
    if resume and ckpt_path.exists():
        prev_df = pd.read_csv(ckpt_path)
        for row in prev_df.to_dict(orient="records"):
            completed[str(row["qid"])] = row

    pipeline = TrustworthyKGRAGPipeline(
        cfg=cfg,
        llm=llm,
        rel_scorer=rel_scorer,
        dense_encoder=dense_encoder,
    )

    t0 = time.time()
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for item in items:
        qid = str(item["qid"])
        if qid in completed:
            records.append(completed[qid])
            continue

        ad = adapter_factory(item)
        try:
            res = pipeline.run_question(
                qid=qid,
                question=item["question"],
                oracle_entities=item["q_entity"],
                adapter=ad,
                gold_answers=item["answer"],
                candidate_pool=item.get("candidate_pool"),
            )
            res["gold_answers"] = json.dumps(item["answer"])
            if "stratum" in item:
                res["stratum"] = item["stratum"]
            records.append(res)
            pd.DataFrame([res]).to_csv(
                ckpt_path,
                mode="a",
                index=False,
                header=not ckpt_path.exists(),
            )
        except Exception as exc:
            errors.append({"qid": qid, "question": item["question"], "error": repr(exc)})
        finally:
            if hasattr(ad, "close"):
                ad.close()
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    runtime = time.time() - t0
    scored_rows, summary = evaluate_qa_predictions(records)
    summary["errors_count"] = len(errors)
    summary["error_breakdown"] = summarize_errors(scored_rows)

    csv_path, json_path = save_evaluation_outputs(scored_rows, summary, exp_dir, cfg.exp_id)
    if errors:
        pd.DataFrame(errors).to_csv(exp_dir / f"{cfg.exp_id}_errors.csv", index=False)

    reg = registry or ExperimentRegistry(Path(RESULTS) / "registry.json")
    reg.register(
        cfg=cfg,
        summary_metrics=summary,
        prediction_file=str(csv_path),
        runtime_seconds=runtime,
        checkpoint_info=str(ckpt_path),
    )
    return {"summary": summary, "predictions_csv": str(csv_path), "metrics_json": str(json_path)}


def _load_dataset_items(cfg: ExperimentConfig):
    if cfg.dataset == "webqsp":
        db_path = default_webqsp_db()
        if not Path(db_path).exists():
            raise FileNotFoundError(f"WebQSP database not found at {db_path}")
        ad = FreebaseAdapter(db_path)
        qids = ad.question_ids(split=cfg.split)
        items = []
        for qid in qids:
            q = ad.question(qid)
            items.append({
                "qid": qid,
                "question": q["question"],
                "answer": q["answer"],
                "q_entity": q["q_entity"],
                "split": q["split"],
            })
        ad.close()

        def make_fb(item):
            return FreebaseAdapter(db_path, qid=item["qid"])

        return items, make_fb

    if cfg.dataset == "head2tail":
        data_path = REPO_ROOT / "data" / "datasets" / f"head2tail_{cfg.split}.json"
        items = load_head2tail_questions(data_path)

        def make_dbp(item):
            return DBpediaAdapter(seed_triples=item.get("triples"), offline_only=not bool(item.get("triples")))

        return items, make_dbp

    if cfg.dataset == "crag":
        data_path = REPO_ROOT / "data" / "datasets" / f"crag_{cfg.split}.json"
        items = load_crag_questions(data_path)

        def make_crag(item):
            return CRAGAdapter(triples=item.get("triples"), domain=item.get("domain", ""))

        return items, make_crag

    raise ValueError(f"Unsupported dataset: {cfg.dataset}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run a KG-RAG experiment preset.")
    parser.add_argument("--preset", required=True, help="Preset name from experiments.registry.PRESET_OVERRIDES")
    parser.add_argument("--dataset", default="webqsp", choices=["webqsp", "head2tail", "crag"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    base_yaml = REPO_ROOT / "configs" / "base.yaml"
    cfg = get_preset_config(
        args.preset,
        base_yaml=base_yaml if base_yaml.exists() else None,
        dataset=args.dataset,
        split=args.split,
        exp_id=args.exp_id,
        limit=args.limit,
    )
    if args.lora_path:
        cfg.modules.sft_adapter_path = args.lora_path

    llm = HuggingFaceLLMClient.from_pretrained(
        model_name=cfg.model.name,
        load_in_4bit=cfg.model.load_in_4bit,
        lora_adapter_path=cfg.modules.sft_adapter_path,
    )
    out = run_experiment(cfg=cfg, llm=llm, resume=not args.no_resume)
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
