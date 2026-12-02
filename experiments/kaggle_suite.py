"""Turnkey Kaggle experiment suite for WebQSP, Head2Tail, CRAG, SFT training, and ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from adapters.freebase import FreebaseAdapter
from baselines.ranked_rag import SentenceTransformerRelationScorer, retrieve_ranked_triples
from eval.metrics import evaluate_entity_linking
from expand.tuner import tune_module2_hyperparams
from linker.dense_index import ContrieverEncoder
from linker.hybrid_linker import HybridEntityLinker
from sft.data_builder import build_cot_sft_examples, save_sft_jsonl
from sft.trainer import QLoRATrainConfig, train_qlora_cot_summarizer
from utils.paths import CHECKPOINTS, DATASETS, GENERATED, REPO_ROOT, RESULTS, default_webqsp_db

from .registry import ExperimentRegistry, get_preset_config
from .runner import run_experiment


def ensure_webqsp_db() -> Path:
    """Build webqsp.db from rmanluo/RoG-webqsp only if not already present."""
    db_path = Path(default_webqsp_db())
    if db_path.exists():
        return db_path
    from datasets import load_dataset
    from adapters.webqsp_store import build_edge_store, hf_rows

    ds = load_dataset("rmanluo/RoG-webqsp")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    build_edge_store(hf_rows(ds), str(db_path))
    return db_path


def evaluate_module1_linker_webqsp(
    llm,
    split: str = "val",
    limit: Optional[int] = None,
    use_contriever: bool = True,
) -> dict:
    """Evaluate Module 1 Hybrid Entity Linker Top-1 and Recall@K on WebQSP."""
    db_path = str(ensure_webqsp_db())
    ad = FreebaseAdapter(db_path)
    qids = ad.question_ids(split=split)
    if limit is not None:
        qids = qids[:limit]

    encoder = ContrieverEncoder("facebook/contriever") if use_contriever else None
    linker = HybridEntityLinker(llm=llm, dense_encoder=encoder, top_k=10, threshold=0.7)

    records = []
    for qid in qids:
        ad.set_question(qid)
        q = ad.question(qid)
        res = linker.link(q["question"], ad)
        records.append({
            "qid": qid,
            "question": q["question"],
            "gold": q["q_entity"],
            "predicted": res.selected_entities[0] if res.selected_entities else None,
            "candidates": [c.entity_id for c in res.candidates],
        })
    ad.close()

    metrics = evaluate_entity_linking(records)
    out = Path(RESULTS) / f"module1_el_{split}.json"
    out.write_text(json.dumps({"metrics": metrics, "records": records}, indent=2), encoding="utf-8")
    return metrics


def run_module2_tuning_webqsp(llm, val_limit: int = 50) -> dict:
    db_path = str(ensure_webqsp_db())
    ad = FreebaseAdapter(db_path)
    qids = ad.question_ids(split="val")[:val_limit]
    val_items = [{"qid": qid, **ad.question(qid)} for qid in qids]
    ad.close()

    rel_scorer = SentenceTransformerRelationScorer().score_relations
    res = tune_module2_hyperparams(
        val_items=val_items,
        adapter_factory=lambda qid: FreebaseAdapter(db_path, qid=qid),
        rel_scorer=rel_scorer,
        llm=llm,
    )
    out = Path(RESULTS) / "module2_tuning_val.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def prepare_and_train_module3_sft(
    max_train_examples: int = 1200,
    max_steps: int = 150,
) -> dict:
    db_path = str(ensure_webqsp_db())
    ad = FreebaseAdapter(db_path)
    qids = ad.question_ids(split="train")
    train_items = [{"qid": qid, **ad.question(qid)} for qid in qids]
    ad.close()

    rel_scorer = SentenceTransformerRelationScorer().score_relations

    def retrieve_for_sft(question, seeds, adapter):
        scored = retrieve_ranked_triples(adapter, question, seeds, rel_scorer=rel_scorer)
        return [t for _, t in scored[:40]]

    examples = build_cot_sft_examples(
        train_items=train_items,
        adapter_factory=lambda qid: FreebaseAdapter(db_path, qid=qid),
        retriever_fn=retrieve_for_sft,
        max_examples=max_train_examples,
        seed=42,
    )
    jsonl_path = save_sft_jsonl(examples, Path(GENERATED) / "webqsp_cot_sft_train.jsonl")
    train_cfg = QLoRATrainConfig(
        train_jsonl=str(jsonl_path),
        output_dir=str(Path(CHECKPOINTS) / "llama31_8b_cot_qlora"),
        max_steps=max_steps,
    )
    return train_qlora_cot_summarizer(train_cfg)


def run_benchmark_matrix(
    llm,
    presets: Sequence[str] = (
        "naive_1hop",
        "naive_2hop",
        "ranked_v3",
        "tool_calling",
        "kerag",
        "tog",
        "baseline_plus_m1",
        "baseline_plus_m2",
        "baseline_plus_m3",
        "m1_plus_m2",
        "m2_plus_m3",
        "full_kgrag",
        "ablate_m1_no_ont",
        "ablate_m2_no_llm_eval",
        "ablate_m2_no_centrality",
    ),
    dataset: str = "webqsp",
    split: str = "test",
    limit: Optional[int] = None,
    lora_adapter_path: Optional[str] = None,
) -> list:
    base_yaml = REPO_ROOT / "configs" / "base.yaml"
    rel_scorer = SentenceTransformerRelationScorer().score_relations
    dense_encoder = ContrieverEncoder("facebook/contriever")
    reg = ExperimentRegistry()
    results = []
    for preset in presets:
        cfg = get_preset_config(
            preset,
            base_yaml=base_yaml if base_yaml.exists() else None,
            dataset=dataset,
            split=split,
            limit=limit,
        )
        if lora_adapter_path:
            cfg.modules.sft_adapter_path = lora_adapter_path
        out = run_experiment(
            cfg=cfg,
            llm=llm,
            rel_scorer=rel_scorer,
            dense_encoder=dense_encoder,
            registry=reg,
            resume=True,
        )
        results.append({"preset": preset, **out["summary"]})
    return results
