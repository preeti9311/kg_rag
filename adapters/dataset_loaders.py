"""Dataset preparation helpers for WebQSP, Head2Tail (DBpedia), and CRAG (Meta KDD Cup 2024)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from splits.make_splits import check_split, save as save_split, three_way
from utils.paths import DATASETS

from .crag import load_crag_questions
from .dbpedia import load_head2tail_questions


def prepare_crag_from_hf(
    hf_dataset_id: str = "Quivr/CRAG",
    out_dir: Path | str = DATASETS,
    seed: int = 42,
    kg_only: bool = True,
) -> Dict[str, Path]:
    """Download CRAG from Hugging Face, filter KG/API-answerable rows, and create 70/10/20 splits."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(hf_dataset_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_dump = out / "crag_raw.jsonl"

    split_key = "validation" if "validation" in ds else list(ds.keys())[0]
    with raw_dump.open("w", encoding="utf-8") as f:
        for row in ds[split_key]:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

    rows = load_crag_questions(raw_dump, kg_only=kg_only)
    return _write_stratified_splits(rows, prefix="crag", out_dir=out, seed=seed)


def prepare_head2tail_from_file(
    raw_path: str | Path,
    out_dir: Path | str = DATASETS,
    seed: int = 42,
) -> Dict[str, Path]:
    """Load Head2Tail file (from ysunbp/KERAG) and create stratified 70/10/20 splits."""
    rows = load_head2tail_questions(raw_path)
    return _write_stratified_splits(rows, prefix="head2tail", out_dir=Path(out_dir), seed=seed)


def _write_stratified_splits(
    rows: List[Dict[str, Any]],
    prefix: str,
    out_dir: Path,
    seed: int,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["qid"] for r in rows]
    strata = [r.get("stratum", "default") for r in rows]
    sp = three_way(ids, strata, seed=seed)
    check_split(sp, ids)

    split_json = out_dir / f"{prefix}_split.json"
    save_split(sp, str(split_json))

    by_id = {r["qid"]: r for r in rows}
    paths: Dict[str, Path] = {"split_json": split_json}
    for split_name in ("train", "val", "test"):
        p = out_dir / f"{prefix}_{split_name}.json"
        subset = [{**by_id[qid], "split": split_name} for qid in sp[split_name]]
        p.write_text(json.dumps(subset, indent=2, ensure_ascii=False), encoding="utf-8")
        paths[split_name] = p
    return paths
