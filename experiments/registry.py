"""Master experiment registry and preset configurations."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from eval.error_analysis import build_comparison_table
from utils.config import ExperimentConfig, load_experiment_config
from utils.paths import RESULTS

PRESET_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "naive_1hop": {"method": "naive_1hop", "retrieval": {"hops": 1, "context_token_budget": 800}},
    "naive_2hop": {"method": "naive_2hop", "retrieval": {"hops": 2, "context_token_budget": 800}},
    "ranked_v3": {"method": "ranked_v3"},
    "tool_calling": {"method": "tool_calling"},
    "kerag": {"method": "kerag"},
    "tog": {"method": "tog"},
    "baseline_plus_m1": {
        "method": "modular",
        "modules": {"use_module1_linker": True, "use_module2_expand": False, "use_module3_cot_sft": False},
    },
    "baseline_plus_m2": {
        "method": "modular",
        "modules": {"use_module1_linker": False, "use_module2_expand": True, "use_module3_cot_sft": False},
    },
    "baseline_plus_m3": {
        "method": "modular",
        "modules": {"use_module1_linker": False, "use_module2_expand": False, "use_module3_cot_sft": True},
    },
    "m1_plus_m2": {
        "method": "modular",
        "modules": {"use_module1_linker": True, "use_module2_expand": True, "use_module3_cot_sft": False},
    },
    "m2_plus_m3": {
        "method": "modular",
        "modules": {"use_module1_linker": False, "use_module2_expand": True, "use_module3_cot_sft": True},
    },
    "full_kgrag": {
        "method": "modular",
        "modules": {"use_module1_linker": True, "use_module2_expand": True, "use_module3_cot_sft": True},
    },
    "ablate_m1_no_ont": {
        "method": "modular",
        "modules": {
            "use_module1_linker": True,
            "use_module2_expand": True,
            "use_module3_cot_sft": True,
            "m1_use_ontology_rerank": False,
        },
    },
    "ablate_m2_no_llm_eval": {
        "method": "modular",
        "modules": {
            "use_module1_linker": True,
            "use_module2_expand": True,
            "use_module3_cot_sft": True,
            "m2_use_llm_eval": False,
        },
    },
    "ablate_m2_no_centrality": {
        "method": "modular",
        "modules": {
            "use_module1_linker": True,
            "use_module2_expand": True,
            "use_module3_cot_sft": True,
            "m2_use_centrality": False,
        },
    },
}


def get_preset_config(
    preset_name: str,
    base_yaml: Optional[str | Path] = None,
    dataset: str = "webqsp",
    split: str = "val",
    exp_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> ExperimentConfig:
    if preset_name not in PRESET_OVERRIDES:
        raise KeyError(f"Unknown preset '{preset_name}'. Available: {sorted(PRESET_OVERRIDES)}")
    ov = dict(PRESET_OVERRIDES[preset_name])
    ov["exp_id"] = exp_id or f"{preset_name}_{dataset}_{split}"
    ov["dataset"] = dataset
    ov["split"] = split
    if limit is not None:
        ov["limit"] = limit
    return load_experiment_config(yaml_path=base_yaml, overrides=ov)


def detect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version(), "gpu": "none"}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    except ImportError:
        pass
    return info


class ExperimentRegistry:
    """Persistent JSON + CSV registry of executed experiments."""

    def __init__(self, registry_path: Optional[str | Path] = None):
        self.path = Path(registry_path or Path(RESULTS) / "registry.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def register(
        self,
        cfg: ExperimentConfig,
        summary_metrics: Dict[str, Any],
        prediction_file: str,
        runtime_seconds: float,
        status: str = "COMPLETED",
        checkpoint_info: str = "",
        log_file: str = "",
    ) -> Dict[str, Any]:
        entries = self.load()
        entry = {
            "exp_id": cfg.exp_id,
            "method": cfg.method,
            "dataset": cfg.dataset,
            "split": cfg.split,
            "seed": cfg.seed,
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": checkpoint_info,
            "runtime_seconds": round(runtime_seconds, 2),
            "hardware": detect_hardware_info(),
            "config": cfg.to_dict(),
            "metrics": summary_metrics,
            "prediction_file": prediction_file,
            "log_file": log_file,
            "status": status,
        }
        entries = [e for e in entries if e.get("exp_id") != cfg.exp_id] + [entry]
        self.path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        self.export_comparison_csv(entries)
        return entry

    def export_comparison_csv(self, entries: Optional[List[Dict[str, Any]]] = None) -> Path:
        import pandas as pd

        entries = entries if entries is not None else self.load()
        summaries = []
        for e in entries:
            m = dict(e.get("metrics", {}))
            m["exp_id"] = e.get("exp_id", "")
            m["method"] = e.get("method", "")
            m["dataset"] = e.get("dataset", "")
            m["split"] = e.get("split", "")
            summaries.append(m)
        table = build_comparison_table(summaries)
        csv_path = self.path.parent / "master_comparison.csv"
        pd.DataFrame(table).to_csv(csv_path, index=False)
        return csv_path
