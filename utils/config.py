"""Configuration loader and dataclasses for modular KG-RAG experiments."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def _parse_yaml_fallback(text: str) -> Dict[str, Any]:
    """Minimal YAML subset parser for flat/nested key-value configs when PyYAML is absent."""
    root: Dict[str, Any] = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val = line.strip().partition(":")
        val = val.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if not val:
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                parsed: Any = val[1:-1]
            elif val.lower() in ("true", "false"):
                parsed = val.lower() == "true"
            else:
                try:
                    parsed = int(val)
                except ValueError:
                    try:
                        parsed = float(val)
                    except ValueError:
                        parsed = val
            parent[key] = parsed
    return root


def load_yaml(path: str | Path) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        return _parse_yaml_fallback(text)


@dataclass
class ModelConfig:
    name: str = "meta-llama/Llama-3.1-8B-Instruct"
    embedding_model: str = "facebook/contriever"
    ranked_embedding_model: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
    load_in_4bit: bool = True
    max_new_tokens: int = 64


@dataclass
class RetrievalConfig:
    hops: int = 2
    top_k: int = 10
    M: int = 20
    K_max: int = 50
    context_token_budget: int = 3000
    n_expand: int = 12
    max_nb: int = 400


@dataclass
class ScoringConfig:
    alpha: float = 0.4
    beta: float = 0.3
    gamma: float = 0.3


@dataclass
class ThresholdConfig:
    entity_linking: float = 0.7
    confidence: float = 0.5


@dataclass
class ModuleSwitches:
    use_module1_linker: bool = False
    use_module2_expand: bool = False
    use_module3_cot_sft: bool = False
    # Sub-ablations
    m1_use_llm_extraction: bool = True
    m1_use_dense_faiss: bool = True
    m1_use_ontology_rerank: bool = True
    m2_use_llm_eval: bool = True
    m2_use_centrality: bool = True
    m2_merge_duplicate_relations: bool = True
    sft_adapter_path: Optional[str] = None


@dataclass
class ExperimentConfig:
    exp_id: str = "exp_default"
    method: str = "ranked_v3"
    dataset: str = "webqsp"
    split: str = "val"
    seed: int = 42
    limit: Optional[int] = None
    model: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    modules: ModuleSwitches = field(default_factory=ModuleSwitches)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_experiment_config(
    yaml_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ExperimentConfig:
    """Load ExperimentConfig from YAML and optional nested overrides."""
    cfg = ExperimentConfig()
    data: Dict[str, Any] = {}
    if yaml_path is not None:
        data = load_yaml(yaml_path)
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k] = {**data[k], **v}
            else:
                data[k] = v

    for top_key in ("exp_id", "method", "dataset", "split", "seed", "limit"):
        if top_key in data:
            setattr(cfg, top_key, data[top_key])

    _apply_section(cfg.model, data.get("model", {}))
    _apply_section(cfg.retrieval, data.get("retrieval", {}))
    _apply_section(cfg.scoring, data.get("scoring", {}))
    _apply_section(cfg.thresholds, data.get("thresholds", {}))
    _apply_section(cfg.modules, data.get("modules", {}))
    return cfg


def _apply_section(target: Any, section: Dict[str, Any]) -> None:
    for key, val in (section or {}).items():
        if hasattr(target, key):
            setattr(target, key, val)
