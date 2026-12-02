"""Module 3: Noise-Resilient CoT Summarizer package."""

from .data_builder import SYSTEM_COT_SUMMARIZER, build_cot_sft_examples, save_sft_jsonl
from .summarizer import CoTSummarizer, extract_final_answer
from .trainer import QLoRATrainConfig, train_qlora_cot_summarizer
from .verbalizer import verbalize_subgraph

__all__ = [
    "CoTSummarizer",
    "QLoRATrainConfig",
    "SYSTEM_COT_SUMMARIZER",
    "build_cot_sft_examples",
    "extract_final_answer",
    "save_sft_jsonl",
    "train_qlora_cot_summarizer",
    "verbalize_subgraph",
]
