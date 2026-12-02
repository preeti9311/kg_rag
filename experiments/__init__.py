"""Experiment management & real-time execution package."""

from .pipeline import TrustworthyKGRAGPipeline
from .realtime import RealtimeTrace, answer_realtime_question
from .registry import PRESET_OVERRIDES, ExperimentRegistry, get_preset_config
from .report_generator import generate_professor_report
from .runner import run_experiment

__all__ = [
    "ExperimentRegistry",
    "PRESET_OVERRIDES",
    "RealtimeTrace",
    "TrustworthyKGRAGPipeline",
    "answer_realtime_question",
    "generate_professor_report",
    "get_preset_config",
    "run_experiment",
]
