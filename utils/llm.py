"""Unified LLM interface supporting HuggingFace 4-bit Llama-3.1-8B and deterministic mocks."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Sequence


@dataclass
class GenerationOutput:
    text: str
    input_tokens: int
    latency_seconds: float
    peak_gpu_memory_gb: float = 0.0


class LLMClient(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
    ) -> GenerationOutput:
        ...

    def score_digit_relevance(self, system_prompt: str, user_prompt: str) -> float:
        """Single forward pass over digit tokens 0..9 returning normalized score in [0, 1]."""
        ...

    def count_tokens(self, text: str) -> int:
        ...

    def truncate_to_tokens(self, text: str, max_tokens: int) -> tuple[str, int]:
        ...


class HuggingFaceLLMClient:
    """Wrapper around AutoModelForCausalLM + AutoTokenizer (supports QLoRA adapter loading)."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self._digit_ids = self._resolve_digit_token_ids()

    def _resolve_digit_token_ids(self) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        for d in range(10):
            ids = self.tokenizer.encode(str(d), add_special_tokens=False)
            if ids:
                mapping[d] = ids[-1]
        return mapping

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
        token: Optional[str] = None,
        load_in_4bit: bool = True,
        lora_adapter_path: Optional[str] = None,
    ) -> "HuggingFaceLLMClient":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if token is None:
            token = os.environ.get("HF_TOKEN")
            if token is None:
                try:
                    from kaggle_secrets import UserSecretsClient  # type: ignore
                    token = UserSecretsClient().get_secret("HF_TOKEN")
                except Exception:
                    token = None

        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        kwargs = {"device_map": "auto", "dtype": torch.float16, "token": token}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if lora_adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_adapter_path)
        model.eval()
        return cls(model=model, tokenizer=tokenizer)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> tuple[str, int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        kept = ids[:max_tokens]
        return self.tokenizer.decode(kept, skip_special_tokens=True), len(kept)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
    ) -> GenerationOutput:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        input_ids = encoded["input_ids"]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.time() - start
        peak_gb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        text = self.tokenizer.decode(
            outputs[0][input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        return GenerationOutput(
            text=text,
            input_tokens=int(input_ids.shape[1]),
            latency_seconds=round(latency, 4),
            peak_gpu_memory_gb=peak_gb,
        )

    def score_digit_relevance(self, system_prompt: str, user_prompt: str) -> float:
        """Single forward pass over digit tokens 0..9 (per DEVIATIONS.md), returning [0, 1]."""
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.inference_mode():
            logits = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            ).logits[0, -1, :]

        if not self._digit_ids:
            return 0.5
        digits = sorted(self._digit_ids.keys())
        digit_logits = torch.stack([logits[self._digit_ids[d]] for d in digits]).float()
        probs = torch.softmax(digit_logits, dim=0)
        expected = sum(d * float(p) for d, p in zip(digits, probs))
        return max(0.0, min(1.0, expected / 9.0))


def pack_lines_to_budget(
    lines: Sequence[str],
    token_counter,
    budget: int,
) -> tuple[list[str], int]:
    """Pack triple lines greedily up to token budget without exceeding max model length."""
    kept: list[str] = []
    used = 0
    for line in lines:
        n = token_counter(line) + 1
        if used + n > budget:
            break
        kept.append(line)
        used += n
    return kept, used


def estimate_tokens_whitespace(text: str) -> int:
    """Fast heuristic token counter (~1.35 tokens per whitespace word) for CPU/mock runs."""
    if not text:
        return 0
    return math.ceil(len(text.split()) * 1.35)
