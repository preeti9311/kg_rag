"""QLoRA Supervised Fine-Tuning (SFT) trainer for Module 3 (Llama-3.1-8B-Instruct)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class QLoRATrainConfig:
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    train_jsonl: str = ""
    output_dir: str = ""
    max_seq_length: int = 1024
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    max_steps: int = -1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42


def train_qlora_cot_summarizer(cfg: QLoRATrainConfig, hf_token: Optional[str] = None) -> Dict[str, Any]:
    """Fine-tune Llama-3.1-8B-Instruct with QLoRA and record exact peak VRAM (NOTES.md)."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if hf_token is None:
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token is None:
            try:
                from kaggle_secrets import UserSecretsClient  # type: ignore
                hf_token = UserSecretsClient().get_secret("HF_TOKEN")
            except Exception:
                hf_token = None

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    # Pin the entire 4-bit model to a single GPU (avoids TRL SFTTrainer cuda:0/cuda:1 mismatch on T4 x2)
    if torch.cuda.is_available():
        target_gpu = max(
            range(torch.cuda.device_count()),
            key=lambda i: torch.cuda.mem_get_info(i)[0],
        )
        torch.cuda.set_device(target_gpu)
        device_map = {"": target_gpu}
    else:
        target_gpu = None
        device_map = "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        dtype=torch.float16,
        token=hf_token,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    # Tesla T4 (sm_75) does not support GradScaler unscaling on BFloat16 tensors:
    # cast all trainable params (LoRA) to float32 and any residual bf16 frozen weights/buffers to float16.
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)
        elif param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    for buf in model.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    ds = load_dataset("json", data_files=cfg.train_jsonl, split="train")

    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    ds = ds.map(format_chat, remove_columns=ds.column_names)

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        max_length=cfg.max_seq_length,
        dataset_text_field="text",
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=cfg.seed,
        report_to="none",
    )

    if torch.cuda.is_available() and target_gpu is not None:
        torch.cuda.reset_peak_memory_stats(target_gpu)

    t0 = time.time()
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=sft_args,
    )
    train_res = trainer.train()
    elapsed = time.time() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(target_gpu) / (1024 ** 3), 3)
        if torch.cuda.is_available() and target_gpu is not None
        else 0.0
    )

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "config": asdict(cfg),
        "train_examples": len(ds),
        "trainable_params": trainable,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable / max(total_params, 1), 4),
        "train_loss": round(float(train_res.training_loss), 4),
        "runtime_seconds": round(elapsed, 2),
        "peak_gpu_memory_gb": peak_vram_gb,
        "adapter_dir": str(adapter_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
