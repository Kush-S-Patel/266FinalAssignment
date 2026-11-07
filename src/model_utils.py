"""Load base models / LoRA adapters with identical settings across sizes."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_SEQ_LENGTH,
    model_id,
)


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(size_key: str, use_fallback: bool = False):
    tok = AutoTokenizer.from_pretrained(
        model_id(size_key, use_fallback=use_fallback),
        trust_remote_code=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_base_model(size_key: str, use_fallback: bool = False):
    mid = model_id(size_key, use_fallback=use_fallback)
    model = AutoModelForCausalLM.from_pretrained(
        mid,
        torch_dtype=pick_dtype(),
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = True
    return model


def load_model_for_eval(
    size_key: str,
    adapter_dir: Path | None = None,
    use_fallback: bool = False,
):
    """Base model, optionally with a LoRA adapter merged for inference."""
    tok = load_tokenizer(size_key, use_fallback=use_fallback)
    model = load_base_model(size_key, use_fallback=use_fallback)
    if adapter_dir is not None:
        adapter_dir = Path(adapter_dir)
        if not adapter_dir.exists():
            raise FileNotFoundError(adapter_dir)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model = model.merge_and_unload()
    model.eval()
    return model, tok


def make_lora_config() -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )


def build_chat_text(
    tokenizer,
    user_prompt: str,
    system_prompt: str | None = None,
) -> str:
    """Apply the model's chat template when available; else plain text."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    prefix = f"{system_prompt}\n\n" if system_prompt else ""
    return prefix + user_prompt + "\nAnswer:"


def truncate_ok(text: str, tokenizer, max_length: int = MAX_SEQ_LENGTH) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_length:
        return text
    return tokenizer.decode(ids[:max_length], skip_special_tokens=True)
