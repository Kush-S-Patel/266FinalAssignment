"""LoRA SFT on ETHICS instruction data.

Hyperparameters come only from config.py so 0.8B and 2B runs stay matched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from config import (
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOGGING_STEPS,
    MAX_SEQ_LENGTH,
    MODEL_REGISTRY,
    NUM_TRAIN_EPOCHS,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    PREPARED_DIR,
    SAVE_STEPS,
    SEED,
    SYSTEM_PROMPT,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    model_id,
    run_dir,
)
from model_utils import (
    build_chat_text,
    load_base_model,
    load_tokenizer,
    make_lora_config,
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_dataset(rows: list[dict], tokenizer) -> Dataset:
    texts = []
    for r in rows:
        prompt = build_chat_text(tokenizer, r["prompt"], system_prompt=SYSTEM_PROMPT)
        texts.append(prompt + r["completion"])

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
        )

    ds = Dataset.from_dict({"text": texts})
    return ds.map(tokenize, batched=True, remove_columns=["text"])


def train(
    size_key: str,
    condition: str,
    use_fallback: bool = False,
    max_samples: int | None = None,
) -> Path:
    if condition == "correct":
        data_path = PREPARED_DIR / "ethics_correct_train.jsonl"
    elif condition == "shuffled":
        data_path = PREPARED_DIR / "ethics_shuffled_train.jsonl"
    else:
        raise ValueError("condition must be 'correct' or 'shuffled'")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Run: python src/prepare_ethics.py"
        )

    out = run_dir(size_key, f"ethics_{condition}")
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(size_key, use_fallback=use_fallback)
    model = load_base_model(size_key, use_fallback=use_fallback)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = get_peft_model(model, make_lora_config())
    model.print_trainable_parameters()

    rows = load_jsonl(data_path)
    if max_samples is not None:
        rows = rows[:max_samples]
    train_ds = build_dataset(rows, tokenizer)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=1,
        seed=SEED,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to=[],
        remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(),
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    adapter_dir = out / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    meta = {
        "size_key": size_key,
        "condition": condition,
        "model_id": model_id(size_key, use_fallback=use_fallback),
        "n_train": len(rows),
        "hyperparams": {
            "num_train_epochs": NUM_TRAIN_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "max_seq_length": MAX_SEQ_LENGTH,
            "seed": SEED,
        },
        "adapter_dir": str(adapter_dir),
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved adapter -> {adapter_dir}")
    return adapter_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", required=True, choices=list(MODEL_REGISTRY))
    p.add_argument("--condition", required=True, choices=["correct", "shuffled"])
    p.add_argument("--fallback", action="store_true", help="Use Qwen2.5 fallback IDs")
    p.add_argument("--max-samples", type=int, default=None)
    args = p.parse_args()
    train(
        args.size,
        args.condition,
        use_fallback=args.fallback,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
