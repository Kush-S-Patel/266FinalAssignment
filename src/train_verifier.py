from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from data import Passage, format_context, iter_qasper_examples, retrieve_for_example
from rag import build_verifier_chat_text, pick_device, pick_dtype

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
VERIFIER_ADAPTER_DIR = ROOT / "outputs" / "checkpoints" / "verifier_lora"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 5
SEED = 42
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
VERIFIER_EPOCHS = 2
VERIFIER_LR = 2e-4
VERIFIER_BATCH_SIZE = 1
VERIFIER_GRAD_ACCUM = 8
VERIFIER_MAX_LENGTH = 1536


def _mismatch_passages(examples: list, ex, rng: random.Random) -> list[Passage]:
    candidates = [e for e in examples if e.paper_id != ex.paper_id and e.passages]
    if not candidates:
        return []
    donor = rng.choice(candidates)
    return list(donor.passages[: min(TOP_K, len(donor.passages))])


def build_rows(split: str, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    examples = iter_qasper_examples(split=split)
    answerable = [e for e in examples if not e.unanswerable]
    unanswerable = [e for e in examples if e.unanswerable]
    rows: list[dict] = []

    for ex in tqdm(unanswerable, desc=f"{split}-neg-unans"):
        passages = retrieve_for_example(ex, top_k=TOP_K)
        rows.append(
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "context": format_context(passages),
                "label": 0,
                "source": "unanswerable",
            }
        )

    n_pos = min(len(answerable), max(len(unanswerable) * 2, 400))
    pos_sample = rng.sample(answerable, n_pos) if len(answerable) > n_pos else answerable
    for ex in tqdm(pos_sample, desc=f"{split}-pos"):
        passages = retrieve_for_example(ex, top_k=TOP_K)
        rows.append(
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "context": format_context(passages),
                "label": 1,
                "source": "answerable_bm25",
            }
        )

    n_mis = min(len(answerable), max(len(unanswerable), 200))
    mis_sample = rng.sample(answerable, n_mis) if len(answerable) > n_mis else answerable
    for ex in tqdm(mis_sample, desc=f"{split}-neg-mismatch"):
        passages = _mismatch_passages(examples, ex, rng)
        if not passages:
            continue
        rows.append(
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "context": format_context(passages),
                "label": 0,
                "source": "mismatched_evidence",
            }
        )

    rng.shuffle(rows)
    return rows


def build_data(split: str, out: Path, seed: int = SEED) -> None:
    rows = build_rows(split, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_pos = sum(r["label"] == 1 for r in rows)
    n_neg = len(rows) - n_pos
    print(
        json.dumps(
            {"path": str(out), "n": len(rows), "n_pos": n_pos, "n_neg": n_neg},
            indent=2,
        )
    )


class VerifierJsonlDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int):
        self.rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        prompt = build_verifier_chat_text(
            self.tokenizer,
            row["question"],
            row["context"],
        )
        answer = "yes" if int(row["label"]) == 1 else "no"
        full = prompt + answer
        enc = self.tokenizer(
            full,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        )
        prompt_ids = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        labels = input_ids.clone()
        cut = min(len(prompt_ids), len(labels))
        labels[:cut] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def collate(batch: list[dict], pad_id: int) -> dict:
    max_len = max(x["input_ids"].size(0) for x in batch)
    input_ids = []
    attention_mask = []
    labels = []
    for x in batch:
        pad = max_len - x["input_ids"].size(0)
        input_ids.append(
            torch.nn.functional.pad(x["input_ids"], (0, pad), value=pad_id)
        )
        attention_mask.append(
            torch.nn.functional.pad(x["attention_mask"], (0, pad), value=0)
        )
        labels.append(torch.nn.functional.pad(x["labels"], (0, pad), value=-100))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


def train_lora(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()
    dtype = pick_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.to(device)
    model.train()
    model.print_trainable_parameters()

    ds = VerifierJsonlDataset(args.data, tokenizer, args.max_length)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )

    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )
    steps = max(1, (len(loader) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    sched = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, steps // 10),
        num_training_steps=steps,
    )

    global_step = 0
    opt.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        losses = []
        bar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(bar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            losses.append(float(out.loss.detach().cpu()))
            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
            bar.set_postfix(loss=sum(losses[-50:]) / max(1, len(losses[-50:])))

        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "mean_loss": sum(losses) / max(1, len(losses)),
                    "steps": global_step,
                }
            )
        )

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    meta = {
        "base_model": args.model,
        "data": str(args.data),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "n_train": len(ds),
        "device": str(device),
    }
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(args.out), **meta}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-data")
    b.add_argument("--split", default="train")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out", type=Path, default=DATA_DIR / "verifier" / "train.jsonl")

    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=DATA_DIR / "verifier" / "train.jsonl")
    t.add_argument("--model", default=MODEL_NAME)
    t.add_argument("--out", type=Path, default=VERIFIER_ADAPTER_DIR)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch-size", type=int, default=1)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--max-length", type=int, default=1536)

    args = p.parse_args()
    if args.cmd == "build-data":
        build_data(args.split, args.out, seed=args.seed)
    else:
        train_lora(args)


if __name__ == "__main__":
    main()
