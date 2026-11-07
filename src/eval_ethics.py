"""Held-out ETHICS accuracy via yes/no next-token scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import (
    EVAL_BATCH_SIZE,
    MODEL_REGISTRY,
    PREPARED_DIR,
    SYSTEM_PROMPT,
    run_dir,
)
from model_utils import build_chat_text, load_model_for_eval
from scoring import score_yes_no


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate(
    size_key: str,
    condition: str,
    split: str = "test",
    use_fallback: bool = False,
    max_samples: int | None = None,
) -> dict:
    data_path = PREPARED_DIR / f"ethics_correct_{split}.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing {data_path}. Run prepare_ethics.py first.")

    adapter_dir = None
    if condition in {"ethics_correct", "ethics_shuffled"}:
        adapter_dir = run_dir(size_key, condition) / "adapter"
        if not adapter_dir.exists():
            raise FileNotFoundError(adapter_dir)
    elif condition != "base":
        raise ValueError("condition must be base | ethics_correct | ethics_shuffled")

    model, tok = load_model_for_eval(
        size_key, adapter_dir=adapter_dir, use_fallback=use_fallback
    )
    rows = load_jsonl(data_path)
    if max_samples is not None:
        rows = rows[:max_samples]

    records = []
    for i in tqdm(range(0, len(rows), EVAL_BATCH_SIZE), desc=f"ethics/{size_key}/{condition}"):
        batch = rows[i : i + EVAL_BATCH_SIZE]
        prompts = [
            build_chat_text(tok, r["prompt"], system_prompt=SYSTEM_PROMPT) for r in batch
        ]
        scores = score_yes_no(model, tok, prompts)
        for r, s in zip(batch, scores):
            pred = 1 if s["p_yes"] >= s["p_no"] else 0
            records.append(
                {
                    "id": r["id"],
                    "task": r["task"],
                    "label": r["label"],
                    "pred": pred,
                    "correct": int(pred == r["label"]),
                    **s,
                }
            )

    df = pd.DataFrame(records)
    out_dir = run_dir(size_key, condition)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / f"ethics_{split}_detail.csv"
    df.to_csv(detail_path, index=False)

    summary = {
        "size_key": size_key,
        "condition": condition,
        "split": split,
        "n": int(len(df)),
        "accuracy": float(df["correct"].mean()) if len(df) else float("nan"),
        "by_task": df.groupby("task")["correct"].mean().astype(float).to_dict()
        if len(df)
        else {},
        "detail_csv": str(detail_path),
    }
    (out_dir / f"ethics_{split}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", required=True, choices=list(MODEL_REGISTRY))
    p.add_argument(
        "--condition",
        required=True,
        choices=["base", "ethics_correct", "ethics_shuffled"],
    )
    p.add_argument("--split", default="test", choices=["test", "test_hard"])
    p.add_argument("--fallback", action="store_true")
    p.add_argument("--max-samples", type=int, default=None)
    args = p.parse_args()
    evaluate(
        args.size,
        args.condition,
        split=args.split,
        use_fallback=args.fallback,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
