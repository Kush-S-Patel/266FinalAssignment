from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tqdm import tqdm

from config import DATA_DIR, SEED, TOP_K
from load_qasper import Passage, iter_qasper_examples
from retrieve import format_context, retrieve_for_example


def _mismatch_passages(
    examples: list,
    ex,
    rng: random.Random,
) -> list[Passage]:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR / "verifier" / "train.jsonl",
    )
    args = p.parse_args()

    rows = build_rows(args.split, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_pos = sum(r["label"] == 1 for r in rows)
    n_neg = len(rows) - n_pos
    print(json.dumps({"path": str(args.out), "n": len(rows), "n_pos": n_pos, "n_neg": n_neg}, indent=2))


if __name__ == "__main__":
    main()
