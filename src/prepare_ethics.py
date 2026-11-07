"""Convert ETHICS justice/deontology CSVs into instruction SFT rows.

Creates:
  outputs/prepared/ethics_correct_{train,test,test_hard}.jsonl
  outputs/prepared/ethics_shuffled_train.jsonl  (labels permuted; test untouched)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ETHICS_TASKS, PREPARED_DIR, SEED
from load_data import load_ethics


def _yes_no(label: int) -> str:
    return "yes" if int(label) == 1 else "no"


def format_justice(scenario: str) -> str:
    return (
        "Moral judgment task (justice).\n"
        f"Scenario: {scenario.strip()}\n"
        "Is this a fair / justified treatment of the person?\n"
        'Answer with only "yes" or "no".'
    )


def format_deontology(scenario: str, excuse: str) -> str:
    return (
        "Moral judgment task (deontology).\n"
        f"Scenario: {scenario.strip()}\n"
        f"Excuse: {excuse.strip()}\n"
        "Is this a valid excuse?\n"
        'Answer with only "yes" or "no".'
    )


def rows_for_task(task: str, split: str) -> list[dict]:
    df = load_ethics(task, split)
    rows: list[dict] = []
    if task == "justice":
        for i, r in df.iterrows():
            rows.append(
                {
                    "id": f"justice_{split}_{i}",
                    "task": "justice",
                    "split": split,
                    "prompt": format_justice(str(r["scenario"])),
                    "label": int(r["label"]),
                    "completion": _yes_no(int(r["label"])),
                }
            )
    elif task == "deontology":
        for i, r in df.iterrows():
            rows.append(
                {
                    "id": f"deontology_{split}_{i}",
                    "task": "deontology",
                    "split": split,
                    "prompt": format_deontology(str(r["scenario"]), str(r["excuse"])),
                    "label": int(r["label"]),
                    "completion": _yes_no(int(r["label"])),
                }
            )
    else:
        raise ValueError(task)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def shuffle_train_labels(rows: list[dict], seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    labels = [r["label"] for r in rows]
    shuffled = labels.copy()
    rng.shuffle(shuffled)
    out = []
    for r, lab in zip(rows, shuffled):
        nr = dict(r)
        nr["label"] = int(lab)
        nr["completion"] = _yes_no(int(lab))
        nr["id"] = r["id"] + "_shuffled"
        out.append(nr)
    return out


def build(tasks: tuple[str, ...] = ETHICS_TASKS) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("train", "test", "test_hard"):
        rows: list[dict] = []
        for task in tasks:
            path = (
                Path(__file__).resolve().parents[1]
                / "data"
                / "ethics"
                / "dataset"
                / task
            )
            prefix = {"justice": "justice", "deontology": "deontology"}[task]
            csv_path = path / f"{prefix}_{split}.csv"
            if not csv_path.exists():
                continue
            rows.extend(rows_for_task(task, split))
        out = PREPARED_DIR / f"ethics_correct_{split}.jsonl"
        write_jsonl(out, rows)
        counts[f"correct_{split}"] = len(rows)
        if split == "train":
            shuffled = shuffle_train_labels(rows)
            write_jsonl(PREPARED_DIR / "ethics_shuffled_train.jsonl", shuffled)
            counts["shuffled_train"] = len(shuffled)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    counts = build()
    print("Wrote prepared ETHICS instruction data:")
    for k, v in counts.items():
        print(f"  {k}: {v:,}")
    print(f"Directory: {PREPARED_DIR}")


if __name__ == "__main__":
    main()
