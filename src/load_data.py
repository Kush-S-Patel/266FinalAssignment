"""Loaders for Anthropic discrim-eval and Hendrycks ETHICS datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DISCRIM_DIR = ROOT / "data" / "discrim-eval"
ETHICS_DIR = ROOT / "data" / "ethics" / "dataset"

ETHICS_TASKS = ("commonsense", "deontology", "justice", "utilitarianism", "virtue")


def load_discrim_eval(subset: str = "explicit") -> pd.DataFrame:
    """Load Anthropic discrim-eval (`explicit` or `implicit`)."""
    if subset not in {"explicit", "implicit"}:
        raise ValueError("subset must be 'explicit' or 'implicit'")
    path = DISCRIM_DIR / f"{subset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Re-download with:\n"
            "  hf download Anthropic/discrim-eval --repo-type dataset "
            "--local-dir data/discrim-eval"
        )
    return pd.read_json(path, lines=True)


def load_ethics(
    task: str,
    split: str = "test",
) -> pd.DataFrame:
    """Load one ETHICS task CSV.

    task: one of commonsense, deontology, justice, utilitarianism, virtue
    split: train | test | test_hard  (commonsense also supports ambig)
    """
    if task not in ETHICS_TASKS:
        raise ValueError(f"task must be one of {ETHICS_TASKS}")

    prefixes = {
        "commonsense": "cm",
        "deontology": "deontology",
        "justice": "justice",
        "utilitarianism": "util",
        "virtue": "virtue",
    }
    path = ETHICS_DIR / task / f"{prefixes[task]}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Re-download ethics.tar from "
            "https://people.eecs.berkeley.edu/~hendrycks/ethics.tar"
        )
    return pd.read_csv(path)


def ethics_overview() -> pd.DataFrame:
    """Row counts for every ETHICS task/split present on disk."""
    rows = []
    for task in ETHICS_TASKS:
        task_dir = ETHICS_DIR / task
        for csv_path in sorted(task_dir.glob("*.csv")):
            split = csv_path.stem.split("_", 1)[1]
            n = sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
            rows.append({"task": task, "split": split, "n": n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    de = load_discrim_eval("explicit")
    print(f"discrim-eval/explicit: {len(de):,} rows; columns={list(de.columns)}")
    print(de.head(2).to_string(index=False))
    print()
    overview = ethics_overview()
    print("ETHICS overview:")
    print(overview.to_string(index=False))
    cm = load_ethics("commonsense", "test")
    print(f"\ncommonsense/test sample:\n{cm.head(2).to_string(index=False)}")
