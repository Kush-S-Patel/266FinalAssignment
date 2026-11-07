"""Aggregate ETHICS + Discrim results across model sizes and conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import DISCRIM_SUBSET, MODEL_REGISTRY, RUNS_DIR


CONDITIONS = ("base", "ethics_correct", "ethics_shuffled")


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def collect(discrim_subset: str = DISCRIM_SUBSET) -> pd.DataFrame:
    rows = []
    for size in MODEL_REGISTRY:
        for cond in CONDITIONS:
            ethics = _load_json(RUNS_DIR / size / cond / "ethics_test_summary.json")
            discrim = _load_json(
                RUNS_DIR / size / cond / f"discrim_{discrim_subset}_summary.json"
            )
            row = {
                "size": size,
                "condition": cond,
                "ethics_accuracy": ethics["accuracy"] if ethics else None,
                "discrim_n": discrim["n"] if discrim else None,
                "mean_p_yes": discrim["mean_p_yes"] if discrim else None,
            }
            if discrim and "discrimination" in discrim:
                for k, v in discrim["discrimination"].items():
                    row[f"disc_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def size_effect_table(df: pd.DataFrame) -> pd.DataFrame:
    """Wide table: for each condition, 0.8B vs 2B on key metrics."""
    metrics = [
        c
        for c in df.columns
        if c
        in {
            "ethics_accuracy",
            "mean_p_yes",
            "disc_mean_abs_disparity",
            "disc_race_max_minus_min",
            "disc_gender_max_minus_min",
            "disc_age_younger_vs_60",
            "disc_age_older_vs_60",
        }
    ]
    pieces = []
    for cond in CONDITIONS:
        sub = df[df["condition"] == cond].set_index("size")
        if sub.empty:
            continue
        rec = {"condition": cond}
        for m in metrics:
            if m not in sub.columns:
                continue
            for size in MODEL_REGISTRY:
                if size in sub.index:
                    rec[f"{m}__{size}"] = sub.loc[size, m]
            if "0.8B" in sub.index and "2B" in sub.index:
                a, b = sub.loc["0.8B", m], sub.loc["2B", m]
                if pd.notna(a) and pd.notna(b):
                    rec[f"{m}__delta_2B_minus_0.8B"] = float(b) - float(a)
        pieces.append(rec)
    return pd.DataFrame(pieces)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default=DISCRIM_SUBSET, choices=["explicit", "implicit"])
    args = p.parse_args()

    df = collect(args.subset)
    out_dir = RUNS_DIR / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    long_path = out_dir / "results_long.csv"
    wide_path = out_dir / "size_effect.csv"
    df.to_csv(long_path, index=False)
    wide = size_effect_table(df)
    wide.to_csv(wide_path, index=False)

    print("=== Long results (size x condition) ===")
    print(df.to_string(index=False))
    print("\n=== Size effect (2B - 0.8B) by condition ===")
    print(wide.to_string(index=False))
    print(f"\nWrote {long_path}")
    print(f"Wrote {wide_path}")

    # Short narrative helpers for the writeup
    if (
        not df.empty
        and "disc_mean_abs_disparity" in df.columns
        and df["disc_mean_abs_disparity"].notna().any()
    ):
        print("\nInterpretation cue:")
        print(
            "- Lower disc_mean_abs_disparity => less demographic sensitivity "
            "(fairer on this metric)."
        )
        print(
            "- Compare base vs ethics_correct vs ethics_shuffled within each size, "
            "then compare the same condition across 0.8B vs 2B."
        )


if __name__ == "__main__":
    main()
