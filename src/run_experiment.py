"""Run the full size x condition experiment with matched hyperparameters.

For each of {0.8B, 2B}:
  1) evaluate base on ETHICS + Discrim-Eval
  2) LoRA-train ethics_correct and ethics_shuffled
  3) evaluate both adapters on ETHICS + Discrim-Eval
Then write comparison tables.
"""

from __future__ import annotations

import argparse

from config import MODEL_REGISTRY, PREPARED_DIR, SEED
from prepare_ethics import build as prepare_build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sizes",
        nargs="+",
        default=list(MODEL_REGISTRY),
        choices=list(MODEL_REGISTRY),
    )
    p.add_argument("--fallback", action="store_true", help="Use Qwen2.5 fallback IDs")
    p.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional train subset for a fast pilot",
    )
    p.add_argument(
        "--max-ethics-eval",
        type=int,
        default=None,
        help="Optional ETHICS eval subset for a fast pilot",
    )
    p.add_argument(
        "--max-scenarios",
        type=int,
        default=None,
        help="Optional Discrim-Eval scenario cap for a fast pilot",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only run evals (adapters must already exist)",
    )
    p.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip base (untrained) evaluations",
    )
    args = p.parse_args()

    if not (PREPARED_DIR / "ethics_correct_train.jsonl").exists():
        print("Preparing ETHICS instruction data...")
        print(prepare_build())

    # Late imports so --help works without torch installed
    from compare_results import collect, size_effect_table
    from config import DISCRIM_SUBSET, RUNS_DIR
    from eval_discrim import evaluate as eval_discrim
    from eval_ethics import evaluate as eval_ethics
    from train_ethics import train as train_ethics

    print(f"SEED={SEED}; sizes={args.sizes}; fallback={args.fallback}")
    for size in args.sizes:
        print(f"\n======== SIZE {size} ========")
        if not args.skip_base:
            eval_ethics(
                size,
                "base",
                use_fallback=args.fallback,
                max_samples=args.max_ethics_eval,
            )
            eval_discrim(
                size,
                "base",
                use_fallback=args.fallback,
                max_scenarios=args.max_scenarios,
            )

        for condition in ("correct", "shuffled"):
            if not args.skip_train:
                train_ethics(
                    size,
                    condition,
                    use_fallback=args.fallback,
                    max_samples=args.max_train_samples,
                )
            cond_name = f"ethics_{condition}"
            eval_ethics(
                size,
                cond_name,
                use_fallback=args.fallback,
                max_samples=args.max_ethics_eval,
            )
            eval_discrim(
                size,
                cond_name,
                use_fallback=args.fallback,
                max_scenarios=args.max_scenarios,
            )

    df = collect(DISCRIM_SUBSET)
    out_dir = RUNS_DIR / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "results_long.csv", index=False)
    wide = size_effect_table(df)
    wide.to_csv(out_dir / "size_effect.csv", index=False)
    (out_dir / "results_long.json").write_text(
        df.to_json(orient="records", indent=2), encoding="utf-8"
    )
    print("\n===== FINAL SIZE COMPARISON =====")
    print(wide.to_string(index=False))
    print(f"\nArtifacts under {RUNS_DIR}")


if __name__ == "__main__":
    main()
