from __future__ import annotations

import argparse

from config import (
    DEFAULT_THRESHOLD,
    GENERATOR_MODEL,
    QASPER_SPLIT,
    TOP_K,
    VERIFIER_MODEL,
)
from analyze import run_analysis
from evaluate import run_eval


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=QASPER_SPLIT)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--generator-model", default=GENERATOR_MODEL)
    p.add_argument("--verifier-model", default=VERIFIER_MODEL)
    p.add_argument("--skip-conventional", action="store_true")
    p.add_argument("--skip-verified", action="store_true")
    p.add_argument("--skip-analysis", action="store_true")
    args = p.parse_args()

    shared = dict(
        split=args.split,
        max_examples=args.max_examples,
        top_k=args.top_k,
        generator_model=args.generator_model,
        verifier_model=args.verifier_model,
    )

    if not args.skip_conventional:
        run_eval(system="conventional_rag", **shared)

    if not args.skip_verified:
        run_eval(
            system="evidence_verified_rag",
            threshold=args.threshold,
            **shared,
        )

    if not args.skip_analysis:
        run_analysis()


if __name__ == "__main__":
    main()
