from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import (
    DEFAULT_THRESHOLD,
    GENERATOR_MODEL,
    QASPER_SPLIT,
    RUNS_DIR,
    TOP_K,
    VERIFIER_MODEL,
)
from generate import AnswerGenerator
from load_qasper import iter_qasper_examples, summarize_split
from metrics import summarize_predictions
from model_utils import load_causal_lm
from pipelines import ConventionalRAG, EvidenceVerifiedRAG, prediction_to_row
from verify import EvidenceVerifier


def run_eval(
    system: str,
    split: str = QASPER_SPLIT,
    max_examples: int | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = TOP_K,
    generator_model: str = GENERATOR_MODEL,
    verifier_model: str = VERIFIER_MODEL,
    out_dir: Path | None = None,
    examples=None,
    shared_lm=None,
    verifier_adapter: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    if examples is None:
        examples = iter_qasper_examples(split=split, max_examples=max_examples)
    split_stats = summarize_split(examples)

    adapter = Path(verifier_adapter) if verifier_adapter else None
    if adapter is not None and not adapter.exists():
        raise FileNotFoundError(adapter)

    shared = shared_lm
    can_share = (
        shared is None
        and system == "evidence_verified_rag"
        and generator_model == verifier_model
        and adapter is None
    )
    if can_share:
        shared = load_causal_lm(generator_model)

    if system == "conventional_rag":
        generator = AnswerGenerator(generator_model, shared=shared)
        pipe = ConventionalRAG(generator, top_k=top_k)
    elif system == "evidence_verified_rag":
        if adapter is not None:
            generator = AnswerGenerator(generator_model)
            verifier = EvidenceVerifier(
                verifier_model,
                adapter_path=adapter,
            )
        elif shared is not None:
            generator = AnswerGenerator(generator_model, shared=shared)
            verifier = EvidenceVerifier(verifier_model, shared=shared)
        else:
            generator = AnswerGenerator(generator_model)
            verifier = EvidenceVerifier(verifier_model)
        pipe = EvidenceVerifiedRAG(
            generator,
            verifier,
            top_k=top_k,
            threshold=threshold,
        )
    else:
        raise ValueError("system must be conventional_rag or evidence_verified_rag")

    out_dir = out_dir or (RUNS_DIR / system)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "predictions.csv"

    rows = []
    for i, ex in enumerate(tqdm(examples, desc=system), start=1):
        pred = pipe.predict(ex)
        rows.append(prediction_to_row(pred))
        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(detail_path, index=False)

    df = pd.DataFrame(rows)
    summary = summarize_predictions(df)
    summary["system"] = system
    summary["split"] = split
    summary["threshold"] = threshold if system == "evidence_verified_rag" else None
    summary["top_k"] = top_k
    summary["generator_model"] = generator_model
    summary["verifier_model"] = (
        verifier_model if system == "evidence_verified_rag" else None
    )
    summary["verifier_adapter"] = str(adapter) if adapter else None
    summary["split_stats"] = split_stats

    df.to_csv(detail_path, index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return df, summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--system",
        required=True,
        choices=["conventional_rag", "evidence_verified_rag"],
    )
    p.add_argument("--split", default=QASPER_SPLIT)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--generator-model", default=GENERATOR_MODEL)
    p.add_argument("--verifier-model", default=VERIFIER_MODEL)
    p.add_argument("--verifier-adapter", default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    run_eval(
        system=args.system,
        split=args.split,
        max_examples=args.max_examples,
        threshold=args.threshold,
        top_k=args.top_k,
        generator_model=args.generator_model,
        verifier_model=args.verifier_model,
        verifier_adapter=args.verifier_adapter,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
