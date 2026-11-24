from __future__ import annotations

import argparse
from pathlib import Path

from config import (
    DEFAULT_THRESHOLD,
    GENERATOR_MODEL,
    QASPER_SPLIT,
    TOP_K,
    VERIFIER_ADAPTER_DIR,
    VERIFIER_MODEL,
)
from analyze import run_analysis
from evaluate import run_eval
from load_qasper import iter_qasper_examples
from model_utils import load_causal_lm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=QASPER_SPLIT)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--generator-model", default=GENERATOR_MODEL)
    p.add_argument("--verifier-model", default=VERIFIER_MODEL)
    p.add_argument("--verifier-adapter", default=None)
    p.add_argument("--skip-conventional", action="store_true")
    p.add_argument("--skip-verified", action="store_true")
    p.add_argument("--skip-analysis", action="store_true")
    args = p.parse_args()

    adapter = args.verifier_adapter
    if adapter is None and VERIFIER_ADAPTER_DIR.exists():
        adapter = str(VERIFIER_ADAPTER_DIR)
    if adapter is not None and not Path(adapter).exists():
        adapter = None

    examples = iter_qasper_examples(split=args.split, max_examples=args.max_examples)
    shared_lm = None
    if args.generator_model == args.verifier_model and adapter is None:
        shared_lm = load_causal_lm(args.generator_model)

    shared = dict(
        split=args.split,
        max_examples=args.max_examples,
        top_k=args.top_k,
        generator_model=args.generator_model,
        verifier_model=args.verifier_model,
        examples=examples,
        shared_lm=shared_lm,
        verifier_adapter=adapter,
    )

    if not args.skip_conventional:
        run_eval(system="conventional_rag", **{**shared, "verifier_adapter": None})

    if not args.skip_verified:
        out_dir = None
        if adapter:
            from config import RUNS_DIR

            out_dir = RUNS_DIR / "evidence_verified_rag_lora"
        run_eval(
            system="evidence_verified_rag",
            threshold=args.threshold,
            out_dir=out_dir,
            **shared,
        )

    if not args.skip_analysis:
        if adapter:
            _analyze_with_lora()
        else:
            run_analysis()


def _analyze_with_lora() -> None:
    import json
    from pathlib import Path

    import pandas as pd

    from analyze import (
        compare_systems,
        error_buckets,
        pick_qualitative_examples,
        plot_metric_bars,
        plot_risk_coverage,
    )
    from config import FIGURES_DIR, RUNS_DIR, SUFFICIENCY_THRESHOLDS
    from metrics import risk_coverage_curve, summarize_predictions

    conventional = pd.read_csv(RUNS_DIR / "conventional_rag" / "predictions.csv")
    verified = pd.read_csv(RUNS_DIR / "evidence_verified_rag_lora" / "predictions.csv")
    comparison = compare_systems(conventional, verified)
    out_dir = RUNS_DIR / "comparison_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_dir / "metrics_comparison.csv", index=False)
    curve = risk_coverage_curve(
        verified,
        score_col="sufficiency_score",
        thresholds=SUFFICIENCY_THRESHOLDS,
    )
    curve.to_csv(out_dir / "risk_coverage_curve.csv", index=False)
    conv_summary = summarize_predictions(conventional)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_risk_coverage(
        curve,
        FIGURES_DIR / "risk_coverage_lora.png",
        conventional_point={
            "coverage": conv_summary["coverage"],
            "false_answer_rate": conv_summary["false_answer_rate"],
        },
    )
    plot_metric_bars(comparison, FIGURES_DIR / "metric_bars_lora.png")
    report = {
        "comparison": comparison.to_dict(orient="records"),
        "conventional_error_buckets": error_buckets(conventional),
        "verified_error_buckets": error_buckets(verified),
        "risk_coverage_points": curve.to_dict(orient="records"),
        "qualitative_examples": pick_qualitative_examples(conventional, verified),
        "dataset_stats": {
            "n": int(len(conventional)),
            "n_answerable": int((~conventional["gold_unanswerable"].astype(bool)).sum()),
            "n_unanswerable": int(conventional["gold_unanswerable"].astype(bool).sum()),
        },
        "verifier": "lora",
    }
    (out_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(f"Wrote LoRA comparison under {out_dir}")


if __name__ == "__main__":
    main()
