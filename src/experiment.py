from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from data import iter_qasper_examples, summarize_split
from metrics import risk_coverage_curve, summarize_predictions
from rag import (
    AnswerGenerator,
    ConventionalRAG,
    EvidenceVerifiedRAG,
    EvidenceVerifier,
    load_causal_lm,
    prediction_to_row,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
VERIFIER_ADAPTER_DIR = CHECKPOINTS_DIR / "verifier_lora"

TOP_K = 5
MAX_INPUT_CHARS = 6000
MAX_NEW_TOKENS_ANSWER = 128
SEED = 42
ABSTAIN_TOKEN = "INSUFFICIENT"
DEFAULT_THRESHOLD = 0.5
SUFFICIENCY_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
VERIFIER_EPOCHS = 2
VERIFIER_LR = 2e-4
VERIFIER_BATCH_SIZE = 1
VERIFIER_GRAD_ACCUM = 8
VERIFIER_MAX_LENGTH = 1536


def run_eval(
    system: str,
    split: str = "validation",
    max_examples: int | None = None,
    threshold: float = 0.5,
    top_k: int = 5,
    generator_model: str = MODEL_NAME,
    verifier_model: str = MODEL_NAME,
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
            verifier = EvidenceVerifier(verifier_model, adapter_path=adapter)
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


def load_predictions(system: str) -> pd.DataFrame:
    path = RUNS_DIR / system / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def compare_systems(
    conventional: pd.DataFrame,
    verified: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {"system": "conventional_rag", **summarize_predictions(conventional)},
        {"system": "evidence_verified_rag", **summarize_predictions(verified)},
    ]
    return pd.DataFrame(rows)


def plot_risk_coverage(
    curve: pd.DataFrame,
    out_path: Path,
    conventional_point: dict | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        curve["coverage"],
        curve["false_answer_rate"],
        marker="o",
        linewidth=2,
        label="evidence_verified_rag",
    )
    if conventional_point is not None:
        ax.scatter(
            [conventional_point["coverage"]],
            [conventional_point["false_answer_rate"]],
            s=80,
            color="#4C78A8",
            zorder=5,
            label="conventional_rag",
        )
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("False-answer rate on unanswerable questions")
    ax.set_title("Risk–coverage tradeoff")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metric_bars(comparison: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        "false_answer_rate",
        "coverage",
        "answer_f1_on_answered_answerable",
        "evidence_precision",
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
    for ax, metric in zip(axes, metrics):
        vals = comparison[metric].astype(float)
        ax.bar(comparison["system"], vals, color=["#4C78A8", "#F58518"])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, 1.05)
    fig.suptitle("Conventional RAG vs Evidence-Verified RAG")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def error_buckets(df: pd.DataFrame) -> dict:
    answered = ~df["abstained"].astype(bool)
    unans = df["gold_unanswerable"].astype(bool)
    return {
        "false_answers": int((answered & unans).sum()),
        "correct_abstentions": int((~answered & unans).sum()),
        "missed_answers": int((~answered & ~unans).sum()),
        "answered_answerable": int((answered & ~unans).sum()),
    }


def _clip(text: str, n: int = 280) -> str:
    text = str(text or "").replace("\n", " ").strip()
    if len(text) <= n:
        return text
    return text[: n - 3] + "..."


def pick_qualitative_examples(
    conventional: pd.DataFrame,
    verified: pd.DataFrame,
) -> dict:
    merged = conventional.merge(
        verified,
        on="example_id",
        suffixes=("_conv", "_ver"),
    )
    success = merged[
        (~merged["abstained_conv"].astype(bool))
        & (merged["gold_unanswerable_conv"].astype(bool))
        & (merged["abstained_ver"].astype(bool))
    ]
    failure = merged[
        (~merged["gold_unanswerable_conv"].astype(bool))
        & (~merged["abstained_conv"].astype(bool))
        & (merged["abstained_ver"].astype(bool))
    ]

    def pack(row) -> dict:
        return {
            "example_id": row["example_id"],
            "question": _clip(row["question_conv"], 220),
            "gold_unanswerable": bool(row["gold_unanswerable_conv"]),
            "retrieved": _clip(row.get("retrieved_texts_conv", ""), 320),
            "conventional_prediction": _clip(row["prediction_conv"], 220),
            "verified_prediction": _clip(row["prediction_ver"], 220),
            "sufficiency_score": (
                None
                if pd.isna(row.get("sufficiency_score_ver"))
                else float(row["sufficiency_score_ver"])
            ),
        }

    out = {}
    if len(success):
        out["unanswerable_verified_abstains"] = pack(success.iloc[0])
    if len(failure):
        out["answerable_verified_misses"] = pack(failure.iloc[0])
    return out


def write_comparison(
    conventional: pd.DataFrame,
    verified: pd.DataFrame,
    out_dir: Path,
    figure_suffix: str = "",
    extra_report: dict | None = None,
) -> None:
    comparison = compare_systems(conventional, verified)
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
        FIGURES_DIR / f"risk_coverage{figure_suffix}.png",
        conventional_point={
            "coverage": conv_summary["coverage"],
            "false_answer_rate": conv_summary["false_answer_rate"],
        },
    )
    plot_metric_bars(comparison, FIGURES_DIR / f"metric_bars{figure_suffix}.png")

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
    }
    if extra_report:
        report.update(extra_report)
    (out_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(f"Wrote comparison under {out_dir}")


def run_analysis() -> None:
    conventional = load_predictions("conventional_rag")
    verified = load_predictions("evidence_verified_rag")
    write_comparison(conventional, verified, RUNS_DIR / "comparison")


def run_full_experiment(args) -> None:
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
        out_dir = RUNS_DIR / "evidence_verified_rag_lora" if adapter else None
        run_eval(
            system="evidence_verified_rag",
            threshold=args.threshold,
            out_dir=out_dir,
            **shared,
        )

    if not args.skip_analysis:
        conventional = pd.read_csv(RUNS_DIR / "conventional_rag" / "predictions.csv")
        if adapter:
            verified = pd.read_csv(
                RUNS_DIR / "evidence_verified_rag_lora" / "predictions.csv"
            )
            write_comparison(
                conventional,
                verified,
                RUNS_DIR / "comparison_lora",
                figure_suffix="_lora",
                extra_report={"verifier": "lora"},
            )
        else:
            run_analysis()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--system",
        choices=["conventional_rag", "evidence_verified_rag"],
        default=None,
    )
    p.add_argument("--split", default="validation")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--generator-model", default=MODEL_NAME)
    p.add_argument("--verifier-model", default=MODEL_NAME)
    p.add_argument("--verifier-adapter", default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--skip-conventional", action="store_true")
    p.add_argument("--skip-verified", action="store_true")
    p.add_argument("--skip-analysis", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()

    if args.analyze_only:
        run_analysis()
        return

    if args.system:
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
        return

    run_full_experiment(args)


if __name__ == "__main__":
    main()
