from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURES_DIR, RUNS_DIR, SUFFICIENCY_THRESHOLDS
from metrics import risk_coverage_curve, summarize_predictions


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


def run_analysis() -> None:
    conventional = load_predictions("conventional_rag")
    verified = load_predictions("evidence_verified_rag")

    comparison = compare_systems(conventional, verified)
    out_dir = RUNS_DIR / "comparison"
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
        FIGURES_DIR / "risk_coverage.png",
        conventional_point={
            "coverage": conv_summary["coverage"],
            "false_answer_rate": conv_summary["false_answer_rate"],
        },
    )
    plot_metric_bars(comparison, FIGURES_DIR / "metric_bars.png")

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
    (out_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print("\nWrote:")
    print(f"  {out_dir / 'metrics_comparison.csv'}")
    print(f"  {out_dir / 'risk_coverage_curve.csv'}")
    print(f"  {out_dir / 'analysis_report.json'}")
    print(f"  {FIGURES_DIR / 'risk_coverage.png'}")
    print(f"  {FIGURES_DIR / 'metric_bars.png'}")


def main() -> None:
    argparse.ArgumentParser().parse_args()
    run_analysis()


if __name__ == "__main__":
    main()
