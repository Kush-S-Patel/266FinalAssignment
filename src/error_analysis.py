from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from data import iter_qasper_examples
from metrics import normalize_text

ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "outputs" / "runs" / "evidence_verified_rag_lora" / "predictions.csv"
OUT_DIR = ROOT / "reports" / "error_analysis"


def parse_retrieved(row) -> list[str]:
    raw = row.get("retrieved_texts") or ""
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [p.strip() for p in raw.split(" || ") if p.strip()]


def is_float_evidence(text: str) -> bool:
    t = (text or "").strip().upper()
    if t.startswith("FLOAT SELECTED"):
        return True
    if re.match(r"^(TABLE|FIGURE|FIG\.?)\s", t):
        return True
    return False


def evidence_hit(gold_ev: str, retrieved: list[str], min_overlap: float = 0.5) -> bool:
    g = normalize_text(gold_ev)
    g_toks = g.split()
    if len(g_toks) < 4:
        g_raw = re.sub(r"\s+", " ", gold_ev.strip().lower())
        for r in retrieved:
            r_raw = re.sub(r"\s+", " ", r.strip().lower())
            if g_raw and (g_raw in r_raw or r_raw in g_raw):
                return True
        return False
    g_set = set(g_toks)
    for r in retrieved:
        r_toks = normalize_text(r).split()
        if not r_toks:
            continue
        inter = len(g_set & set(r_toks))
        recall = inter / len(g_set)
        if recall >= min_overlap:
            return True
        if g in normalize_text(r):
            return True
    return False


def question_retrieval_stats(gold_evidence: list[str], retrieved: list[str]) -> dict:
    floats = [e for e in gold_evidence if is_float_evidence(e)]
    text_ev = [e for e in gold_evidence if not is_float_evidence(e)]
    if not gold_evidence:
        return {
            "has_gold_evidence": False,
            "n_gold_evidence": 0,
            "n_float_evidence": 0,
            "n_text_evidence": 0,
            "recall_at_5": None,
            "any_text_hit": False,
            "only_float_evidence": False,
        }
    text_hits = [evidence_hit(e, retrieved) for e in text_ev] if text_ev else []
    any_text_hit = any(text_hits) if text_hits else False
    only_float = bool(floats) and not text_ev
    recall = float(any_text_hit) if text_ev else 0.0
    return {
        "has_gold_evidence": True,
        "n_gold_evidence": len(gold_evidence),
        "n_float_evidence": len(floats),
        "n_text_evidence": len(text_ev),
        "recall_at_5": recall,
        "any_text_hit": any_text_hit,
        "only_float_evidence": only_float,
    }


def looks_yes_no_question(q: str) -> bool:
    qn = q.strip().lower()
    return bool(
        re.match(
            r"^(is|are|was|were|do|does|did|can|could|will|would|has|have|had)\b",
            qn,
        )
    ) or qn.startswith("yes or no") or "yes/no" in qn


def answer_in_retrieved(pred: str, retrieved: list[str], min_overlap: float = 0.4) -> bool:
    p_toks = set(normalize_text(pred).split())
    if len(p_toks) < 2:
        p = normalize_text(pred)
        return any(p and p in normalize_text(r) for r in retrieved)
    ctx = set()
    for r in retrieved:
        ctx |= set(normalize_text(r).split())
    if not ctx:
        return False
    return (len(p_toks & ctx) / len(p_toks)) >= min_overlap


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(PRED_PATH)
    examples = {e.example_id: e for e in iter_qasper_examples()}

    rows = []
    for _, row in preds.iterrows():
        eid = str(row["example_id"])
        ex = examples[eid]
        retrieved = parse_retrieved(row)
        stats = question_retrieval_stats(ex.gold_evidence, retrieved)
        answered = not bool(row["abstained"])
        unans = bool(row["gold_unanswerable"])
        bucket = (
            "false_answer"
            if answered and unans
            else "correct_abstention"
            if (not answered) and unans
            else "missed_answer"
            if (not answered) and (not unans)
            else "answered_answerable"
        )
        rows.append(
            {
                "example_id": eid,
                "question": row["question"],
                "gold_unanswerable": unans,
                "gold_answers": row["gold_answers"] if pd.notna(row["gold_answers"]) else "",
                "prediction": row["prediction"],
                "sufficiency_score": row["sufficiency_score"],
                "abstained": bool(row["abstained"]),
                "answer_f1": row["answer_f1"],
                "evidence_precision": row["evidence_precision"],
                "bucket": bucket,
                "yes_no_question": looks_yes_no_question(str(row["question"])),
                "answer_supported_lexically": (
                    answer_in_retrieved(str(row["prediction"]), retrieved)
                    if answered
                    else None
                ),
                "retrieved_preview": " || ".join(r[:240] for r in retrieved[:3]),
                "gold_evidence_preview": " || ".join(
                    (e[:200] for e in ex.gold_evidence[:3])
                ),
                "gold_evidence_floats": " || ".join(
                    e for e in ex.gold_evidence if is_float_evidence(e)
                )[:500],
                **stats,
            }
        )

    df = pd.DataFrame(rows)
    ans = df[~df["gold_unanswerable"]].copy()
    with_ev = ans[ans["has_gold_evidence"] == True]  # noqa: E712
    text_ev_qs = with_ev[with_ev["n_text_evidence"] > 0]
    recall_all_answerable = float(with_ev["recall_at_5"].mean()) if len(with_ev) else None
    recall_text_ev = float(text_ev_qs["recall_at_5"].mean()) if len(text_ev_qs) else None

    false = df[df["bucket"] == "false_answer"].copy()
    missed = df[df["bucket"] == "missed_answer"].copy()
    missed_with_ev = missed[missed["has_gold_evidence"] == True]  # noqa: E712
    missed_bm25_miss = missed_with_ev[
        (missed_with_ev["n_text_evidence"] > 0)
        & (missed_with_ev["any_text_hit"] == False)  # noqa: E712
    ]
    missed_float_only = missed_with_ev[missed_with_ev["only_float_evidence"] == True]  # noqa: E712
    missed_has_float = missed_with_ev[missed_with_ev["n_float_evidence"] > 0]
    missed_retrieved_ok = missed_with_ev[
        (missed_with_ev["n_text_evidence"] > 0)
        & (missed_with_ev["any_text_hit"] == True)  # noqa: E712
    ]

    summary = {
        "n": int(len(df)),
        "false_answers": int(len(false)),
        "missed_answers": int(len(missed)),
        "retrieval_recall_at_5": {
            "answerable_with_any_gold_evidence": {
                "n": int(len(with_ev)),
                "recall": recall_all_answerable,
            },
            "answerable_with_textual_gold_evidence": {
                "n": int(len(text_ev_qs)),
                "recall": recall_text_ev,
            },
            "false_answers_n_a": "unanswerable; gold evidence usually empty",
            "missed_answers_with_textual_gold": {
                "n": int(len(missed_with_ev[missed_with_ev["n_text_evidence"] > 0])),
                "recall": float(
                    missed_with_ev.loc[
                        missed_with_ev["n_text_evidence"] > 0, "recall_at_5"
                    ].mean()
                )
                if len(missed_with_ev[missed_with_ev["n_text_evidence"] > 0])
                else None,
            },
            "answered_answerable_with_textual_gold": {
                "n": int(
                    len(
                        df[
                            (df["bucket"] == "answered_answerable")
                            & (df["n_text_evidence"] > 0)
                        ]
                    )
                ),
                "recall": float(
                    df[
                        (df["bucket"] == "answered_answerable")
                        & (df["n_text_evidence"] > 0)
                    ]["recall_at_5"].mean()
                ),
            },
        },
        "missed_breakdown": {
            "n_missed": int(len(missed)),
            "with_gold_evidence": int(len(missed_with_ev)),
            "bm25_missed_textual_gold": int(len(missed_bm25_miss)),
            "only_float_table_figure_gold": int(len(missed_float_only)),
            "any_float_in_gold": int(len(missed_has_float)),
            "gold_text_in_top5_but_gate_blocked": int(len(missed_retrieved_ok)),
            "no_gold_evidence": int((~missed["has_gold_evidence"]).sum()),
        },
        "false_answer_heuristics": {
            "yes_no_questions": int(false["yes_no_question"].sum()),
            "lexically_supported_in_retrieved": int(
                false["answer_supported_lexically"].fillna(False).sum()
            ),
            "lexically_unsupported_hallucinationish": int(
                (~false["answer_supported_lexically"].fillna(True)).sum()
            ),
        },
    }

    false.to_csv(OUT_DIR / "false_answers.csv", index=False)
    missed.to_csv(OUT_DIR / "missed_answers.csv", index=False)
    missed_bm25_miss.to_csv(OUT_DIR / "missed_bm25_miss.csv", index=False)
    missed_float_only.to_csv(OUT_DIR / "missed_float_only.csv", index=False)
    missed_retrieved_ok.to_csv(OUT_DIR / "missed_gate_overabstain.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    dossiers = []
    for _, r in false.sort_values("sufficiency_score", ascending=False).iterrows():
        eid = r["example_id"]
        pred_row = preds[preds["example_id"] == eid].iloc[0]
        dossiers.append(
            {
                "example_id": eid,
                "question": r["question"],
                "prediction": r["prediction"],
                "sufficiency_score": float(r["sufficiency_score"]),
                "evidence_precision": float(r["evidence_precision"])
                if pd.notna(r["evidence_precision"])
                else None,
                "yes_no_question": bool(r["yes_no_question"]),
                "answer_supported_lexically": bool(r["answer_supported_lexically"]),
                "retrieved_texts": parse_retrieved(pred_row),
                "gold_answers": r["gold_answers"],
            }
        )
    (OUT_DIR / "false_answer_dossiers.json").write_text(
        json.dumps(dossiers, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"\nWrote artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
