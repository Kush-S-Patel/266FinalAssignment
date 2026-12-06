from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np
import pandas as pd

ABSTAIN_TOKEN = "INSUFFICIENT"


def looks_like_abstention(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    if ABSTAIN_TOKEN.lower() in t:
        return True
    patterns = [
        r"\bi don'?t know\b",
        r"\bcannot be answered\b",
        r"\bcan'?t be answered\b",
        r"\binsufficient\b",
        r"\bnot enough (information|evidence)\b",
        r"\bno (information|evidence)\b",
        r"\bunanswerable\b",
    ]
    return any(re.search(p, t) for p in patterns)


def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_text(pred).split()
    gold_toks = normalize_text(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def best_answer_f1(pred: str, gold_answers: list[str]) -> float:
    if looks_like_abstention(pred):
        return 0.0 if gold_answers else 1.0
    if not gold_answers:
        return 0.0
    return max(token_f1(pred, g) for g in gold_answers)


def evidence_overlap_precision(pred: str, retrieved_texts: list[str]) -> float:
    if looks_like_abstention(pred) or not pred.strip():
        return float("nan")
    pred_toks = set(normalize_text(pred).split())
    if not pred_toks:
        return float("nan")
    ctx_toks = set()
    for t in retrieved_texts:
        ctx_toks.update(normalize_text(t).split())
    if not ctx_toks:
        return 0.0
    return len(pred_toks & ctx_toks) / len(pred_toks)


def summarize_predictions(df: pd.DataFrame) -> dict:
    answered = ~df["abstained"].astype(bool)
    unans = df["gold_unanswerable"].astype(bool)

    n = len(df)
    n_answered = int(answered.sum())
    coverage = float(answered.mean()) if n else 0.0

    false_answers = answered & unans
    n_unans = int(unans.sum())
    false_answer_rate = (
        float(false_answers.sum() / n_unans) if n_unans else float("nan")
    )

    ans_mask = (~unans) & answered
    answer_f1 = (
        float(df.loc[ans_mask, "answer_f1"].mean())
        if ans_mask.any()
        else float("nan")
    )
    answer_f1_all_answerable = (
        float(df.loc[~unans, "answer_f1"].mean()) if (~unans).any() else float("nan")
    )

    ev = df.loc[answered, "evidence_precision"].dropna()
    evidence_precision = float(ev.mean()) if len(ev) else float("nan")

    return {
        "n": n,
        "n_answerable": int((~unans).sum()),
        "n_unanswerable": n_unans,
        "coverage": coverage,
        "n_answered": n_answered,
        "false_answer_rate": false_answer_rate,
        "answer_f1_on_answered_answerable": answer_f1,
        "answer_f1_on_all_answerable": answer_f1_all_answerable,
        "evidence_precision": evidence_precision,
        "abstain_rate": float((~answered).mean()) if n else 0.0,
    }


def risk_coverage_curve(
    df: pd.DataFrame,
    score_col: str = "sufficiency_score",
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    rows = []
    for thr in thresholds:
        if score_col in df.columns and df[score_col].notna().any():
            answered = df[score_col] >= thr
        else:
            answered = ~df["abstained"].astype(bool)
        tmp = df.copy()
        tmp["abstained"] = ~answered
        tmp.loc[tmp["abstained"], "answer_f1"] = tmp.loc[tmp["abstained"]].apply(
            lambda r: 1.0 if r["gold_unanswerable"] else 0.0,
            axis=1,
        )
        summary = summarize_predictions(tmp)
        rows.append(
            {
                "threshold": thr,
                "coverage": summary["coverage"],
                "false_answer_rate": summary["false_answer_rate"],
                "answer_f1_on_answered_answerable": summary[
                    "answer_f1_on_answered_answerable"
                ],
                "evidence_precision": summary["evidence_precision"],
            }
        )
    return pd.DataFrame(rows)
