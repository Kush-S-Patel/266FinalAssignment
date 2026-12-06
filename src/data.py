from __future__ import annotations

import re
from dataclasses import dataclass, field

from datasets import load_dataset
from rank_bm25 import BM25Okapi

QASPER_DATASET = "allenai/qasper"
QASPER_SPLIT = "validation"


@dataclass
class Passage:
    passage_id: str
    text: str
    section: str = ""


@dataclass
class QasperExample:
    example_id: str
    paper_id: str
    question: str
    gold_answers: list[str]
    unanswerable: bool
    gold_evidence: list[str] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)


def _flatten_paragraphs(full_text: dict) -> list[Passage]:
    passages: list[Passage] = []
    sections = full_text.get("section_name") or []
    paragraphs = full_text.get("paragraphs") or []
    for s_idx, (section, paras) in enumerate(zip(sections, paragraphs)):
        if not paras:
            continue
        for p_idx, para in enumerate(paras):
            text = (para or "").strip()
            if not text:
                continue
            passages.append(
                Passage(
                    passage_id=f"s{s_idx}_p{p_idx}",
                    text=text,
                    section=section or "",
                )
            )
    return passages


def _annotation_answers(ann: dict) -> tuple[list[str], list[str], bool]:
    if bool(ann.get("unanswerable")):
        return [], [], True

    answers: list[str] = []
    yes_no = ann.get("yes_no")
    if yes_no is not None and str(yes_no).strip() and str(yes_no).lower() != "none":
        answers.append(str(yes_no).strip())

    ff = (ann.get("free_form_answer") or "").strip()
    if ff:
        answers.append(ff)

    spans = ann.get("extractive_spans") or []
    span_text = " ".join(s.strip() for s in spans if s and str(s).strip())
    if span_text:
        answers.append(span_text)

    evidence = [str(e).strip() for e in (ann.get("evidence") or []) if e and str(e).strip()]
    highlighted = [
        str(e).strip()
        for e in (ann.get("highlighted_evidence") or [])
        if e and str(e).strip()
    ]
    return answers, evidence + highlighted, False


def _extract_from_answer_list(answer_list: list) -> tuple[list[str], bool, list[str]]:
    if not answer_list:
        return [], True, []

    gold_answers: list[str] = []
    gold_evidence: list[str] = []
    unans_votes = 0
    answerable_votes = 0

    for ann in answer_list:
        if not isinstance(ann, dict):
            continue
        answers, evidence, is_unans = _annotation_answers(ann)
        if is_unans:
            unans_votes += 1
            continue
        answerable_votes += 1
        gold_answers.extend(answers)
        gold_evidence.extend(evidence)

    total = unans_votes + answerable_votes
    unanswerable = total > 0 and unans_votes > answerable_votes
    if unanswerable:
        return [], True, gold_evidence

    dedup_answers = []
    seen = set()
    for a in gold_answers:
        key = re.sub(r"\s+", " ", a.strip().lower())
        if key and key not in seen:
            seen.add(key)
            dedup_answers.append(a.strip())

    if not dedup_answers and unans_votes > 0 and answerable_votes == 0:
        return [], True, gold_evidence

    return dedup_answers, False, gold_evidence


def _extract_answers(answers_field) -> tuple[list[str], bool, list[str]]:
    if isinstance(answers_field, list):
        return _extract_from_answer_list(answers_field)
    if isinstance(answers_field, dict):
        if "answer" in answers_field:
            return _extract_answers(answers_field["answer"])
        return _extract_from_answer_list([answers_field])
    return [], True, []


def _row_to_examples(row) -> list[QasperExample]:
    paper_id = row.get("id") or ""
    abstract = (row.get("abstract") or "").strip()
    passages = _flatten_paragraphs(row.get("full_text") or {})
    if abstract:
        passages = [
            Passage(passage_id="abstract", text=abstract, section="Abstract")
        ] + passages

    qas = row.get("qas") or {}
    questions = qas.get("question") or []
    question_ids = qas.get("question_id") or []
    answers_list = qas.get("answers") or []
    examples: list[QasperExample] = []

    for qi, question in enumerate(questions):
        qid = question_ids[qi] if qi < len(question_ids) else f"{paper_id}_q{qi}"
        ans_entry = answers_list[qi] if qi < len(answers_list) else {}
        if isinstance(ans_entry, dict) and "answer" in ans_entry:
            gold_answers, unanswerable, gold_evidence = _extract_answers(
                ans_entry["answer"]
            )
        else:
            gold_answers, unanswerable, gold_evidence = _extract_answers(ans_entry)

        examples.append(
            QasperExample(
                example_id=str(qid),
                paper_id=str(paper_id),
                question=str(question).strip(),
                gold_answers=gold_answers,
                unanswerable=unanswerable,
                gold_evidence=gold_evidence,
                passages=passages,
            )
        )
    return examples


def _stratified_take(
    examples: list[QasperExample],
    max_examples: int,
) -> list[QasperExample]:
    unans = [e for e in examples if e.unanswerable]
    ans = [e for e in examples if not e.unanswerable]
    if not examples or max_examples <= 0:
        return []
    target_unans = max(1, round(max_examples * (len(unans) / len(examples))))
    target_unans = min(len(unans), max(min(10, len(unans)), target_unans))
    target_unans = min(target_unans, max_examples)
    take_unans = unans[:target_unans]
    take_ans = ans[: max_examples - len(take_unans)]
    out = take_unans + take_ans
    return out[:max_examples]


def iter_qasper_examples(
    split: str = QASPER_SPLIT,
    max_examples: int | None = None,
) -> list[QasperExample]:
    ds = load_dataset(QASPER_DATASET, split=split)
    examples: list[QasperExample] = []
    for row in ds:
        examples.extend(_row_to_examples(row))
    if max_examples is not None:
        return _stratified_take(examples, max_examples)
    return examples


def summarize_split(examples: list[QasperExample]) -> dict:
    n = len(examples)
    n_unans = sum(1 for e in examples if e.unanswerable)
    return {
        "n_examples": n,
        "n_answerable": n - n_unans,
        "n_unanswerable": n_unans,
        "unanswerable_rate": (n_unans / n) if n else 0.0,
        "mean_passages": (sum(len(e.passages) for e in examples) / n) if n else 0.0,
    }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class PaperBM25Retriever:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self._corpus = [_tokenize(p.text) for p in passages]
        self._bm25 = BM25Okapi(self._corpus) if passages else None

    def retrieve(self, query: str, top_k: int = 5) -> list[Passage]:
        if not self.passages or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(self.passages, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [p for p, _ in ranked[:top_k]]


def retrieve_for_example(example: QasperExample, top_k: int = 5) -> list[Passage]:
    return PaperBM25Retriever(example.passages).retrieve(example.question, top_k=top_k)


def format_context(passages: list[Passage], max_chars: int = 6000) -> str:
    chunks = []
    used = 0
    for i, p in enumerate(passages, start=1):
        header = f"[{i}] {p.section}".strip()
        block = f"{header}\n{p.text}".strip()
        if used + len(block) + 2 > max_chars:
            remaining = max_chars - used - 2
            if remaining > 50:
                chunks.append(block[:remaining])
            break
        chunks.append(block)
        used += len(block) + 2
    return "\n\n".join(chunks)


if __name__ == "__main__":
    import json

    ex = iter_qasper_examples(max_examples=50)
    print(json.dumps(summarize_split(ex), indent=2))
    a = next(e for e in ex if not e.unanswerable)
    print("answerable:", a.question[:80], "|", a.gold_answers[:1])
    u = next((e for e in ex if e.unanswerable), None)
    if u:
        print("unanswerable:", u.question[:80])
