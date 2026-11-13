from __future__ import annotations

from dataclasses import asdict, dataclass

from config import ABSTAIN_TOKEN, DEFAULT_THRESHOLD, MAX_INPUT_CHARS, TOP_K
from generate import AnswerGenerator
from load_qasper import QasperExample
from metrics import best_answer_f1, evidence_overlap_precision
from retrieve import format_context, retrieve_for_example
from verify import EvidenceVerifier, looks_like_abstention


@dataclass
class Prediction:
    example_id: str
    paper_id: str
    question: str
    system: str
    gold_unanswerable: bool
    gold_answers: list[str]
    retrieved_passage_ids: list[str]
    retrieved_texts: list[str]
    sufficiency_score: float | None
    abstained: bool
    prediction: str
    answer_f1: float
    evidence_precision: float


def _pack(
    example: QasperExample,
    system: str,
    passages,
    prediction: str,
    abstained: bool,
    sufficiency_score: float | None,
) -> Prediction:
    texts = [p.text for p in passages]
    return Prediction(
        example_id=example.example_id,
        paper_id=example.paper_id,
        question=example.question,
        system=system,
        gold_unanswerable=example.unanswerable,
        gold_answers=example.gold_answers,
        retrieved_passage_ids=[p.passage_id for p in passages],
        retrieved_texts=texts,
        sufficiency_score=sufficiency_score,
        abstained=abstained,
        prediction=prediction,
        answer_f1=best_answer_f1(
            ABSTAIN_TOKEN if abstained else prediction,
            example.gold_answers,
        ),
        evidence_precision=evidence_overlap_precision(
            prediction if not abstained else "",
            texts,
        ),
    )


class ConventionalRAG:
    def __init__(self, generator: AnswerGenerator, top_k: int = TOP_K):
        self.generator = generator
        self.top_k = top_k

    def predict(self, example: QasperExample) -> Prediction:
        passages = retrieve_for_example(example, top_k=self.top_k)
        context = format_context(passages, max_chars=MAX_INPUT_CHARS)
        answer = self.generator.generate(example.question, context)
        abstained = looks_like_abstention(answer)
        return _pack(
            example,
            system="conventional_rag",
            passages=passages,
            prediction=answer if not abstained else ABSTAIN_TOKEN,
            abstained=abstained,
            sufficiency_score=None,
        )


class EvidenceVerifiedRAG:
    def __init__(
        self,
        generator: AnswerGenerator,
        verifier: EvidenceVerifier,
        top_k: int = TOP_K,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.generator = generator
        self.verifier = verifier
        self.top_k = top_k
        self.threshold = threshold

    def predict(self, example: QasperExample) -> Prediction:
        passages = retrieve_for_example(example, top_k=self.top_k)
        sufficient, score = self.verifier.is_sufficient(
            example.question,
            passages,
            threshold=self.threshold,
        )
        if not sufficient:
            return _pack(
                example,
                system="evidence_verified_rag",
                passages=passages,
                prediction=ABSTAIN_TOKEN,
                abstained=True,
                sufficiency_score=score,
            )
        context = format_context(passages, max_chars=MAX_INPUT_CHARS)
        answer = self.generator.generate(example.question, context)
        abstained = looks_like_abstention(answer)
        return _pack(
            example,
            system="evidence_verified_rag",
            passages=passages,
            prediction=answer if not abstained else ABSTAIN_TOKEN,
            abstained=abstained,
            sufficiency_score=score,
        )


def prediction_to_row(pred: Prediction) -> dict:
    row = asdict(pred)
    row["gold_answers"] = " || ".join(pred.gold_answers)
    row["retrieved_passage_ids"] = ",".join(pred.retrieved_passage_ids)
    row["retrieved_texts"] = " || ".join(pred.retrieved_texts)
    return row
