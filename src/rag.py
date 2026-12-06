from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import Passage, QasperExample, format_context, retrieve_for_example
from metrics import best_answer_f1, evidence_overlap_precision, looks_like_abstention

ABSTAIN_TOKEN = "INSUFFICIENT"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 5
MAX_INPUT_CHARS = 6000
MAX_NEW_TOKENS_ANSWER = 128
DEFAULT_THRESHOLD = 0.5


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def load_causal_lm(model_name: str):
    device = pick_device()
    dtype = pick_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def build_verifier_user_prompt(question: str, context: str) -> str:
    context = context[:MAX_INPUT_CHARS]
    return (
        "Decide whether the evidence is sufficient to answer the question.\n"
        "Reply with only yes or no.\n\n"
        f"Evidence:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Is the evidence sufficient to answer the question?"
    )


def build_verifier_chat_text(tokenizer, question: str, context: str) -> str:
    user = build_verifier_user_prompt(question, context)
    messages = [
        {
            "role": "system",
            "content": "You are an evidence-sufficiency checker. Answer only yes or no.",
        },
        {"role": "user", "content": user},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return user + "\nAnswer:"


class AnswerGenerator:
    def __init__(self, model_name: str = MODEL_NAME, shared=None):
        self.model_name = model_name
        if shared is not None:
            self.tokenizer, self.model, self.device = shared
        else:
            self.tokenizer, self.model, self.device = load_causal_lm(model_name)

    def _chat(self, user_prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer scientific questions using only the provided evidence. "
                    "Be concise. If the evidence does not contain the answer, say "
                    '"INSUFFICIENT".'
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return user_prompt + "\nAnswer:"

    @torch.inference_mode()
    def generate(self, question: str, context: str) -> str:
        context = context[:MAX_INPUT_CHARS]
        user_prompt = (
            f"Evidence:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the evidence above."
        )
        text = self._chat(user_prompt)
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS_ANSWER,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen = out[0, enc["input_ids"].shape[-1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


class EvidenceVerifier:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        shared=None,
        adapter_path: str | Path | None = None,
    ):
        self.model_name = model_name
        self.adapter_path = Path(adapter_path) if adapter_path else None
        if shared is not None and self.adapter_path is None:
            self.tokenizer, self.model, self.device = shared
        else:
            self.tokenizer, self.model, self.device = load_causal_lm(model_name)
            if self.adapter_path is not None:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(self.adapter_path),
                )
                self.model.to(self.device)
                self.model.eval()
        self.yes_ids = self._token_ids("yes")
        self.no_ids = self._token_ids("no")

    def _token_ids(self, word: str) -> list[int]:
        variants = {word, word.capitalize(), f" {word}", f" {word.capitalize()}"}
        ids = []
        for v in variants:
            enc = self.tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        out = []
        seen = set()
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        if not out:
            enc = self.tokenizer.encode(word, add_special_tokens=False)
            if enc:
                out.append(enc[0])
        return out

    @torch.inference_mode()
    def score_sufficiency(self, question: str, passages: list[Passage]) -> float:
        context = format_context(passages)
        text = build_verifier_chat_text(self.tokenizer, question, context)
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc).logits
        last = enc["attention_mask"].sum(dim=1) - 1
        next_logits = logits[0, last[0], :]
        yes_logit = torch.stack([next_logits[i] for i in self.yes_ids]).max()
        no_logit = torch.stack([next_logits[i] for i in self.no_ids]).max()
        probs = F.softmax(torch.stack([yes_logit, no_logit]), dim=0)
        return float(probs[0].item())

    def is_sufficient(
        self,
        question: str,
        passages: list[Passage],
        threshold: float = DEFAULT_THRESHOLD,
    ) -> tuple[bool, float]:
        score = self.score_sufficiency(question, passages)
        return score >= threshold, score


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
