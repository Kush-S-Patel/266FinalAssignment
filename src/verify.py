from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel

from config import (
    ABSTAIN_TOKEN,
    DEFAULT_THRESHOLD,
    VERIFIER_MODEL,
)
from load_qasper import Passage
from model_utils import load_causal_lm
from retrieve import format_context
from verifier_prompt import build_verifier_chat_text


class EvidenceVerifier:
    def __init__(
        self,
        model_name: str = VERIFIER_MODEL,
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
        ids: list[int] = []
        for v in variants:
            enc = self.tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        seen = set()
        out = []
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        if not out:
            enc = self.tokenizer.encode(word, add_special_tokens=False)
            if enc:
                out.append(enc[0])
        return out

    def _prompt(self, question: str, context: str) -> str:
        return build_verifier_chat_text(self.tokenizer, question, context)

    @torch.inference_mode()
    def score_sufficiency(self, question: str, passages: list[Passage]) -> float:
        context = format_context(passages)
        text = self._prompt(question, context)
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
