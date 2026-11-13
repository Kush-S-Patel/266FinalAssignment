from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from load_qasper import Passage, QasperExample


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
    retriever = PaperBM25Retriever(example.passages)
    return retriever.retrieve(example.question, top_k=top_k)


def format_context(passages: list[Passage], max_chars: int = 6000) -> str:
    chunks: list[str] = []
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
