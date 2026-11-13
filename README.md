# Evidence-Verified RAG on QASPER

**Hypothesis:** A RAG system with an evidence-sufficiency verification step produces fewer unsupported answers on QASPER than conventional RAG, while keeping comparable coverage/accuracy on answerable questions.

## Controlled comparison

| | Conventional RAG | Evidence-Verified RAG |
|--|--|--|
| Dataset | QASPER | QASPER |
| Retriever | BM25 top-K over paper passages | same |
| Generator | same instruct LM | same |
| Retrieved passages | same top-K | same top-K |
| Difference | generate always | verify sufficiency → answer or abstain |

Primary metric: **false-answer rate** on unanswerable questions.  
Also report coverage, answer F1, evidence precision, and a **risk–coverage curve**.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/load_qasper.py

python src/run_experiment.py --max-examples 50

python src/evaluate.py --system conventional_rag --max-examples 50
python src/evaluate.py --system evidence_verified_rag --max-examples 50 --threshold 0.5
python src/analyze.py
```

Outputs land in `outputs/runs/` and plots in `outputs/figures/`.

## Novelty framing (for the writeup)

Not inventing evidence verification. Contribution: measure whether evidence-sufficiency verification improves abstention on scientific QA using QASPER’s annotated unanswerable questions and evidence, under a tightly controlled RAG comparison.

For the full project spec, hypothesis language, related-work map, metrics definitions, paper outline, and proposal draft, see **[PAPER_GUIDE.md](PAPER_GUIDE.md)**.
