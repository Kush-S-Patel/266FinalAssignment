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
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.11/3.12 (3.14 breaks `datasets` + pickle).

## Run

```bash
source .venv/bin/activate
export PYTHONPATH=src

python src/load_qasper.py

python src/run_experiment.py --max-examples 80
python src/analyze.py
```

Single-system:

```bash
python src/evaluate.py --system conventional_rag --max-examples 80
python src/evaluate.py --system evidence_verified_rag --max-examples 80 --threshold 0.5
```

Outputs land in `outputs/runs/` and plots in `outputs/figures/`.

## Pilot results (validation, n=80, τ=0.5)

| System | FAR ↓ | Coverage | Answer F1 (answered) | Evidence precision |
|--|--|--|--|--|
| Conventional RAG | 0.80 | 0.84 | 0.23 | 0.68 |
| Evidence-Verified RAG | 0.70 | 0.81 | 0.23 | 0.69 |

Error buckets shift from false answers (8→7) into correct abstentions (2→3), with one extra missed answerable. Raising τ to 0.9 drops FAR to 0.40 at coverage 0.59 (see `outputs/figures/risk_coverage.png`).

## Novelty framing

Not inventing evidence verification. Contribution: measure whether evidence-sufficiency verification improves abstention on scientific QA using QASPER’s annotated unanswerable questions and evidence, under a tightly controlled RAG comparison.

Full spec, metrics, paper outline: **[PAPER_GUIDE.md](PAPER_GUIDE.md)**.
