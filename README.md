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

python src/run_experiment.py
python src/analyze.py
```

Single-system:

```bash
python src/evaluate.py --system conventional_rag
python src/evaluate.py --system evidence_verified_rag --threshold 0.5
```

Outputs land in `outputs/runs/` and plots in `outputs/figures/`.

## LoRA verifier (GPU recommended)

```bash
source .venv/bin/activate
export PYTHONPATH=src
pip install -r requirements.txt

python src/build_verifier_data.py --split train
python src/train_verifier_lora.py

python src/run_experiment.py --skip-conventional --verifier-adapter outputs/checkpoints/verifier_lora
```

If `outputs/runs/conventional_rag/predictions.csv` is missing, drop `--skip-conventional`. Analysis for the LoRA run writes to `outputs/runs/comparison_lora/`.

## Results (QASPER validation, n=1005, 943 answerable / 62 unanswerable, τ=0.5)

| System | FAR ↓ | Coverage | Answer F1 (answered) | Evidence precision |
|--|--|--|--|--|
| Conventional RAG | 0.532 | 0.833 | 0.230 | 0.751 |
| Evidence-Verified RAG (LoRA) | 0.403 | 0.730 | 0.239 | 0.764 |

FAR −0.129 vs conventional; coverage −0.102. Error buckets: false answers 33→25, correct abstentions 29→37, missed answerable 139→234. Score sweep: τ=0.9 drops FAR to 0.16 at coverage 0.53. Full writeup: **[RESULTS.md](RESULTS.md)** / `reports/`.  
Walkthrough notebook: **[notebooks/evidence_verified_rag_results.ipynb](notebooks/evidence_verified_rag_results.ipynb)**.

## Novelty framing

Not inventing evidence verification. Contribution: measure whether evidence-sufficiency verification improves abstention on scientific QA using QASPER’s annotated unanswerable questions and evidence, under a tightly controlled RAG comparison.

Full spec, metrics, paper outline: **[PAPER_GUIDE.md](PAPER_GUIDE.md)**.
