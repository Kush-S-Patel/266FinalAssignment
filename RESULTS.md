# Results: Evidence-Verified RAG with LoRA Sufficiency Verifier

## Setup

| Item | Value |
|--|--|
| Dataset | QASPER validation |
| N | 1005 questions (943 answerable / 62 unanswerable) |
| Retriever | BM25, top-K = 5 |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` (greedy) |
| Verifier base | `Qwen/Qwen2.5-1.5B-Instruct` |
| Verifier adapter | LoRA r=16, α=32, dropout=0.05 on q/k/v/o |
| Train data | 1084 labeled sufficiency examples from QASPER train (542 pos / 542 neg) |
| Train recipe | 2 epochs, lr=2e-4, batch=1, grad_accum=8, max_len=1536, device=CUDA |
| Default threshold τ | 0.5 |

Train mean loss: epoch 1 ≈ 0.95 → epoch 2 ≈ 0.37 (`reports/train_meta.json`).

Systems compared under matched retrieval/generation; only the LoRA sufficiency gate differs.

## Main comparison (τ = 0.5)

| System | FAR ↓ | Coverage | Answer F1 (answered answerable) | Evidence precision | Abstain rate |
|--|--|--|--|--|--|
| Conventional RAG | 0.532 | 0.833 | 0.230 | 0.751 | 0.167 |
| Evidence-Verified RAG (LoRA) | **0.403** | 0.730 | **0.239** | **0.764** | 0.270 |

Absolute changes (LoRA − conventional):

- FAR: **−0.129** (relative −24.2%)
- Coverage: −0.102
- Answer F1 on answered answerable: +0.009
- Evidence precision: +0.013

Primary hypothesis support: false answers on unanswerable questions drop substantially. Coverage falls as expected from abstention. When the system does answer answerable questions, F1 and evidence precision are slightly higher.

## Error buckets

| Bucket | Conventional | LoRA-verified |
|--|--|--|
| False answers | 33 | 25 |
| Correct abstentions | 29 | 37 |
| Missed answers (abstain on answerable) | 139 | 234 |
| Answered answerable | 804 | 709 |

The gate moves mass from false answers into correct abstentions, at the cost of more missed answerable questions.

## Risk–coverage (sufficiency-score sweep)

Score-only gating curve (`reports/risk_coverage_curve.csv`; figure `reports/risk_coverage_lora.png`):

| τ | Coverage | FAR |
|--|--|--|
| 0.1 | 0.917 | 0.726 |
| 0.3 | 0.838 | 0.565 |
| 0.5 | 0.790 | 0.500 |
| 0.7 | 0.699 | 0.387 |
| 0.9 | 0.534 | 0.161 |

Higher τ lowers FAR further but cuts coverage. Operating-point FAR in the main table (0.403) can be lower than the score-only τ=0.5 curve point because the generator may still abstain after the verifier passes.

## Qualitative examples

**Success (unanswerable; conventional answers, LoRA abstains)**  
Question: “What is the interannotator agreement for the human evaluation?”  
Conventional: fabricates an agreement narrative from unrelated human-eval text.  
LoRA-verified: `INSUFFICIENT` (score ≈ 0.41).

**Failure (answerable; LoRA over-abstains)**  
Question: “What crowdsourcing platform is used?”  
Conventional: “Amazon Mechanical Turk”.  
LoRA-verified: `INSUFFICIENT` (score ≈ 0.47).

## Comparison to frozen verifier (prior README run)

| Verifier | FAR | Coverage |
|--|--|--|
| Frozen (no LoRA) | 0.484 | 0.800 |
| LoRA-tuned | 0.403 | 0.730 |

LoRA training improves the primary metric versus the frozen verifier, with a larger coverage tradeoff.

## Takeaways for the paper

1. Evidence-sufficiency gating reduces unsupported answers under a controlled RAG comparison.
2. The gain is a risk–coverage tradeoff, not free accuracy.
3. LoRA on the verifier strengthens abstention vs a frozen instruct model.
4. Remaining errors are mostly over-abstention on answerable items and residual false answers when retrieval/context looks plausible.

## Artifacts

- `reports/metrics_comparison.csv`
- `reports/risk_coverage_curve.csv`
- `reports/analysis_report.json`
- `reports/risk_coverage_lora.png`
- `reports/metric_bars_lora.png`
- `reports/train_meta.json`
- Full predictions under `outputs/runs/` (local only; gitignored)
