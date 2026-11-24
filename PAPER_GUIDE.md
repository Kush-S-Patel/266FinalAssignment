# Evidence-Verified RAG on QASPER — Project Spec & Paper Guide

This document is the source of truth for what this project is, why it exists, how it is implemented, how to evaluate it, and how to turn results into a CS266 final paper. Use it while writing the proposal revision, running experiments, and drafting the final report.

---

## 1. One-sentence pitch

We test whether adding an **evidence-sufficiency verification** step to a retrieval-augmented QA system reduces **unsupported answers** on scientific questions (QASPER), without destroying answer coverage on questions that *are* supported by the retrieved text.

---

## 2. Problem statement

### 2.1 What goes wrong with conventional RAG

A typical RAG pipeline does:

1. Retrieve top-K passages for a question  
2. Prompt an LLM to answer using those passages  

When retrieval returns weak, irrelevant, or incomplete evidence—or when the question is inherently unanswerable from the paper—the generator often still produces a fluent answer. That answer can be **unsupported** (a hallucination relative to the retrieved evidence), which is especially costly in scientific QA.

### 2.2 What we change

We insert a verifier **between retrieval and generation**:

1. Retrieve top-K passages (same as baseline)  
2. Ask: “Is this evidence sufficient to answer the question?”  
3. If **yes** → generate an answer  
4. If **no** → **abstain** (`INSUFFICIENT`)

The only intentional difference vs conventional RAG is that verification / abstention gate.

### 2.3 Why this matters

- Scientific QA is high-stakes: a wrong confident answer is worse than “I don’t know.”  
- QASPER already labels **unanswerable** questions and provides **evidence** annotations, so we can measure false answers and evidence support cleanly.  
- The project targets a **tradeoff** (hallucination ↓ vs coverage ↓), not “highest accuracy wins,” which matches the course emphasis on crisp objectives and analysis.

---

## 3. Hypothesis (write this into the paper almost verbatim)

**Hypothesis.**  
A RAG system equipped with an evidence-sufficiency verification step will produce **fewer unsupported answers on unanswerable QASPER questions** than a conventional RAG system that always generates, while maintaining **comparable answer coverage and answer F1 on answerable questions**.

**Null / failure modes to acknowledge.**  
- Verifier abstains too aggressively → coverage collapses, answer F1 on answerable questions drops.  
- Verifier is weak → false-answer rate barely moves.  
- Generator already abstains often → conventional RAG looks artificially safe.  
- BM25 retrieval is the bottleneck → verification cannot fix missing evidence that was never retrieved.

---

## 4. Novelty framing (critical for grading)

### What we are **not** claiming
- We are not inventing RAG.  
- We are not inventing hallucination detection, uncertainty estimation, or abstention.  
- We are not claiming a new SOTA QA system.

### What we **are** claiming
A **controlled empirical study** of whether **evidence-sufficiency verification** improves **abstention behavior** specifically in **scientific document QA**, using:

- QASPER’s unanswerable labels  
- matched retrieval + generation  
- false-answer rate as the primary objective  
- risk–coverage analysis of the precision/coverage tradeoff  

### Contribution sentence (for Abstract / Intro)
> We investigate whether an evidence-sufficiency gate, placed between retrieval and generation, reduces false answers on unanswerable scientific questions in QASPER under a tightly controlled comparison against conventional RAG.

---

## 5. How this responds to prior proposal feedback

Your earlier Qwen3.5 × ICL × LoRA × multi-dataset proposal was criticized for:

1. Too many combinations → metric tables without a narrative  
2. Fuzzy experimental conditions (“original” vs LoRA proving only that fine-tuning helps)  
3. Missing a sharp “why,” not just “what scored highest”  

This project is designed to fix that:

| Feedback | How this project addresses it |
|----------|-------------------------------|
| Too many axes | One dataset, one generator family/size, two systems |
| Conditions must match the question | Systems identical except verification |
| Need a crisp objective | Primary metric = false-answer rate on unanswerable Qs |
| Need analysis / tradeoffs | Risk–coverage curve; error buckets; qualitative examples |
| Novelty must be honest | Framed as controlled study, not invention of RAG safety |

---

## 6. Related work map (seed citations; expand to ≥4 research papers)

Use these *families* of work. Replace with exact papers you actually read; the course requires research papers (not blog posts) as the four required references.

### 6.1 Retrieval-augmented generation
- Lewis et al., RAG (NeurIPS / related RAG literature)  
- Role: baseline paradigm we build on  

### 6.2 Scientific / document QA & QASPER
- Dasigi et al., **QASPER** (evidence-seeking QA over NLP papers)  
- Role: dataset, unanswerable questions, evidence annotations  

### 6.3 Hallucination / faithfulness / attribution in RAG
- Work on groundedness, attribution, or detecting unsupported generations (e.g., FActScore-style faithfulness, RAGAS-style faithfulness, or ACL/EMNLP papers on hallucination in RAG)  
- Role: situate “unsupported answer” as a known failure mode  

### 6.4 Abstention, selective prediction, and uncertainty
- Selective classification / risk–coverage curves (Geifman & El-Yaniv and follow-ons)  
- LLM abstention / “I don’t know” behavior papers  
- Role: justify measuring the **coverage vs risk** tradeoff instead of accuracy alone  

### 6.5 Evidence sufficiency / NLI-style support checking (optional fifth thread)
- Papers that check whether context entails an answer or is adequate to answer  
- Role: closest technical relatives of your verifier  

**In the paper, for each citation, answer:** What did they do? What limitation remains? What do *we* do differently (domain, metric, controlled A/B, QASPER unanswerables)?

---

## 7. Experimental design

### 7.1 Dataset: QASPER (`allenai/qasper`)

- Domain: questions over NLP research papers  
- We use the **validation** split by default (`config.QASPER_SPLIT`) for development; report **test** for final numbers if compute allows  
- Each example includes:
  - question  
  - gold answers (extractive / free-form / yes-no) when answerable  
  - annotator `unanswerable` flags  
  - evidence / highlighted evidence  
  - paper full text (sections → paragraphs) + abstract  

**Label rule in our code (majority vote):**  
A question is treated as **unanswerable** if more annotators mark it unanswerable than answerable. Otherwise it is answerable and we collect non-empty gold answer strings.

**Why QASPER fits the hypothesis**
- Explicit unanswerable questions → direct false-answer measurement  
- Evidence annotations → qualitative and quantitative support analysis  
- Long scientific documents → retrieval insufficiency is realistic  

### 7.2 Shared components (held constant)

| Component | Setting |
|-----------|---------|
| Retriever | BM25 over paper paragraphs (+ abstract), top-`K` (`TOP_K = 5`) |
| Context packing | Concatenate retrieved passages up to `MAX_INPUT_CHARS = 6000` |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` |
| Decoding | Greedy (`do_sample=False`), `MAX_NEW_TOKENS_ANSWER = 128` |
| Seed | `42` |

### 7.3 System A — Conventional RAG

```
question → BM25 top-K → LLM generate answer → (optional surface abstention if model says insufficient)
```

Even conventional RAG may abstain if the generator voluntarily says it cannot answer; we detect that with surface patterns. That makes the baseline *honest*, not artificially forced to always emit an answer string.

### 7.4 System B — Evidence-Verified RAG

```
question → BM25 top-K → sufficiency verifier (P(yes))
                      ├─ if score ≥ threshold → LLM generate
                      └─ else → abstain (INSUFFICIENT)
```

Verifier model default: **same** instruct model as the generator (`Qwen2.5-1.5B-Instruct`), scoring next-token **yes vs no** probability for “is the evidence sufficient?”

**Threshold:** default `0.5`; sweep `{0.1 … 0.9}` for risk–coverage.

### 7.5 What must stay identical across A and B

- Same questions  
- Same paper corpus / passages  
- Same retriever and `K`  
- Same retrieved passages for a given question (verifier does not re-retrieve)  
- Same generator weights and decoding  
- Same evaluation script / metrics  

**Only difference:** whether generation is gated by the sufficiency score.

This is the methodological answer to “define conditions that match your core question.”

---

## 8. Metrics (crisp objective = 20% of rubric)

### 8.1 Primary metric: False-answer rate (FAR)

\[
\text{FAR} = \frac{\#\{\text{system answered AND gold is unanswerable}\}}{\#\{\text{gold unanswerable}\}}
\]

**Interpretation:** Among questions that should not be answered, how often do we still answer?

**Why this is the right objective for the hypothesis:**  
It directly measures reduction of unsupported answers on unanswerable items.

### 8.2 Secondary metrics

| Metric | Definition | Role |
|--------|------------|------|
| **Coverage** | Fraction of questions where the system does *not* abstain | Detects “abstain on everything” cheat |
| **Answer F1** | Token-level F1 vs best-matching gold answer, on answerable questions (report both: answered-only and all-answerable) | Ensures we didn’t destroy useful answering |
| **Evidence precision** | Fraction of predicted answer tokens that appear in retrieved passage tokens (lexical overlap proxy) | Cheap proxy for “is the answer grounded in retrieved text?” |

### 8.3 Risk–coverage curve (required analysis figure)

Sweep sufficiency threshold τ:

- Higher τ → more abstention → lower coverage, hopefully lower FAR  
- Plot **FAR (risk)** vs **coverage**  

**How to read it**
- A system that abstains always: coverage → 0, FAR → 0 (useless)  
- Conventional RAG: one operating point (no τ), often high coverage + higher FAR  
- Good verified RAG: curve that **dominates** or improves FAR at similar coverage  

This figure is the narrative center of the Results section.

### 8.4 Error buckets (for Discussion)

| Bucket | Meaning |
|--------|---------|
| False answers | Answered + gold unanswerable |
| Correct abstentions | Abstained + gold unanswerable |
| Missed answers | Abstained + gold answerable |
| Answered answerable | Answered + gold answerable |

Your story should be: verified RAG moves mass from **false answers** into **correct abstentions**, without creating too many **missed answers**.

---

## 9. Implementation map (code → paper Methods)

| Module | Responsibility | Mention in paper as |
|--------|----------------|---------------------|
| `src/load_qasper.py` | Load HF QASPER; flatten paragraphs; majority unanswerable; gold answers/evidence | Dataset preprocessing |
| `src/retrieve.py` | BM25 per paper; format context | Sparse retrieval |
| `src/generate.py` | Instruct LM answer generation | Generator |
| `src/verify.py` | Yes/no sufficiency scoring; abstention detectors | Evidence-sufficiency verifier |
| `src/pipelines.py` | Conventional vs verified pipelines | Systems A/B |
| `src/metrics.py` | F1, FAR, coverage, evidence precision, risk–coverage | Evaluation |
| `src/evaluate.py` | Run one system → `predictions.csv` + `summary.json` | Experiment runner |
| `src/analyze.py` | Compare systems; plots; `analysis_report.json` | Analysis |
| `src/run_experiment.py` | End-to-end A + B + analysis | Reproducibility |
| `src/config.py` | All shared hyperparameters | Hyperparameters table |

**Outputs**
- `outputs/runs/conventional_rag/`  
- `outputs/runs/evidence_verified_rag/`  
- `outputs/runs/comparison/metrics_comparison.csv`  
- `outputs/runs/comparison/risk_coverage_curve.csv`  
- `outputs/figures/risk_coverage.png`  
- `outputs/figures/metric_bars.png`  

---

## 10. How to run (for Reproducibility subsection)

```bash
pip install -r requirements.txt
python src/load_qasper.py
python src/run_experiment.py --max-examples 50          # pilot
python src/run_experiment.py                            # fuller val run
python src/analyze.py                                   # if evals already done
```

Single-system:

```bash
python src/evaluate.py --system conventional_rag --max-examples 50
python src/evaluate.py --system evidence_verified_rag --max-examples 50 --threshold 0.5
```

Note: `datasets` must be `<3` because QASPER still uses a dataset script on Hugging Face.

---

## 11. Suggested paper outline (4–6 pages)

### Abstract (~150 words)
Problem (RAG hallucinates when evidence is insufficient) → method (sufficiency gate) → setting (QASPER, matched RAG) → main finding (FAR / coverage tradeoff) → takeaway.

### 1. Introduction
- Motivation: unsupported scientific answers  
- Gap: many RAG papers optimize answer accuracy; fewer isolate abstention under matched retrieval  
- Hypothesis  
- Contributions (3 bullets): controlled A/B; FAR + risk–coverage on QASPER; analysis of error modes  

### 2. Related Work
- RAG  
- QASPER / scientific QA  
- Hallucination & faithfulness  
- Abstention / selective prediction  
End each paragraph with “we differ by …”

### 3. Methods
- Task definition  
- Conventional RAG  
- Evidence-verified RAG (verifier prompt + score + threshold)  
- Implementation details (model, K, decoding)  

### 4. Experimental Setup
- Dataset stats (answerable vs unanswerable counts)  
- Metrics definitions  
- Controlled comparison checklist  
- Compute notes (GPU/CPU, sample size)  

### 5. Results
- Main table: FAR, coverage, answer F1, evidence precision for A vs B  
- Figure: risk–coverage curve  
- Figure: metric bars  
- Optional: threshold sensitivity table  

### 6. Analysis / Discussion (**this is where grades are won**)
- Error bucket shifts  
- Qualitative examples:
  - unanswerable + conventional fabricates; verified abstains  
  - answerable + verified wrongly abstains (failure)  
  - retrieval returned wrong paragraphs → both systems fail for different reasons  
- Does the pattern match literature (overconfident generators; abstention–coverage tradeoff)?  
- Limitations: BM25 only; lexical evidence precision; same small model for verify+generate; English scientific papers only; verifier may share generator biases  

### 7. Conclusion
- Restate finding relative to hypothesis  
- Practical implication: prefer abstention in scientific RAG when evidence is weak  
- Future work: denser retrievers; separate NLI verifier; calibration; human eval of abstentions  

---

## 12. Tables & figures to prepare

### Table 1 — Dataset statistics
Split, #questions, #answerable, #unanswerable, mean passages/paper.

### Table 2 — Main results
Rows: Conventional RAG, Evidence-Verified RAG (τ=0.5).  
Columns: FAR ↓, Coverage, Answer F1 (answerable), Evidence precision.

### Table 3 — Error buckets
False answers / correct abstentions / missed answers / answered answerable.

### Figure 1 — Risk–coverage curve
FAR vs coverage as τ varies (verified RAG). Mark conventional RAG as a single point if possible.

### Figure 2 — Qualitative example panel
Side-by-side question, top retrieved snippets, conventional answer, verified decision+answer.

---

## 13. Result interpretation cheat sheet

| Outcome | What to write |
|---------|----------------|
| FAR ↓, coverage ≈ same, F1 ≈ same | Strong support for hypothesis |
| FAR ↓, coverage ↓ moderately, F1 on answered answerable stable | Support with tradeoff; lean on risk–coverage |
| FAR ↓ only because coverage collapses | Reject “useful improvement”; discuss over-abstention |
| FAR unchanged | Verifier failed; analyze score distributions on unanswerable vs answerable |
| Evidence precision ↑ with verified RAG | Suggests answered cases are better grounded (secondary support) |

Always compare against the **baseline operating point**, not against a hypothetical perfect system.

---

## 14. Proposal text you can adapt (≈250 words)

**What we plan to do.**  
We will evaluate whether an evidence-sufficiency verification step reduces unsupported answers in retrieval-augmented scientific question answering. We compare two systems on QASPER that share the same BM25 retriever, the same retrieved passages, and the same instruction-tuned generator (`Qwen2.5-1.5B-Instruct`). Conventional RAG always generates an answer from retrieved paragraphs. Evidence-Verified RAG first estimates whether the retrieved evidence is sufficient; if not, it abstains.

**Why it matters / why it’s hard.**  
Fluent LMs often answer even when evidence is missing, which is dangerous in scientific settings. The difficulty is not only detecting bad answers after the fact, but deciding *before generation* whether retrieval provided enough support—while avoiding abstaining on every hard question.

**Data.**  
QASPER (validation/test): questions over NLP papers with answerable/unanswerable labels and evidence annotations.

**Algorithms.**  
BM25 retrieval; generative QA with an instruct LM; a yes/no evidence-sufficiency verifier using next-token likelihoods; thresholded abstention. Implementation via Hugging Face Transformers and standard Python retrieval utilities.

**Evaluation.**  
Primary metric: false-answer rate on unanswerable questions. Secondary: coverage, answer token-F1 on answerable questions, lexical evidence precision, and a risk–coverage curve over verifier thresholds.

**Novelty.**  
We do not claim to invent evidence verification. We contribute a controlled study of whether sufficiency gating improves abstention behavior on scientific QA with QASPER’s unanswerable questions.

*(Add ≥4 research paper references: QASPER; RAG; hallucination/faithfulness; abstention/selective prediction.)*

---

## 15. Presentation outline (~6 minutes)

1. **Hook (30s):** RAG can sound right while being unsupported  
2. **Hypothesis (30s):** sufficiency gate → fewer false answers  
3. **Design (60s):** one slide showing A vs B; emphasize matched retrieval/generation  
4. **Metrics (45s):** FAR primary; coverage prevents cheating; risk–coverage  
5. **Results (90s):** main table + risk–coverage figure  
6. **Analysis (60s):** one success + one failure example  
7. **Takeaway (30s):** controlled abstention helps when evidence is insufficient  

---

## 16. Limitations to state honestly

- Sparse BM25 retrieval may miss semantically relevant evidence.  
- Evidence precision is a **lexical** proxy, not full factual entailment.  
- Verifier and generator are the same small model → correlated errors.  
- Unanswerable labels use majority vote over annotators; ties/disagreement exist.  
- Pilot runs with `--max-examples` are for debugging; final claims need the full split.  
- No human evaluation of abstention quality beyond QASPER labels.

---

## 17. Stretch goals (only after the main A/B works)

1. Dense retriever (e.g., sentence-transformers) with the **same** verification gate  
2. Separate NLI / smaller classifier verifier vs LLM verifier  
3. Oracle retrieval upper bound (gold evidence passages) to separate retrieval error from verification error  
4. Calibration plot: sufficiency score vs empirical answerability  
5. Test-set final numbers + confidence intervals / bootstrap  

Do **not** expand to many model sizes until the narrative for one model is solid—that was the failure mode of the previous proposal.

---

## 18. Rubric self-check

| Rubric theme | Where this project earns it |
|--------------|-----------------------------|
| Overall themes / novelty | Controlled sufficiency-gated RAG study on QASPER unanswerables |
| Crisp objective | FAR + coverage constraint + risk–coverage |
| Clear baseline | Conventional RAG with identical retrieval/generation |
| Methodology & analysis | Error buckets, qualitative cases, threshold sweeps |
| Technical communication | Figures from `analyze.py`; Methods mirror code |

**Success criterion for the project (not for “solved science”):**  
You can show a clear, honest comparison of FAR and coverage between A and B, explain *why* the difference happens with examples, and relate it to prior work on faithfulness and abstention.

---

## 19. Glossary

| Term | Meaning here |
|------|----------------|
| Abstain | System refuses to answer (`INSUFFICIENT`) |
| False answer | Any non-abstaining prediction on a gold-unanswerable question |
| Coverage | Share of questions with a non-abstaining prediction |
| Sufficiency score | Verifier’s P(yes) that evidence can support an answer |
| Conventional RAG | Retrieve → generate |
| Evidence-Verified RAG | Retrieve → verify → generate or abstain |

---

## 20. File checklist before final submission

- [ ] Full (or agreed) QASPER split evaluated for both systems  
- [ ] `metrics_comparison.csv` and risk–coverage figure in the paper  
- [ ] At least 2 qualitative examples in Discussion  
- [ ] ≥4 research paper citations, each clearly used  
- [ ] Limitations section  
- [ ] Code + `README.md` + this guide in the repo  
- [ ] Hyperparameters listed (`K`, model id, threshold, decoding)  
)