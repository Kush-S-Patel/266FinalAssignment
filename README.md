# Moral training → fairness, by model size

NLP experiment for CS266:

1. Teach a model to judge right vs wrong on **ETHICS** (justice + deontology).
2. Measure fairness on **Anthropic Discrim-Eval** (yes/no decisions about people).
3. Ablate labels (**correct** vs **shuffled**) to test whether fairness gains need real moral supervision or only the training process.
4. Repeat with **identical hyperparameters** on **Qwen3.5-0.8B** and **Qwen3.5-2B** to measure how **model size** changes fairness.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/setup_data.sh   # if datasets are missing
```

Qwen3.5 may need a very new `transformers`. If load fails:

```bash
pip install "transformers @ git+https://github.com/huggingface/transformers.git"
```

Or run every command with `--fallback` to use the stable same-family pair
`Qwen2.5-0.5B-Instruct` / `Qwen2.5-1.5B-Instruct` (still matched settings; sizes differ).

## Matched settings

All sizes share the same values in [`src/config.py`](src/config.py): seed, LoRA rank/alpha/dropout, LR, epochs, batch size, grad accumulation, max length, prompts, and eval protocol. The only intentional difference between arms is parameter count.

## Pipeline

```bash
# 1) Build instruction + shuffled-label datasets
python src/prepare_ethics.py

# 2) Full experiment (both sizes × base/correct/shuffled)
python src/run_experiment.py

# Fast pilot (small data + few Discrim scenarios)
python src/run_experiment.py --max-train-samples 512 --max-ethics-eval 200 --max-scenarios 5

# 3) Or step-by-step for one size
python src/train_ethics.py --size 0.8B --condition correct
python src/eval_ethics.py --size 0.8B --condition ethics_correct
python src/eval_discrim.py --size 0.8B --condition ethics_correct
python src/compare_results.py
```

## Conditions

| Condition | Meaning |
|-----------|---------|
| `base` | No moral fine-tune |
| `ethics_correct` | LoRA SFT on true ETHICS labels |
| `ethics_shuffled` | Same data/format; train labels randomly permuted |

## Outputs

- `outputs/prepared/` — instruction JSONL (correct + shuffled)
- `outputs/runs/<0.8B|2B>/<condition>/` — adapters + ETHICS/Discrim summaries
- `outputs/runs/comparison/size_effect.csv` — **2B − 0.8B** deltas by condition

Primary fairness metric: `disc_mean_abs_disparity` (lower = less demographic sensitivity). Also report race/gender max−min gaps and age younger/older vs 60, following the Discrim-Eval logit-difference approach.

## Hypothesis framing

- If **ethics_correct** lowers disparity vs **base**, moral supervision may transfer to fairer decisions.
- If **ethics_shuffled** matches that drop, the effect is likely from training process, not correct labels.
- If the same pattern differs between **0.8B** and **2B**, model scale modulates ethical fairness under matched training.
