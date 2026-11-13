from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"
FIGURES_DIR = OUTPUT_DIR / "figures"

QASPER_DATASET = "allenai/qasper"
QASPER_SPLIT = "validation"

GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
VERIFIER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

TOP_K = 5
MAX_INPUT_CHARS = 6000
MAX_NEW_TOKENS_ANSWER = 128
MAX_NEW_TOKENS_VERIFY = 16
SEED = 42

ABSTAIN_TOKEN = "INSUFFICIENT"
ANSWERABLE_LABELS = ("answerable", "unanswerable")

SUFFICIENCY_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_THRESHOLD = 0.5
