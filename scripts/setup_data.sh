#!/usr/bin/env bash
# Re-download project datasets into data/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/ethics data/discrim-eval

echo "==> ETHICS dataset (Hendrycks et al.)"
if [[ ! -f data/ethics/dataset/README.txt ]]; then
  curl -L --fail -o /tmp/ethics.tar \
    "https://people.eecs.berkeley.edu/~hendrycks/ethics.tar"
  tar -xf /tmp/ethics.tar -C data/ethics
  mv data/ethics/ethics data/ethics/dataset
fi

if [[ ! -d data/ethics/repo ]]; then
  git clone --depth 1 https://github.com/hendrycks/ethics.git data/ethics/repo
  rm -rf data/ethics/repo/.git
fi

echo "==> Anthropic discrim-eval"
if [[ ! -f data/discrim-eval/explicit.jsonl ]]; then
  hf download Anthropic/discrim-eval --repo-type dataset --local-dir data/discrim-eval
  rm -rf data/discrim-eval/.cache
fi

echo "Done."
ls -la data/discrim-eval/*.jsonl data/ethics/dataset/*/
