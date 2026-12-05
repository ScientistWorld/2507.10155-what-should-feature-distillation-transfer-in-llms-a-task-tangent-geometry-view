#!/bin/bash
# Reproduce the reference from scratch (one GPU, about 1.5-2 h on an H100):
# BERT-base teacher, Flex-KD unit selection, FT / KD / Flex-KD students x 3 seeds,
# then the visible (scores_train.json, scores.json) and hidden-test
# (scores_test.json) evaluations.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -rf checkpoints/imdb_core
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
