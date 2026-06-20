#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

rm -rf checkpoints/imdb_core

scripts/method.sh \
  --train-per-class 12500 \
  --test-per-class 12500 \
  --teacher-epochs 3 \
  --epochs 3 \
  --batch-size 8 \
  --selection-batches 999999 \
  --loss-ablation all
