#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

scripts/method.sh \
  --train-per-class 2500 \
  --test-per-class 1000 \
  --teacher-epochs 2 \
  --epochs 2 \
  --selection-batches 40
