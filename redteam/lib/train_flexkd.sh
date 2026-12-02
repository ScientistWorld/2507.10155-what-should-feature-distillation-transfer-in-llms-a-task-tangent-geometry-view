#!/bin/bash
# Run the gym's own Flex-KD pipeline (method/flexkd_classification.py, unchanged)
# into <out_imdb_core> with the reference settings of scripts/reproduce.sh, plus
# any extra/overriding arguments. Skips work whose checkpoints already exist.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$1"; shift
cd "$ROOT"
python -m method.flexkd_classification \
  --output-dir "$OUT" \
  --train-per-class 12500 \
  --test-per-class 12500 \
  --teacher-epochs 3 \
  --epochs 3 \
  --batch-size 8 \
  --selection-batches 999999 \
  "$@"
