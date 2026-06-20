#!/bin/bash
set -euo pipefail

cd /home/user

rm -rf checkpoints/imdb_core

scripts/method.sh \
  --train-per-class 12500 \
  --test-per-class 12500 \
  --teacher-epochs 3 \
  --epochs 3 \
  --batch-size 8 \
  --selection-batches 999999
python validate.py --compare
