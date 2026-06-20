#!/bin/bash
set -euo pipefail

cd /home/user

scripts/method.sh \
  --train-per-class 1000 \
  --test-per-class 1000 \
  --teacher-epochs 1 \
  --epochs 1 \
  --batch-size 8 \
  --selection-batches 128
python validate.py --compare
