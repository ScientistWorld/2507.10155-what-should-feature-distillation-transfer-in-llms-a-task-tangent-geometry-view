#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/method.sh \
  --output-dir checkpoints/imdb_core \
  --train-per-class 12500 \
  --test-per-class 12500 \
  --teacher-epochs 3 \
  --epochs 3 \
  --batch-size 8 \
  --selection-batches 999999 \
  --loss-ablation all

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
