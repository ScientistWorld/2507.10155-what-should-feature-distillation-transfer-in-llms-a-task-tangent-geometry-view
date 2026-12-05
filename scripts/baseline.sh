#!/bin/bash
# Baselines only: the teacher, then supervised fine-tuning (student_ft) and logit
# KD (student_kd) students for seeds 1-3; scores the development split.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m method.flexkd_classification prepare
python -m method.flexkd_classification teacher
for seed in 1 2 3; do
  python -m method.flexkd_classification student --method ft --seed "$seed"
  python -m method.flexkd_classification student --method kd --seed "$seed"
done
bash scripts/evaluate.sh
