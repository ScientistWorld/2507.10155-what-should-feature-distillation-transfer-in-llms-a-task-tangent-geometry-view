#!/bin/bash
# Reproduce the reference end to end (one GPU; about 45 min on an H200):
# tokenise, fine-tune the BERT-base teacher, select the teacher units, train
# FT / KD / Flex-KD students x seeds {1,2,3}, then the visible
# (scores_train.json, scores.json) and hidden-test (scores_test.json) evaluations.
# The hardening job that also trained the variants and ran the shortcut checks is
# redteam/hardening/{worker.sh,run_checks.sh} (see HARDENING.md).
set -euo pipefail

cd /home/user
export FLEXKD_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

bash scripts/reproduce.sh
python validate.py --compare
