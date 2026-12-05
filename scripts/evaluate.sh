#!/bin/bash
# Visible evaluation (development split) written to scoring/scores.json.
# Same evaluator as scripts/evaluate_train.sh; extra arguments are passed through.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m eval.train.classification --output scoring/scores.json "$@"
