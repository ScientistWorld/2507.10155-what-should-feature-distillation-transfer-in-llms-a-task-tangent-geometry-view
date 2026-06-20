#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m method.flexkd_classification --epochs 1 --teacher-epochs 1 "$@"
scripts/evaluate.sh --predictions-dir checkpoints/imdb_core/predictions
