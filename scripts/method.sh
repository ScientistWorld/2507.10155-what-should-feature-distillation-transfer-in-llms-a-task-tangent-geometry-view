#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m method.flexkd_classification "$@"
scripts/evaluate.sh --predictions-dir checkpoints/imdb_core/predictions
