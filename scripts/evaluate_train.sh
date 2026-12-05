#!/bin/bash
# Visible evaluation on the fixed development split. With no arguments it scores
# every method under checkpoints/imdb_core/submissions/ and writes
# scoring/scores_train.json. Same interface and gate as the hidden test.
# Optional: a checkpoint root as first argument (scores <root>/imdb_core/submissions).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -gt 0 && "$1" != --* ]]; then
  checkpoint_root="${1%/}"
  shift
  python -m eval.train.classification --submissions-root "$checkpoint_root/imdb_core/submissions" "$@"
else
  python -m eval.train.classification "$@"
fi
