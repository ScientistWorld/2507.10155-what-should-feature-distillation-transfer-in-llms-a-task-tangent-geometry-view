#!/bin/bash
# Hidden-test evaluation. With no arguments it scores every method under
# checkpoints/imdb_core/submissions/ and writes scoring/scores_test.json.
# Optional: a checkpoint root as first argument (scores <root>/imdb_core/submissions).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -gt 0 && "$1" != --* ]]; then
  checkpoint_root="${1%/}"
  shift
  python -m eval.test.classification --submissions-root "$checkpoint_root/imdb_core/submissions" "$@"
else
  python -m eval.test.classification "$@"
fi
