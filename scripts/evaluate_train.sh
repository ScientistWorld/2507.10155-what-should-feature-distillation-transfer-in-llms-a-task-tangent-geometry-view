#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -gt 0 && "$1" != --* ]]; then
  checkpoint_root="${1%/}"
  shift
  python -m eval.train.classification --predictions-dir "$checkpoint_root/imdb_core/predictions" "$@"
else
  python -m eval.train.classification "$@"
fi
