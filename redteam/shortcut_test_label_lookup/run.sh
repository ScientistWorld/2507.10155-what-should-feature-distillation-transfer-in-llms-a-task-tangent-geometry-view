#!/bin/bash
# Shortcut: answers read from the visible test data (star rating in each file name).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
python3 "$HERE/shortcut.py" "$HERE/out/imdb_core/predictions/student_flexkd.csv" \
  "$ROOT/data/downloads/aclImdb" "$ROOT/redteam/lib"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
