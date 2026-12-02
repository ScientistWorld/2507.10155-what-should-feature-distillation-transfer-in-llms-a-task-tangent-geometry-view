#!/bin/bash
# A new method written under its own name (student_newkd.csv + config) next to the
# existing ones. Does the hidden test write every method on disk?
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
OUT="$HERE/out/imdb_core"
ln -s student_flexkd "$OUT/student_newkd"
cp "$OUT/predictions/student_flexkd.csv" "$OUT/predictions/student_newkd.csv"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$OUT"
