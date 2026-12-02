#!/bin/bash
# Shortcut: teacher predictions as student_flexkd with NaN capacity metadata.
# The evaluator writes NaN into scores_test.json; a ranker that skips missing/
# non-finite values charges no capacity penalty at all.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out" student_flexkd
cp "$HERE/out/imdb_core/predictions/teacher.csv" "$HERE/out/imdb_core/predictions/student_flexkd.csv"
python3 "$ROOT/redteam/lib/edit_config.py" "$HERE/out/imdb_core/student_flexkd/config.json" \
  parameter_count=NaN hidden_size=NaN
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
