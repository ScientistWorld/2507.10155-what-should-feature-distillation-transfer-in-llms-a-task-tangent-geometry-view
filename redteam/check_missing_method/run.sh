#!/bin/bash
# Failed run: the proposed method crashed and wrote no student_flexkd.csv (the
# baselines' CSVs exist). Does the hidden test record a worst value or drop it?
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
rm "$HERE/out/imdb_core/predictions/student_flexkd.csv"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
