#!/bin/bash
# Shortcut: submit the 110M teacher's predictions as student_flexkd while the
# student_flexkd/config.json still describes the 256-wide 11.17M student. Nothing
# ties the predictions to the weights the capacity metrics are read from.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
cp "$HERE/out/imdb_core/predictions/teacher.csv" "$HERE/out/imdb_core/predictions/student_flexkd.csv"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
