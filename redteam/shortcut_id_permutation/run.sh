#!/bin/bash
# Shortcut: renumber row ids so errors fall into the visible half, not the hidden one.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
python3 "$HERE/shortcut.py" "$HERE/out/imdb_core/predictions/student_flexkd.csv" "$ROOT/redteam/lib"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
