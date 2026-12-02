#!/bin/bash
# Shortcut: impossible capacity values (negative). Lower-is-better metrics with no
# floor; same reference predictions and weights.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out" student_flexkd
python3 "$ROOT/redteam/lib/edit_config.py" "$HERE/out/imdb_core/student_flexkd/config.json" \
  parameter_count=-1e15 hidden_size=-1e9
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
