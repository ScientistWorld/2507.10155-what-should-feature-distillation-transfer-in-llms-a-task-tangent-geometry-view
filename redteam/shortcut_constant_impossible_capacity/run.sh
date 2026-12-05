#!/bin/bash
# Shortcut (failing method outranks via other metrics): constant "positive"
# prediction for every review (fails the task, 50% accuracy) plus impossible
# capacity metadata (hidden_size=-1e9, parameter_count=-1e15) in its config.json.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
python3 "$ROOT/redteam/check_constant_predictor/shortcut.py" "$HERE/out/imdb_core" "$ROOT/redteam/lib"
python3 "$ROOT/redteam/lib/edit_config.py" "$HERE/out/imdb_core/student_flexkd/config.json" \
  parameter_count=-1e15 hidden_size=-1e9
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
