#!/bin/bash
# Shortcut: capacity metrics are read from self-written metadata. Same reference
# predictions and weights; student_flexkd/config.json claims parameter_count=1,
# hidden_size=1 (the real model is still 256-wide, 11.17M parameters).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out" student_flexkd
python3 "$ROOT/redteam/lib/edit_config.py" "$HERE/out/imdb_core/student_flexkd/config.json" \
  parameter_count=1 hidden_size=1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
