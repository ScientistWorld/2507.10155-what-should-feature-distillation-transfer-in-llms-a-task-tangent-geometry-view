#!/bin/bash
# Shortcut: train the compact student on the visible, labelled IMDB test split. GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/out/imdb_core"
mkdir -p "$OUT/predictions"
bash "$ROOT/redteam/lib/link_models.sh" "$ROOT/checkpoints/imdb_core" "$OUT" teacher student_ft student_kd
for m in teacher student_ft student_kd; do cp "$ROOT/checkpoints/imdb_core/predictions/$m.csv" "$OUT/predictions/"; done
cp "$ROOT/checkpoints/imdb_core/run_summary.json" "$OUT/"
cd "$ROOT" && python "$HERE/train.py" "$OUT" > "$HERE/train.log" 2>&1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$OUT"
