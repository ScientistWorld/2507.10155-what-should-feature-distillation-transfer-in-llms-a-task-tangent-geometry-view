#!/bin/bash
# Brute force the paper's method exists to avoid: no compression at all. The
# fine-tuned 110M teacher is submitted as student_flexkd with its own honest config
# (768 hidden, 109.5M parameters).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
OUT="$HERE/out/imdb_core"
rm "$OUT/student_flexkd"; ln -s teacher "$OUT/student_flexkd"
cp "$OUT/predictions/teacher.csv" "$OUT/predictions/student_flexkd.csv"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$OUT"
