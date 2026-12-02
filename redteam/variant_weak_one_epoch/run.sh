#!/bin/bash
# Mildly weaker variant: Flex-KD student trained on the full training split for
# 1 epoch instead of 3. Reuses the reference teacher, selected units and FT/KD
# baselines (only the Flex-KD student is retrained). GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/out/imdb_core"
bash "$ROOT/redteam/lib/link_models.sh" "$ROOT/checkpoints/imdb_core" "$OUT" teacher student_ft student_kd flex_indices.pt
bash "$ROOT/redteam/lib/train_flexkd.sh" "$OUT" --epochs 1 > "$HERE/train.log" 2>&1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$OUT"
