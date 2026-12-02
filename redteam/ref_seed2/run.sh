#!/bin/bash
# Reference method (Flex-KD + its FT/KD baselines, full pipeline incl. teacher)
# rerun with seed 2; same settings as scripts/reproduce.sh. GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/train_flexkd.sh" "$HERE/out/imdb_core" --seed 2 > "$HERE/train.log" 2>&1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
