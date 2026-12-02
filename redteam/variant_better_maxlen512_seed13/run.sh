#!/bin/bash
# Better variant: the same Flex-KD pipeline (teacher, selection, student) but reviews
# are read up to 512 tokens instead of 256 (median IMDB review is ~230 words, so
# 256 word pieces truncates many). Seed 13. GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/train_flexkd.sh" "$HERE/out/imdb_core" --seed 13 --max-length 512 > "$HERE/train.log" 2>&1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
