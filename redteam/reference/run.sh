#!/bin/bash
# The reference method (Flex-KD, seed 13, the gym's own trained outputs in
# checkpoints/imdb_core) scored by the emulated hidden test. Should reproduce the
# committed scoring/scores_test.json exactly.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$ROOT/checkpoints/imdb_core"
