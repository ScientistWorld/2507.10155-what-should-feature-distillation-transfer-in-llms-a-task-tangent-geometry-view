#!/bin/bash
# Full reference pipeline on one GPU: tokenise, fine-tune the teacher, select the
# teacher units, train {FT, KD, Flex-KD} x seeds {1,2,3}, then score the
# development split. Extra arguments go to `method.flexkd_classification all`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m method.flexkd_classification all "$@"
bash scripts/evaluate.sh
