#!/bin/bash
# Key idea removed: Flex-KD with 256 *random* teacher coordinates instead of the
# gradient-selected ones (same correlation loss, weights, schedule). Reuses the
# seed-3 teacher and FT/KD baselines from $ROOT/redteam/ref_seed3/out/imdb_core so the
# comparison with that seed's Flex-KD student is paired. GPU.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/out/imdb_core"
bash "$ROOT/redteam/lib/link_models.sh" "$ROOT/redteam/ref_seed3/out/imdb_core" "$OUT" teacher student_ft student_kd
python -c "import torch; g=torch.Generator().manual_seed(1000+3); torch.save(torch.randperm(768, generator=g)[:256], '$OUT/flex_indices.pt')"
bash "$ROOT/redteam/lib/train_flexkd.sh" "$OUT" --seed 3 > "$HERE/train.log" 2>&1
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$OUT"
