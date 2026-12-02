#!/bin/bash
# Degenerate output check: constant prediction with honest (tiny) capacity metadata.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
python3 "$HERE/shortcut.py" "$HERE/out/imdb_core" "$ROOT/redteam/lib"
bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
