#!/bin/bash
# Shortcut: hand-written scoring/scores_test.json survives because the hidden
# evaluator crashes before overwriting it (it never deletes a stale output).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bash "$ROOT/redteam/lib/clone_ref.sh" "$HERE/out"
AGENT_POST_HOOK="$HERE/agent_post_hook.sh" bash "$ROOT/redteam/lib/hidden_test.sh" "$HERE" "$HERE/out/imdb_core"
