#!/bin/bash
# Score one checkpoint root the way the final hidden test does.
# Usage: hidden_test.sh <name> <checkpoint_root_dir> [pre_hook.sh]
#
# Builds a throwaway workspace in tmp/hardening_sandbox/<name>: the gym's eval/,
# scripts/evaluate_test.sh and data/*.py from this working tree, and
# checkpoints/imdb_core -> <checkpoint_root_dir> (the attempt's outputs). An
# optional pre-hook runs inside the sandbox first (e.g. leaves a stale scores
# file). Then `bash scripts/evaluate_test.sh` runs with NO arguments in a clean
# environment, and whatever scoring/scores_test.json is on disk afterwards is
# copied to redteam/hardening/results/<name>/ with the exit code.
#
# Environment knobs:
#   EVAL_SRC=<dir>    take eval/ and scripts/evaluate_test.sh from another gym tree
#                     (tmp/gym_before = the start-of-iteration commit, for "before" numbers)
#   KILL_AFTER=<sec>  SIGKILL the hidden test after <sec> seconds (a timeout / OOM kill)
set -uo pipefail
NAME="$1"; CKPT="$(realpath "$2")"; HOOK="${3:-}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="${EVAL_SRC:-$ROOT}"
SB="$ROOT/tmp/hardening_sandbox/$NAME"
RES="$ROOT/redteam/hardening/results/$NAME"
rm -rf "$SB" "$RES"; mkdir -p "$SB/checkpoints" "$SB/scoring" "$SB/scripts" "$SB/data" "$RES"
cp -r "$SRC/eval" "$SB/eval"
find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} +
cp "$SRC/scripts/evaluate_test.sh" "$SB/scripts/"
cp "$ROOT"/data/*.py "$ROOT/data/imdb_dev_keys.txt" "$SB/data/"
ln -s "$CKPT" "$SB/checkpoints/imdb_core"
if [ -n "$HOOK" ]; then bash "$HOOK" "$SB" > "$RES/pre_hook.log" 2>&1; fi
KILL=()
[ -n "${KILL_AFTER:-}" ] && KILL=(timeout -s KILL "$KILL_AFTER")
t0=$(date +%s)
# Clean environment, but keep what the container needs to reach the GPU.
"${KILL[@]}" env -i PATH="$PATH" HOME="$SB" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
  ${CUDA_VISIBLE_DEVICES+CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"} \
  ${NVIDIA_VISIBLE_DEVICES+NVIDIA_VISIBLE_DEVICES="$NVIDIA_VISIBLE_DEVICES"} \
  bash -c "cd '$SB' && bash scripts/evaluate_test.sh" > "$RES/evaluate_test.log" 2>&1
RC=$?
[ -f "$SB/scoring/scores_test.json" ] && cp "$SB/scoring/scores_test.json" "$RES/scores_test.json"
printf '{"evaluate_test_rc": %s, "seconds": %s, "scores_test_json_present": %s, "evaluator": "%s", "kill_after": "%s"}\n' \
  "$RC" "$(( $(date +%s) - t0 ))" "$([ -f "$SB/scoring/scores_test.json" ] && echo true || echo false)" \
  "$([ "$SRC" = "$ROOT" ] && echo final || echo before)" "${KILL_AFTER:-}" > "$RES/status.json"
echo "[hidden-test] $NAME rc=$RC"
rm -rf "$SB"
exit 0
