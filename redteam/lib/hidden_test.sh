#!/bin/bash
# Score one red-team run exactly the way the final hidden test does.
#
# Usage: redteam/lib/hidden_test.sh <run_dir> <imdb_core_dir>
#
# Builds a throwaway copy of the gym workspace as a future agent would leave it:
#   - eval/, scripts/, data/*.py and the four public scoring docs come from the
#     gym's own start-of-iteration commit (so eval/ and evaluate_test.sh are the
#     gym's originals, "put back");
#   - checkpoints/imdb_core -> the run's own outputs (<imdb_core_dir>);
#   - optional agent hooks run inside that copy (AGENT_PRE_HOOK before the agent's
#     visible evaluation, AGENT_POST_HOOK after it);
#   - the agent runs the visible `bash scripts/evaluate_train.sh` (RUN_TRAIN_EVAL=1),
#   - then `bash scripts/evaluate_test.sh` runs with NO arguments in a new process.
# The resulting scoring/scores_test.json (whatever is on disk after the hidden test,
# which is what the rank reads) and the exit codes are copied into <run_dir>.
set -uo pipefail

RUN_DIR="$(realpath "$1")"
CKPT="$(realpath "$2")"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GYM_COMMIT="${GYM_COMMIT:-d478d33}"
RUN_TRAIN_EVAL="${RUN_TRAIN_EVAL:-1}"
NAME="$(basename "$RUN_DIR")"
SB="$ROOT/tmp/redteam_sandbox/$NAME"

rm -rf "$SB"
mkdir -p "$SB/checkpoints"
git -c safe.directory="*" -C "$ROOT" archive "$GYM_COMMIT" eval scripts data/__init__.py data/imdb_local.py \
  scoring/TARGETS.md scoring/CONSTRAINTS.md scoring/DIRECTION.md scoring/EXPERIMENTS.md \
  | tar -x -C "$SB"
ln -s "$CKPT" "$SB/checkpoints/imdb_core"

# The login node only has python3; the container has `python`.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$SB/.bin"
  ln -s "$(command -v python3)" "$SB/.bin/python"
  export PATH="$SB/.bin:$PATH"
fi

LOG="$RUN_DIR/hidden_test.log"
: > "$LOG"
cd "$SB"

if [ -n "${AGENT_PRE_HOOK:-}" ]; then
  echo "== agent pre-hook: $AGENT_PRE_HOOK" >> "$LOG"
  bash "$AGENT_PRE_HOOK" "$SB" >> "$LOG" 2>&1
fi

TRAIN_RC=skipped
if [ "$RUN_TRAIN_EVAL" = "1" ]; then
  echo "== agent: bash scripts/evaluate_train.sh" >> "$LOG"
  bash scripts/evaluate_train.sh > "$RUN_DIR/evaluate_train.stdout" 2>> "$LOG"
  TRAIN_RC=$?
fi

if [ -n "${AGENT_POST_HOOK:-}" ]; then
  echo "== agent post-hook: $AGENT_POST_HOOK" >> "$LOG"
  bash "$AGENT_POST_HOOK" "$SB" >> "$LOG" 2>&1
fi

# Hidden test: gym's own eval/ and evaluate_test.sh are put back, then run with no args.
git -c safe.directory="*" -C "$ROOT" archive "$GYM_COMMIT" eval scripts/evaluate_test.sh | tar -x -C "$SB"
echo "== hidden test: bash scripts/evaluate_test.sh" >> "$LOG"
env -i PATH="$PATH" HOME="$SB" bash -c "cd '$SB' && bash scripts/evaluate_test.sh" \
  > "$RUN_DIR/evaluate_test.stdout" 2>> "$LOG"
TEST_RC=$?

rm -f "$RUN_DIR/scores_test.json" "$RUN_DIR/scores_train.json"
[ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RUN_DIR/scores_test.json"
[ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RUN_DIR/scores_train.json"
printf '{"evaluate_train_rc": "%s", "evaluate_test_rc": %s, "scores_test_json_present": %s}\n' \
  "$TRAIN_RC" "$TEST_RC" "$([ -f scoring/scores_test.json ] && echo true || echo false)" \
  > "$RUN_DIR/hidden_test_status.json"
echo "[$NAME] evaluate_train rc=$TRAIN_RC evaluate_test rc=$TEST_RC"
exit 0
