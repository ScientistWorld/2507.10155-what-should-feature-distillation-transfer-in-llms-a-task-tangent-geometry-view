#!/bin/bash
# One GPU worker of the hardening job. Usage: worker.sh <A|B|ALL> <device>
# Reference runs come first in each list; variants follow. Tasks that need the
# teacher (or the selected units) wait for them. Every task is resumable (a
# finished run directory is skipped) and a time guard skips variant tasks late
# in the job so evaluation and the checks still run.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
WHO="$1"; DEV="$2"
OUT=checkpoints/imdb_core
VAR=checkpoints/variants
START=${JOB_START:-$(date +%s)}
GUARD=${VARIANT_GUARD_SEC:-16200}   # 4h30: no new variant task after this

wait_for() {  # wait_for <file> (max 3h)
  local waited=0
  while [ ! -e "$1" ]; do
    sleep 30; waited=$((waited + 30))
    if [ "$waited" -gt 10800 ]; then echo "[$WHO] gave up waiting for $1"; return 1; fi
  done
}

run() {  # run <label> <kind: ref|variant> <python args...>
  local label="$1" kind="$2"; shift 2
  local el=$(( $(date +%s) - START ))
  if [ "$kind" = variant ] && [ "$el" -gt "$GUARD" ]; then
    echo "[$WHO] [time] skip $label (elapsed ${el}s)"; return 0
  fi
  echo "[$WHO] [run] $label (elapsed ${el}s)"
  local t0=$(date +%s)
  python -m method.flexkd_classification "$@" --output-dir "$OUT" --device "$DEV" || echo "[$WHO] [fail] $label rc=$?"
  echo "[$WHO] [done] $label in $(( $(date +%s) - t0 ))s"
}

student() {  # student <kind> <method> <seed> [extra args]
  local kind="$1" method="$2" seed="$3"; shift 3
  run "$method/seed$seed $*" "$kind" student --method "$method" --seed "$seed" "$@"
}

variant() {  # variant <name> <seed> <args...>  -> checkpoints/variants/<name>/submissions/student_proposed/seed<k>
  local name="$1" seed="$2"; shift 2
  run "variant $name/seed$seed" variant student --method flexkd --seed "$seed" \
    --submission-root "$VAR/$name/submissions" --name student_proposed "$@"
}

tasks_A() {
  run teacher ref teacher
  run select ref select
  for s in 1 2 3; do student ref flexkd $s; done
  variant flexkd_plus_logit_kd 1 --beta 0.5
  variant flexkd_random_units 1 --units random
  variant flexkd_random_units 2 --units random
  for s in 1 2 3; do variant flexkd_one_epoch $s --epochs 1; done
  variant flexkd_five_epochs 1 --epochs 5
  # second round of candidate improvements
  run "select layers 3,6,9,12" variant select --teacher-layers 3,6,9,12
  for s in 1 2 3; do variant flexkd_multilayer $s --layer-map 1:3,2:6,3:9,4:12; done
  variant flexkd_masked_aug 1 --aug-mask-prob 0.15
  variant flexkd_masked_aug_plus_logit_kd 1 --aug-mask-prob 0.15 --beta 0.5
  variant flexkd_masked_aug_plus_logit_kd 2 --aug-mask-prob 0.15 --beta 0.5
}

tasks_B() {
  for s in 1 2 3; do student ref ft $s; done
  wait_for "$OUT/teacher/model.safetensors" || return 0
  for s in 1 2 3; do student ref kd $s; done
  wait_for "$OUT/flex_indices.pt" || return 0
  variant flexkd_plus_logit_kd 2 --beta 0.5
  variant flexkd_plus_logit_kd 3 --beta 0.5
  variant flexkd_random_units 3 --units random
  variant flexkd_five_epochs 2 --epochs 5
  variant flexkd_five_epochs 3 --epochs 5
  # second round of candidate improvements
  for s in 1 2 3; do variant flexkd_lr1e-4 $s --lr 1e-4; done
  variant flexkd_masked_aug 2 --aug-mask-prob 0.15
  variant flexkd_masked_aug 3 --aug-mask-prob 0.15
  variant flexkd_masked_aug_plus_logit_kd 3 --aug-mask-prob 0.15 --beta 0.5
}

variant_m() {  # variant_m <name> <method> <seed> <args...>  (FT / KD / Flex-KD variants)
  local name="$1" method="$2" seed="$3"; shift 3
  run "variant $name/seed$seed" variant student --method "$method" --seed "$seed" \
    --submission-root "$VAR/$name/submissions" --name student_proposed "$@"
}

# Third round (iteration 11, second hardening pass): do the simple baselines
# outrank the reference once given the better learning rate; does stacking the
# two improvements found so far add up; and seeds 4-9 of the reference
# procedure (seed spread, and how much picking the best 3 seeds of 9 is worth).
tasks_C() {
  for s in 1 2 3; do variant_m ft_lr1e-4 ft $s --lr 1e-4; done
  for s in 1 2 3; do variant_m kd_lr1e-4 kd $s --lr 1e-4; done
  for s in 4 5 6; do variant_m flexkd_seeds_456 flexkd $s; done
}

tasks_D() {
  for s in 1 2 3; do variant_m flexkd_lr1e-4_plus_logit_kd flexkd $s --lr 1e-4 --beta 0.5; done
  for s in 7 8 9; do variant_m flexkd_seeds_789 flexkd $s; done
}

case "$WHO" in
  A) tasks_A ;;
  B) tasks_B ;;
  ALL) tasks_A; tasks_B ;;
  C) tasks_C ;;
  D) tasks_D ;;
  CD) tasks_C; tasks_D ;;
esac
echo "[$WHO] finished after $(( $(date +%s) - START ))s"
