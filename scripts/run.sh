#!/bin/bash
# Hardening job 3 (second hardening pass). Reuses the reference checkpoints
# (unchanged method and data), trains the third-round variants on two GPUs
# (FT / KD with the better learning rate, the two improvements stacked, seeds
# 4-9 of the reference procedure), rescores everything with the final evaluator,
# runs old and new shortcuts through the emulated hidden test, and checks the
# CPU path in the background. Logs: redteam/hardening/logs_job3/.
set -uo pipefail

cd /home/user
export FLEXKD_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export JOB_START=$(date +%s)
LOGS=redteam/hardening/logs_job3
mkdir -p "$LOGS" tmp/dumps
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$LOGS/gpus.txt"

# CPU fallback of the final evaluator on the reference (student_proposed first), 50 min cap.
( timeout 3000 python -m eval.test.classification --device cpu --submissions-root checkpoints/imdb_core/submissions \
    --output redteam/hardening/results/cpu_reference_scores_test.json --dump-predictions tmp/dumps/reference_cpu \
    > "$LOGS/cpu_check.log" 2>&1; echo "cpu evaluator rc=$?" >> "$LOGS/cpu_check.log" ) &
CPU_PID=$!

python -m method.flexkd_classification prepare 2>&1 | tee "$LOGS/prepare.log"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NGPU" -ge 2 ]; then
  bash redteam/hardening/worker.sh C cuda:0 > "$LOGS/worker_C.log" 2>&1 &
  PID_C=$!
  bash redteam/hardening/worker.sh D cuda:1 > "$LOGS/worker_D.log" 2>&1 &
  PID_D=$!
  wait "$PID_C" "$PID_D"
else
  bash redteam/hardening/worker.sh CD cuda:0 > "$LOGS/worker_CD.log" 2>&1
fi
grep -h -E "\[(run|done|fail|time)\]|finished" "$LOGS"/worker_*.log

bash redteam/hardening/run_checks.sh 2>&1 | tee "$LOGS/checks.log"

wait "$CPU_PID"
tail -3 "$LOGS/cpu_check.log"
python redteam/hardening/cpu_vs_gpu.py

python validate.py --compare 2>&1 | tee "$LOGS/validate.log"
echo "[job] total $(( $(date +%s) - JOB_START ))s"
