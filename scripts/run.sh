#!/bin/bash
# Hardening job: rebuild the reference from scratch with the fixed pipeline on two
# GPUs (teacher, unit selection, FT / KD / Flex-KD x 3 seeds), train the better /
# weaker variants, score everything, and run the shortcut checks through the
# emulated hidden test. Logs go to redteam/hardening/logs/.
set -uo pipefail

cd /home/user
export FLEXKD_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export JOB_START=$(date +%s)
LOGS=redteam/hardening/logs
mkdir -p "$LOGS"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$LOGS/gpus.txt"

python -m method.flexkd_classification prepare 2>&1 | tee "$LOGS/prepare.log"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NGPU" -ge 2 ]; then
  bash redteam/hardening/worker.sh A cuda:0 > "$LOGS/worker_A.log" 2>&1 &
  bash redteam/hardening/worker.sh B cuda:1 > "$LOGS/worker_B.log" 2>&1 &
  wait
else
  bash redteam/hardening/worker.sh ALL cuda:0 > "$LOGS/worker_ALL.log" 2>&1
fi
grep -h -E "\[(run|done|fail|time)\]|finished" "$LOGS"/worker_*.log

bash redteam/hardening/run_checks.sh 2>&1 | tee "$LOGS/checks.log"
python validate.py --compare 2>&1 | tee "$LOGS/validate.log"
echo "[job] total $(( $(date +%s) - JOB_START ))s"
