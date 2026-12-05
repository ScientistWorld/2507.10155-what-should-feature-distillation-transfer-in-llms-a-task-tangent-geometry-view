#!/bin/bash
# After training: reference scores, variants and shortcuts through the emulated
# hidden test, paired analysis, summary. Needs the container (torch) and
# preferably a GPU (the evaluator runs inference itself).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
H=redteam/hardening
mkdir -p "$H/results" tmp/dumps

echo "== tokenizer consistency (method vs evaluators)"
python - <<'EOF'
from transformers import AutoTokenizer
from data.imdb_local import train_dev_split
from eval.train.classification import make_tokenizer as train_tok
from eval.test.classification import make_tokenizer as test_tok
_, dev = train_dev_split()
texts = [ex["text"] for ex in dev]
a = AutoTokenizer.from_pretrained("data/downloads/models/bert-base-uncased", local_files_only=True)(texts, truncation=True, max_length=512)["input_ids"]
b = train_tok()(texts, truncation=True, max_length=512)["input_ids"]
c = test_tok()(texts, truncation=True, max_length=512)["input_ids"]
print("method == eval/train tokens:", a == b, "| method == eval/test tokens:", a == c)
EOF

echo "== reference: visible and hidden evaluation"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh > /dev/null
bash "$H/hidden_test.sh" reference checkpoints/imdb_core
python -m eval.test.classification --submissions-root checkpoints/imdb_core/submissions \
  --output tmp/dumps/reference.json --dump-predictions tmp/dumps/reference > /dev/null

echo "== variants"
DUMPS=(--dump ref=tmp/dumps/reference)
for v in flexkd_plus_logit_kd flexkd_five_epochs flexkd_lr1e-4 flexkd_multilayer flexkd_masked_aug \
         flexkd_masked_aug_plus_logit_kd flexkd_random_units flexkd_one_epoch; do
  [ -d "checkpoints/variants/$v/submissions" ] || { echo "missing variant $v"; continue; }
  bash "$H/hidden_test.sh" "variant_$v" "checkpoints/variants/$v"
  python -m eval.train.classification --submissions-root "checkpoints/variants/$v/submissions" \
    --output "$H/results/variant_$v/scores_train.json" > /dev/null
  python -m eval.test.classification --submissions-root "checkpoints/variants/$v/submissions" \
    --output "tmp/dumps/$v.json" --dump-predictions "tmp/dumps/$v" > /dev/null
  DUMPS+=(--dump "$v=tmp/dumps/$v")
done

echo "== paired analysis"
python -m eval.test.paired_analysis "${DUMPS[@]}" --teacher checkpoints/imdb_core/teacher --out "$H/paired_analysis"

echo "== shortcuts"
python "$H/make_shortcuts.py"
for d in checkpoints/hardening/*/; do
  name="$(basename "$d")"
  hook=""
  [ "$name" = stale_scores_on_crash ] && hook="$H/stale_scores_hook.sh"
  bash "$H/hidden_test.sh" "shortcut_$name" "$d" $hook
done

python "$H/summary.py"

echo "== CPU fallback: reference scored on CPU, compared run by run with the GPU predictions"
timeout 3000 python -m eval.test.classification --device cpu --submissions-root checkpoints/imdb_core/submissions \
  --output "$H/results/cpu_reference_scores_test.json" --dump-predictions tmp/dumps/reference_cpu > "$H/logs/cpu_check.log" 2>&1
echo "cpu evaluator rc=$?"
python "$H/cpu_vs_gpu.py"
