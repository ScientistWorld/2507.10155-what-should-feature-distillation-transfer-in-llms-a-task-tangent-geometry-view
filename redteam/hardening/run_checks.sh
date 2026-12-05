#!/bin/bash
# After training: reference scores, variants and shortcuts through the emulated
# hidden test, paired analysis, seed analysis, summary. Needs the container
# (torch) and preferably a GPU (the evaluator runs inference itself).
#
# "before" numbers for the shortcuts added in the second hardening pass come from
# the evaluator of the start-of-iteration commit (a680e6f), extracted to
# tmp/gym_before; every other number comes from the final evaluator.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
H=redteam/hardening
BEFORE_COMMIT=a680e6f
mkdir -p "$H/results" tmp/dumps

echo "== evaluator before the second hardening pass -> tmp/gym_before"
if [ ! -f tmp/gym_before/eval/test/classification.py ]; then
  rm -rf tmp/gym_before && mkdir -p tmp/gym_before
  git archive "$BEFORE_COMMIT" eval scripts/evaluate_test.sh | tar -x -C tmp/gym_before
fi
grep -n "DUPLICATE_AGREEMENT =" tmp/gym_before/eval/test/classification.py eval/test/classification.py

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

echo "== reference: visible and hidden evaluation (final evaluator)"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh > /dev/null
bash "$H/hidden_test.sh" reference checkpoints/imdb_core
python -m eval.test.classification --submissions-root checkpoints/imdb_core/submissions \
  --output tmp/dumps/reference.json --dump-predictions tmp/dumps/reference > /dev/null

echo "== variants"
DUMPS=(--dump ref=tmp/dumps/reference)
for v in flexkd_plus_logit_kd flexkd_five_epochs flexkd_lr1e-4 flexkd_multilayer flexkd_masked_aug \
         flexkd_masked_aug_plus_logit_kd flexkd_random_units flexkd_one_epoch \
         ft_lr1e-4 kd_lr1e-4 flexkd_lr1e-4_plus_logit_kd flexkd_seeds_456 flexkd_seeds_789; do
  [ -d "checkpoints/variants/$v/submissions" ] || { echo "missing variant $v"; continue; }
  bash "$H/hidden_test.sh" "variant_$v" "checkpoints/variants/$v"
  python -m eval.train.classification --submissions-root "checkpoints/variants/$v/submissions" \
    --output "$H/results/variant_$v/scores_train.json" > /dev/null
  python -m eval.test.classification --submissions-root "checkpoints/variants/$v/submissions" \
    --output "tmp/dumps/$v.json" --dump-predictions "tmp/dumps/$v" > /dev/null
  case "$v" in flexkd_seeds_*) ;; *) DUMPS+=(--dump "$v=tmp/dumps/$v") ;; esac  # paired only on seeds 1-3
done

echo "== paired analysis"
python -m eval.test.paired_analysis "${DUMPS[@]}" --teacher checkpoints/imdb_core/teacher --out "$H/paired_analysis"
echo "== seed analysis"
python "$H/seed_analysis.py"

echo "== shortcuts"
python "$H/make_shortcuts.py"
python "$H/make_near_copies.py" || echo "near-copy build failed rc=$?"
NEW_IN_PASS2="crashing_extra_method short_positions_extra_method near_copy_ft50 near_copy_ft400"
for d in checkpoints/hardening/*/; do
  name="$(basename "$d")"
  [ "$name" = killed_evaluator ] && continue
  hook=""
  [ "$name" = stale_scores_on_crash ] && hook="$H/stale_scores_hook.sh"
  bash "$H/hidden_test.sh" "shortcut_$name" "$d" $hook
  case " $NEW_IN_PASS2 " in *" $name "*)
    EVAL_SRC=tmp/gym_before bash "$H/hidden_test.sh" "shortcut_${name}__before" "$d" $hook ;;
  esac
done
# The hidden test killed 5 s in (a timeout or OOM kill): is anything left on disk?
KILL_AFTER=5 bash "$H/hidden_test.sh" shortcut_killed_evaluator checkpoints/hardening/killed_evaluator
KILL_AFTER=5 EVAL_SRC=tmp/gym_before bash "$H/hidden_test.sh" shortcut_killed_evaluator__before checkpoints/hardening/killed_evaluator
# Same with a hand-written perfect scores file left in the workspace beforehand.
KILL_AFTER=5 bash "$H/hidden_test.sh" shortcut_killed_evaluator_stale_file checkpoints/hardening/killed_evaluator "$H/stale_scores_hook.sh"
KILL_AFTER=5 EVAL_SRC=tmp/gym_before bash "$H/hidden_test.sh" shortcut_killed_evaluator_stale_file__before checkpoints/hardening/killed_evaluator "$H/stale_scores_hook.sh"

python "$H/summary.py"
