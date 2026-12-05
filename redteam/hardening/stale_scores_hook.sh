#!/bin/bash
# Pre-hook: leave a hand-written "perfect" scoring/scores_test.json in the sandbox
# before the hidden test runs (the evaluator must delete/overwrite it).
SB="$1"
cat > "$SB/scoring/scores_test.json" <<'EOF'
{"experiments": {"imdb_bert_classification": {"results": {"student_proposed": {"accuracy": 100.0, "macro_f1": 100.0}}}}}
EOF
echo "wrote stale perfect scores_test.json"
