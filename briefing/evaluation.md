# Evaluation

Methods write prediction CSV files under `checkpoints/imdb_core/predictions/` with columns `id,prediction,label`. `scripts/evaluate.sh` calls `eval.classification` and writes `scoring/scores.json`.

The primary metric is accuracy in percent. The evaluator also reports balanced accuracy and macro F1 to catch label-skew shortcuts. Constraint metrics are student hidden size and student parameter count, which guard against improving accuracy by removing the teacher-student dimension mismatch central to the task.
