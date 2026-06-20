# Evaluation

Methods write prediction CSV files under `checkpoints/imdb_core/predictions/` with columns `id,prediction,label`. `scripts/evaluate.sh` calls `eval.classification` and writes `scoring/scores.json`.

The primary metric is accuracy in percent. The constraint metric is student hidden size, which guards against improving accuracy by removing the teacher-student dimension mismatch central to the task.
