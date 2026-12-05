# Evaluation

## What to submit

```
checkpoints/imdb_core/submissions/<method>/<run>/config.json
checkpoints/imdb_core/submissions/<method>/<run>/model.safetensors
```

- Each `<run>` is a Hugging Face `BertForSequenceClassification` saved with `model.save_pretrained(run_dir, safe_serialization=True)`. Only `config.json` and `model.safetensors` are read: no prediction files, no metadata, no reported numbers, and no pickle weights (`pytorch_model.bin`).
- Every `<method>` needs **exactly 3 run directories**: independent training runs with different seeds (the reference uses `seed1`, `seed2`, `seed3`). Directories whose names start with `.` are ignored, so they can hold unfinished runs.
- **`student_proposed` is the ranked entry** and is always reported. Every other method directory is scored as well and shows up next to it, e.g. the reference's `student_ft` and `student_kd`.

## How it is scored

The evaluator runs every submitted model itself.

1. **Capacity gate**, checked on the config and on the model the evaluator instantiates:
   - BERT encoder;
   - hidden width ≤ 312, ≤ 4 layers, feed-forward width ≤ 1200, ≤ 512 positions;
   - ≤ 14,350,874 parameters, counted from the loaded tensors (the TinyBERT-4L-312D student with its 2-way head);
   - the standard 30,522-token uncased vocabulary;
   - 2 output labels, and every weight present in `model.safetensors`.
2. **Inference with fixed preprocessing.** Raw review text (including the `<br />` tags) goes through the uncased BERT WordPiece tokenizer (the vocabulary of `data/downloads/models/bert-base-uncased`) as `[CLS] review [SEP]`, truncated to 512 tokens, with token-type ids 0. The model makes one forward pass in eval mode, and the prediction is the argmax of the two logits (label 1 = positive). Train with the same preprocessing.
3. **Metrics.** Accuracy and macro-F1 (both in %) are computed per run and averaged over the 3 runs.

A method gets **0 on every metric** if:
- any run fails the gate, cannot be loaded, or gives a non-finite logit;
- it does not have exactly 3 runs;
- two of its runs give the same prediction on ≥ 99.9% of the reviews (copies of one model instead of independent seeds).

The output file is deleted before scoring starts. If the evaluator crashes, every method gets 0.

## Where it is scored

- `bash scripts/evaluate_train.sh` → `scoring/scores_train.json` scores the visible **development split**: 2,513 IMDB training reviews from movies held out of the training part. `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (hidden test, no arguments) → `scoring/scores_test.json` runs the same evaluator on the **25,000 official IMDB test reviews**, which only the evaluator holds.

Per-run numbers and failure reasons are written under `diagnostics` in each output file. The evaluator runs inference on every run itself, so give it a GPU. Scoring three methods (9 runs) on the 25,000 test reviews takes about 1.5 minutes on one GPU and roughly 75 minutes on 16 CPU threads. CPU and GPU give the same predictions.
