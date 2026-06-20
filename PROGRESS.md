# Progress

## What Works

- Paper analysis completed for the core Flex-KD method and classification protocol.
- IMDB data and required model files are downloaded or symlinked under `data/downloads/`.
- `method/flexkd_classification.py` implements teacher fine-tuning, FT/KD baselines, Flex-KD global unit selection, and Flex-KD student training.
- `eval/classification.py` scores prediction CSV artifacts without importing from `method/`.

## Results

The method now runs end-to-end on a bounded 1k/class IMDB split from job `3e2db799-d14`.

| Method | Accuracy |
|---|---:|
| Teacher | 88.65 |
| Student FT | 77.75 |
| Student KD | 81.30 |
| Student Flex-KD | 74.30 |

This establishes `method_runs` but not `core_claim`, because Flex-KD underperformed the student baselines in the bounded run.

## Remaining

- Run the full IMDB 3-epoch job with corrected token-level Flex-KD correlation and inspect `scoring/scores.json`.
- If Flex-KD still does not beat the student baselines, diagnose hyperparameters and architecture-substitution sensitivity and resubmit.
- After a successful core result, update milestone and consider adding a second GLUE task or ablation if budget remains.

## Issues

- Exact TinyBERT 312D weights were not used for the first reproduction pass; the job uses a public 4-layer 256-hidden BERT student to preserve the same teacher-student hidden mismatch with directly downloadable artifacts.
- Audit found that the previous job script scaled down IMDB before trying the feasible full classification setting. `scripts/reproduce.sh` now uses the full IMDB train/test split, the paper's 3-epoch classification schedule, and a global unit-selection pass over the training split.
- Job `06b0d159-b05` exposed a corrupt cached teacher tokenizer file: `special_tokens_map.json` contained the HuggingFace "Entry not found" response. The canonical `bert-base-uncased` repo does not provide that optional file, so `scripts/download.sh` no longer fetches it, uses `curl --fail`, and validates required JSON files before accepting an existing download.
- The next submitted job uses a smaller 1k/class IMDB split and one training epoch to validate the complete Flex-KD pipeline within the expected job window. This is a scale-down for debugging; `scripts/reproduce.sh` remains the full core schedule.
- Job `34e233ac-430` found a checkpointing issue: `safetensors` refused to save non-contiguous tensors from `google/bert_uncased_L-4_H-256_A-4`. `method/flexkd_classification.py` now saves checkpoints with PyTorch serialization and only treats directories with both config and weights as reusable checkpoints.
- Job `3e2db799-d14` verified the pipeline but showed Flex-KD lagging baselines on the small one-epoch setting. The Flex-KD correlation loss now aligns all valid token features in the selected teacher subspace, rather than only the CLS vector, which better matches the paper's hidden-matrix formulation. The next run uses the full IMDB split and the paper's 3-epoch classification schedule.

## Deviations from Paper

- Paper setup: BERT-base teacher to TinyBERT-General-4L-312D on IMDB, 3 epochs and 3 seeds.
- This reproduction pass: BERT-base teacher to `google/bert_uncased_L-4_H-256_A-4`, 3 epochs and one seed on the full IMDB train/test split. The Flex-KD algorithm is unchanged: gradient-based global top-k teacher coordinate selection and correlation feature alignment.
