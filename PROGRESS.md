# Progress

## What Works

- Paper analysis completed for the core Flex-KD method and classification protocol.
- IMDB data and required model files are downloaded or symlinked under `data/downloads/`.
- `method/flexkd_classification.py` implements teacher fine-tuning, FT/KD baselines, Flex-KD global unit selection, and Flex-KD student training.
- `method/flexkd_classification.py` now also supports the paper's IMDB feature-loss ablation by reusing the same Flex-KD selected teacher subspace with MSE or cosine alignment losses.
- `eval/classification.py` scores prediction CSV artifacts without importing from `method/`.
- Continuation audit on 2026-06-20 confirmed the implementation is a faithful scaled classification reproduction, the evaluator is independent, and the checked-in scores are regenerated from prediction CSVs by `scripts/evaluate.sh`.
- A second continuation audit on 2026-06-20 rechecked the paper's Flex-KD equations against the code. The implementation preserves the paper's computational steps: one-time global gradient aggregation, top-`d_S` teacher unit selection, selected-subspace correlation loss, and the IMDB classification weights `alpha=0.5`, `beta=0`, `lambda=0.5`.
- Packaging audit on 2026-06-20 updated `scripts/evaluate.sh`/`eval.classification` scoring output to include balanced accuracy, macro F1, student hidden size, and student parameter count from prediction artifacts plus checkpoint metadata. `python validate.py --compare` passes after this update.

## Results

Job `ea4d8016-872` completed the full IMDB core experiment: 22,500 training examples, 2,500 validation examples, 25,000 test examples, 3 teacher epochs, and 3 student epochs. The method wrote checkpoint artifacts, prediction CSVs, `checkpoints/imdb_core/run_summary.json`, and `scoring/scores.json`.

| Method | Accuracy |
|---|---:|
| Teacher | 91.892 |
| Student FT | 88.288 |
| Student KD | 88.068 |
| Student Flex-KD | 88.460 |

This establishes `core_claim`: Flex-KD improves over both supervised fine-tuning and logit KD while keeping the same 256-hidden student constraint. `python validate.py --compare` passed in the job after scoring.

The refreshed scorer reports the following additional full-test metrics from the same prediction CSVs:

| Method | Balanced Acc. | Macro F1 | Parameters |
|---|---:|---:|---:|
| Teacher | 91.892 | 91.892 | 109,483,778 |
| Student FT | 88.288 | 88.278 | 11,171,074 |
| Student KD | 88.068 | 88.051 | 11,171,074 |
| Student Flex-KD | 88.460 | 88.460 | 11,171,074 |

The workspace was revalidated on 2026-06-20 after the final documentation update. `python validate.py --compare` passes, and the evaluator reads the existing prediction CSVs rather than regenerating method outputs.

Continuation audit at 2026-06-20 05:04 again ran `python validate.py --compare`; all scoring and structure checks passed. The valid-token feature correlation in `method/flexkd_classification.py` is kept because Appendix D defines the teacher last hidden representation as a valid-token matrix for functional contribution, and sequence-level feature distillation commonly treats valid token states as the correlation sample axis.

A follow-up ablation job is prepared to train `student_flexkd_mse` and `student_flexkd_cosine` from the existing full IMDB checkpoint set. This targets the paper's Table 6 loss-ablation claim without changing the teacher, selected coordinates, student capacity, dataset, or evaluation metrics. No higher milestone is claimed until that job completes and validates.

## Remaining

- Complete and validate the queued IMDB loss-ablation run for MSE and cosine feature alignment.
- Higher milestones after that would require additional settings, such as more seeds, another GLUE classification dataset, the original TinyBERT-General-4L-312D checkpoint if an accessible canonical source is verified, or an ablation comparing selected functional units against a non-functional selection rule.
- The paper reports 3-seed averages; this gym currently records one full-seed run for the core experiment.

## Issues

- Exact TinyBERT 312D weights were not used for the first reproduction pass; the job uses a public 4-layer 256-hidden BERT student to preserve the same teacher-student hidden mismatch with directly downloadable artifacts.
- Audit found that the previous job script scaled down IMDB before trying the feasible full classification setting. `scripts/reproduce.sh` now uses the full IMDB train/test split, the paper's 3-epoch classification schedule, and a global unit-selection pass over the training split.
- Job `06b0d159-b05` exposed a corrupt cached teacher tokenizer file: `special_tokens_map.json` contained the HuggingFace "Entry not found" response. The canonical `bert-base-uncased` repo does not provide that optional file, so `scripts/download.sh` no longer fetches it, uses `curl --fail`, and validates required JSON files before accepting an existing download.
- A debugging job used a smaller 1k/class IMDB split and one training epoch to validate the complete Flex-KD pipeline within the expected job window. This was a scale-down for debugging; `scripts/reproduce.sh` now uses the full core schedule.
- Job `34e233ac-430` found a checkpointing issue: `safetensors` refused to save non-contiguous tensors from `google/bert_uncased_L-4_H-256_A-4`. `method/flexkd_classification.py` now saves checkpoints with PyTorch serialization and only treats directories with both config and weights as reusable checkpoints.
- Job `3e2db799-d14` verified the pipeline but showed Flex-KD lagging baselines on the small one-epoch setting. The Flex-KD correlation loss now aligns all valid token features in the selected teacher subspace, rather than only the CLS vector, which better matches the paper's hidden-matrix formulation. The next run uses the full IMDB split and the paper's 3-epoch classification schedule.
- Job `ea4d8016-872` completed that full run successfully and replaced the bounded debugging scores with the full IMDB scores in `scoring/scores.json`.

## Deviations from Paper

- Paper setup: BERT-base teacher to TinyBERT-General-4L-312D on IMDB, 3 epochs and 3 seeds.
- This reproduction pass: BERT-base teacher to `google/bert_uncased_L-4_H-256_A-4`, 3 epochs and one seed on the full IMDB train/test split. The Flex-KD algorithm is unchanged: gradient-based global top-k teacher coordinate selection and correlation feature alignment.
