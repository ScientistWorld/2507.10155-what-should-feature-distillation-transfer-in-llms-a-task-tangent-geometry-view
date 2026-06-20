# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 04:20] - none
- Read the paper and identified Flex-KD as gradient-based functional subspace selection plus correlation feature distillation.
- Implemented the IMDB classification reproduction pipeline, reusable evaluator, download script, and container setup.
- Audited the existing workspace and changed the reproduction job to use the full IMDB split with the paper's 3-epoch classification schedule before submitting.

### [2026-06-20 04:28] - none
- Reviewed failed job `06b0d159-b05`; it exited before training because `special_tokens_map.json` in a shared BERT cache was a saved HuggingFace 404 body.
- Repaired `data/downloads/models/bert-base-uncased` to a complete local model directory and updated `scripts/download.sh` to validate JSON files and use `curl --fail`.
- Prepared a bounded GPU validation job on a 1k/class IMDB split to verify the full method and evaluator before retrying the full schedule.

### [2026-06-20 04:34] - none
- Reviewed failed job `34e233ac-430`; it successfully trained the teacher and supervised student on the bounded split but crashed while saving the student checkpoint.
- Fixed checkpoint saving to use PyTorch serialization for non-contiguous student tensors and added a checkpoint-completeness guard so partial directories do not get reused.
- Prepared a retry of the bounded end-to-end job, reusing the completed teacher checkpoint and continuing through FT, KD, Flex-KD, and evaluation.

### [2026-06-20 04:42] - method_runs
- Job `3e2db799-d14` completed end-to-end on a bounded 1k/class IMDB split and wrote `scoring/scores.json`.
- The actual Flex-KD pipeline ran: teacher fine-tuning, supervised and KD baselines, gradient-based unit selection, Flex-KD feature distillation, prediction artifacts, and artifact-only evaluation.
- The bounded result did not support the core claim because Flex-KD scored 74.30%, below FT at 77.75% and KD at 81.30%; prepared a corrected full-scale retry rather than claiming `core_claim`.

### [2026-06-20 04:57] - core_claim
- Job `ea4d8016-872` completed the full IMDB core experiment with 22,500 training examples, 2,500 validation examples, 25,000 test examples, 3 teacher epochs, and 3 student epochs.
- Flex-KD scored 88.46% test accuracy with a 256-hidden student, ahead of supervised FT at 88.288% and logit KD at 88.068% under the same hidden-size constraint.
- `python validate.py --compare` passed, confirming `scoring/scores.json`, reference comparison, import separation, artifact-only evaluation, and absence of committed `shared/` paths.
