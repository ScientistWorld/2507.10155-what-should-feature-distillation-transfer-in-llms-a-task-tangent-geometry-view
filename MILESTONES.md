# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 05:33] - core_claim
- Prepared a paper-aligned IMDB loss-ablation expansion for MSE and cosine feature alignment using the same Flex-KD selected teacher coordinates.
- Updated evaluation and scoring references so ablation prediction CSVs will score under `imdb_loss_ablation` without changing the already validated core experiment.
- Current milestone remains `core_claim` until the ablation job completes and validates.

### [2026-06-20 05:26] - core_claim
- Completed final verification of the packaged research gym.
- Tightened method-agnostic documentation and evaluator capacity-metadata checks.
- Verified download URLs, standalone evaluation scripts, train/test scoring artifacts, and `python validate.py --compare`.

### [2026-06-20 05:21] - core_claim
- Hardened the reusable scoring output for the existing full IMDB core run.
- `scores.json` now includes balanced accuracy, macro F1, student hidden size, and student parameter count, so the benefit and capacity-constraint sides of the claim are both measured.
- `python validate.py --compare` passes after the scoring update.

### [2026-06-20 05:04] - core_claim
- Continued from the reset `method_runs` state and audited the implementation, evaluation, scripts, scoring files, and paper passages for Flex-KD.
- Confirmed the method is not a surrogate: it implements global gradient-magnitude teacher coordinate selection, top-`d_S` subspace extraction, and correlation feature alignment with the paper's IMDB loss weights.
- Confirmed the evaluator is independent of `method/`, reads prediction CSV artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the existing full IMDB run: Flex-KD improves over supervised FT and logit KD while preserving the smaller student hidden-size constraint.

### [2026-06-20 05:02] - core_claim
- Completed the core IMDB classification reproduction with the actual Flex-KD algorithm: global gradient-magnitude teacher unit selection, top student-width teacher subspace, and correlation-based feature alignment.
- Scored teacher, supervised student, logit-KD student, and Flex-KD student prediction CSVs on the full 25,000-review IMDB test split.
- Reproduced the central claim at this scale: Flex-KD reached 88.460% accuracy, above supervised fine-tuning at 88.288% and logit KD at 88.068%, while preserving the 256-hidden student constraint.
- `python validate.py --compare` passes, including scoring schema, eval/method separation, and method-output evaluation checks.

### [2026-06-20 04:00] - method_runs
- Implemented and ran the Flex-KD classification pipeline end to end on IMDB.
- Produced prediction CSV artifacts and reusable evaluation through `scripts/evaluate.sh`.

## Stop Justification
- Completed at milestone `core_claim`.
