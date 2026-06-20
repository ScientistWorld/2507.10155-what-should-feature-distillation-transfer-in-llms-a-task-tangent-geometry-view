# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 05:02] - core_claim
- Completed the core IMDB classification reproduction with the actual Flex-KD algorithm: global gradient-magnitude teacher unit selection, top student-width teacher subspace, and correlation-based feature alignment.
- Scored teacher, supervised student, logit-KD student, and Flex-KD student prediction CSVs on the full 25,000-review IMDB test split.
- Reproduced the central claim at this scale: Flex-KD reached 88.460% accuracy, above supervised fine-tuning at 88.288% and logit KD at 88.068%, while preserving the 256-hidden student constraint.
- `python validate.py --compare` passes, including scoring schema, eval/method separation, and method-output evaluation checks.

### [2026-06-20 04:00] - method_runs
- Implemented and ran the Flex-KD classification pipeline end to end on IMDB.
- Produced prediction CSV artifacts and reusable evaluation through `scripts/evaluate.sh`.

## Stop Justification
- Completed at milestone `core_claim`; higher milestones would require additional datasets, seeds, or ablations beyond the core IMDB reproduction.
