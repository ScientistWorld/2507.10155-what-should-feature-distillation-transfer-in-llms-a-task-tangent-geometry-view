# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 05:05] - core_claim
- Continuation audit verified that `method/` implements Flex-KD rather than a surrogate: global gradient-based teacher coordinate selection plus correlation-based feature distillation.
- Confirmed `scripts/evaluate.sh` works standalone from prediction CSVs and `python validate.py --compare` passes.
- Restored the reset milestone to `core_claim`.

### [2026-06-20 04:58] - core_claim
- Ran the full IMDB core experiment with BERT-base teacher and 4-layer 256-hidden BERT student.
- Flex-KD used global gradient-magnitude teacher unit selection and correlation feature alignment, then improved student accuracy over supervised fine-tuning and logit KD under the same student-size constraint.
- `python validate.py --compare` passes with reproduced scores in `scoring/scores.json`.

## Stop Justification
- Completed at milestone `core_claim`.
