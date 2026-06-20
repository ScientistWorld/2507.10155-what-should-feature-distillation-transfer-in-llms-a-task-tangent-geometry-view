# Overview

The paper argues that feature distillation should transfer teacher directions that affect model outputs, rather than raw hidden states. Flex-KD implements this by selecting functionally important teacher hidden coordinates using gradients and aligning that selected subspace to a smaller student with a correlation loss.

This workspace reproduces the core classification setting on IMDB with a BERT-base teacher and a smaller BERT student, including baseline predictions and reusable accuracy scoring.

---

# Problem

Train a compact language-model classifier for IMDB sentiment classification using the provided training reviews, then predict labels for held-out IMDB reviews.

Success is measured by student test accuracy while preserving the compression setting: the student representation must remain substantially narrower than the teacher representation.

---

# Method

Flex-KD estimates which final-layer teacher hidden coordinates most influence the teacher output. It computes gradients of the summed teacher log-probabilities with respect to the final hidden states, averages absolute gradient magnitudes over valid tokens and training examples, and selects the top coordinates matching the student hidden width.

During student training, the selected teacher subspace is aligned to the student final hidden state with a batch correlation loss. The classification reproduction combines this Flex-KD feature loss with supervised cross-entropy using the paper's classification weights.

---

# Evaluation

Methods write prediction CSV files under `checkpoints/imdb_core/predictions/` with columns `id,prediction,label`. `scripts/evaluate.sh` calls `eval.classification` and writes `scoring/scores.json`.

The primary metric is accuracy in percent. The constraint metric is student hidden size, which guards against improving accuracy by removing the teacher-student dimension mismatch central to the task.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 21m | **GPU**: 0.3h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 05:05] - core_claim
- Continuation audit verified that `method/` implements Flex-KD rather than a surrogate: global gradient-based teacher coordinate selection plus correlation-based feature distillation.
- Confirmed `scripts/evaluate.sh` works standalone from prediction CSVs and `python validate.py --compare` passes.
- Restored the reset milestone to `core_claim`.

### [2026-06-20 04:58] - core_claim
- Ran the full IMDB core experiment with BERT-base teacher and 4-layer 256-hidden BERT student.
- Flex-KD used global gradient-magnitude teacher unit selection and correlation feature alignment, then improved student accuracy over supervised fine-tuning and logit KD under the same student-size constraint.
- `python validate.py --compare` passes with reproduced scores in `scoring/scores.json`.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
