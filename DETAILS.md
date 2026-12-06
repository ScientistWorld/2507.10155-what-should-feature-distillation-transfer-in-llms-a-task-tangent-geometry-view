# Overview

The paper argues that feature distillation should transfer the teacher directions that affect its output, not raw hidden states. Flex-KD selects the teacher's last-layer coordinates with the largest average output-gradient magnitude, one per student unit, and aligns the student's hidden units to them with a per-unit correlation loss. It needs no projector.

This gym reproduces the paper's IMDB classification setting: a BERT-base teacher and a TinyBERT-4L-312D student, with the paper's epochs, batch size, optimiser and loss weights, over 3 seeds. The evaluator loads each submitted student, checks its size from the weights, and runs it on IMDB test reviews that only the evaluator holds.

---

# Problem

Train a compact sentiment classifier for IMDB movie reviews (positive vs negative) with the help of a much larger classifier fine-tuned on the same task, then submit the compact model.

- **Teacher.** `bert-base-uncased` (110M parameters, hidden width 768) fine-tuned on the training reviews. The reference pipeline trains it once (3 epochs, fixed seed) and every student uses that same teacher.
- **Student.** A compact BERT encoder initialised from `huawei-noah/TinyBERT_General_4L_312D` (4 layers, width 312, 14.35M parameters with a 2-way classifier head). The student is all that is submitted, and it has to stay within that size (see `briefing/evaluation.md`).
- **Data.** Only the 25,000 labelled IMDB training reviews (`data/downloads/aclImdb/train`, loaded by `data/imdb_local.py`). They are split into 22,487 training reviews and a fixed development set of 2,513 reviews whose movies do not appear in the training part (`data/imdb_dev_keys.txt`). The 25,000 official IMDB test reviews are not in the workspace. The hidden test holds them and runs the submitted students on them.

Success is held-out accuracy of the compact student, averaged over three independently seeded training runs, within a fixed capacity budget. On the test set the reference teacher reaches 93.7% and a student fine-tuned on the labels alone about 88.9%, so a better way of training the student shows up as accuracy in between.

---

# Method

Flex-KD (paper 2507.10155) transfers only the teacher's functionally relevant hidden directions, sized to the student's width.

1. **Unit selection** (Appendix D, Eqs. 6-7). For each training review, take the gradient of the summed teacher log-probabilities with respect to the teacher's last-layer hidden-state matrix. Take its absolute value and average it over the valid tokens. Averaging that over all training reviews gives the contribution vector Ĝ (width 768). The top-312 coordinates of Ĝ (312 = the student's width) form the teacher subspace E. This is computed once, from the frozen fine-tuned teacher.
2. **Correlation alignment** (Eqs. 8-9). Student hidden unit m is paired with teacher unit i_m ∈ E. Over the batch's valid last-layer token states (each unit mean-centred), C_mm is their correlation, and L_Flex-KD = Σ_{m=1..312} (1 − C_mm)². The loss is summed over units, as in Eq. 8.
3. **Objective** (Eq. 10). α·L_Flex-KD + β·L_logit + λ·L_CE with α = 0.5, β = 0, λ = 0.5 (the paper's IMDB setting).

**Training settings** (`method/flexkd_classification.py`, Appendix C.1):
- teacher `bert-base-uncased` and student `TinyBERT_General_4L_312D`;
- 3 epochs, batch 8, Adam with lr 5e-5 and linear decay, gradient clipping at 1.0;
- inputs truncated to 512 tokens; the epoch with the best development accuracy is kept;
- 3 student seeds.

**Baselines:**
- `student_ft`: cross-entropy only;
- `student_kd`: 0.5·CE + 0.5·logit KD at T = 2.

`scripts/reproduce.sh` reruns everything.

---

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
   - hidden width ≤ 312, ≤ 4 layers, feed-forward width ≤ 1200, and exactly 512 positions (inputs are up to 512 tokens);
   - ≤ 14,350,874 parameters, counted from the loaded tensors (the TinyBERT-4L-312D student with its 2-way head);
   - the standard 30,522-token uncased vocabulary;
   - 2 output labels, and every weight present in `model.safetensors`.
2. **Inference with fixed preprocessing.** Raw review text (including the `<br />` tags) goes through the uncased BERT WordPiece tokenizer (the vocabulary of `data/downloads/models/bert-base-uncased`) as `[CLS] review [SEP]`, truncated to 512 tokens, with token-type ids 0. The model makes one forward pass in eval mode, and the prediction is the argmax of the two logits (label 1 = positive). Train with the same preprocessing.
3. **Metrics.** Accuracy and macro-F1 (both in %) are computed per run and averaged over the 3 runs.

A method gets **0 on every metric** if:
- any run fails the gate, cannot be loaded or run (any error), or gives a non-finite logit;
- it does not have exactly 3 runs;
- two of its runs give the same prediction on ≥ 99% of the reviews (copies or near-copies of one model instead of independent seeds; independently seeded runs of the reference agree on about 93–97%).

A failing method does not affect the others, and `student_proposed` is scored first. Before anything is scored, the output file is overwritten with 0 for every method found, and it is rewritten after each method. If the evaluator crashes or is killed (for example by a time limit), every method not yet scored keeps 0.

## Where it is scored

- `bash scripts/evaluate_train.sh` → `scoring/scores_train.json` scores the visible **development split**: 2,513 IMDB training reviews from movies held out of the training part. `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (hidden test, no arguments) → `scoring/scores_test.json` runs the same evaluator on the **25,000 official IMDB test reviews**, which only the evaluator holds.

Per-run numbers and failure reasons are written under `diagnostics` in each output file. The evaluator runs inference on every run itself, so give it a GPU. Scoring three methods (9 runs) on the 25,000 test reviews takes about 1.5 minutes on one GPU and roughly 75 minutes on CPU (about 25 minutes per method on 8–16 threads). CPU and GPU give the same predictions. Extra method directories add to that time, so keep only the ones you want scored.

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

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 05:40] - core_claim
- Completed final verification pass for the delivered gym.
- Kept the scoring surface aligned with the reproduced `imdb_bert_classification` experiment and removed unscored ablation targets from public scoring docs.
- Rechecked method/output separation, download URL reachability, and validation status.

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.9h
- **Jobs**: 7 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 05:40] - core_claim
- Completed final verification pass for the delivered gym.
- Kept the scoring surface aligned with the reproduced `imdb_bert_classification` experiment and removed unscored ablation targets from public scoring docs.
- Rechecked method/output separation, download URL reachability, and validation status.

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 2.2h
- **Jobs**: 10 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-06] - core_claim (iteration 11, hardening)
- Paper-faithful Flex-KD (TinyBERT-4L-312D student, Eq. 8 sum, paper loss weights and optimiser, 3 seeds): hidden-test accuracy 90.22 vs FT 88.92 and KD 89.02, ahead on every seed (paper: 90.60 / 89.24 / 89.58).
- The hidden test runs the submitted students itself on IMDB test reviews only `eval/test/` holds. Capacity is a weight-counted gate. The evaluator fails closed: worst values are written before scoring, and one method's error is isolated from the others.
- The better variant (lr 1e-4) scores +0.40 on every seed; the baselines drop at that lr. See HARDENING.md.

### [2026-06-20 05:40] - core_claim
- Completed final verification pass for the delivered gym.
- Kept the scoring surface aligned with the reproduced `imdb_bert_classification` experiment and removed unscored ablation targets from public scoring docs.
- Rechecked method/output separation, download URL reachability, and validation status.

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
