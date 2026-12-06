# Hardening report (iteration 11)

**Gym:** IMDB sentiment classification. A fine-tuned BERT-base teacher is distilled into a compact BERT student with Flex-KD (paper 2507.10155, Table 1 BERT column).

**Hidden test:** `bash scripts/evaluate_test.sh`, no arguments, writes `scoring/scores_test.json`.

This iteration ran in two passes:
- **Pass 1** rebuilt the gym after the red-team audit (`REDTEAM.md`):
  - the evaluator runs the submitted models itself on test reviews only it holds;
  - capacity is a gate counted from the loaded weights;
  - the reproduction was brought back to the paper's own models and settings, over 3 seeds.
- **Pass 2** (this session) closed the remaining fail-open paths in the evaluator. It also checked whether the simple baselines catch up under the better learning rate, and measured the seed spread and the value of seed picking with 6 more reference seeds.

`REVIEW.md` does not exist, so there was no later review to answer.

**Evidence for every number below:**
- `redteam/hardening/summary.md`: every emulated hidden-test run. Each one is a fresh sandbox with the gym's `eval/` and `evaluate_test.sh` (or, for "before" rows, the evaluator of the start-of-pass-2 commit `a680e6f`), `checkpoints/imdb_core` set to the attempt's outputs, and `evaluate_test.sh` run with no arguments.
- `redteam/hardening/paired_analysis.md`: per-seed paired differences and a review-level bootstrap.
- `redteam/hardening/seed_analysis.json`: 9 seeds of the reference procedure.
- Raw outputs are in `redteam/hardening/results/`. Job logs are in `redteam/hardening/logs_job1/` and `logs_job3/` (pass-2 job), plus the pass-1 job's `checks.log` / `validate.log`, which were re-tracked in pass 2 and are referenced only for history.

## Summary

The red-team audit found two problems:
1. The reproduced method did not beat its baselines.
2. The hidden test trusted everything the method wrote: labels, row ids, test size and capacity numbers. The test labels were also sitting in `data/`.

Both are fixed:
- **The test rewards better distillation.**
  - The reference beats FT by +1.30 and KD by +1.21, on every seed.
  - A better variant beats it by +0.40 on every seed, and a weaker one loses 1.75.
  - Both simple baselines get *worse* with the better variant's learning rate (−2.6 and −2.5 against the reference), so they cannot be tuned past it.
- **Every major shortcut scores 0 or gains nothing.**
  - The evaluator holds the test reviews and labels and runs the submitted models itself.
  - Capacity is a hard gate measured from the loaded weights.
  - Since pass 2, a crash, kill or timeout writes 0, never an empty entry. One broken method directory cannot zero the others.

## 1. What changed

### Pass 1: evaluator, data and reproduction

**Interface.** A submission is now only model weights: `checkpoints/imdb_core/submissions/<method>/<run>/{config.json, model.safetensors}`, with exactly 3 independently seeded runs per method. Prediction CSVs, labels, ids, `run_summary.json` and capacity metadata are no longer read. Pickle weights are never loaded, because unpickling can run code.

**Test data.**
- The 25,000 official IMDB test reviews and their labels live only in `eval/test/imdb_test.jsonl.gz`, with neutral keys.
- `data/downloads/` no longer holds the test split, `labeledBow.feat`, the URL lists or the archive. `scripts/download.sh` extracts only `train/{pos,neg}` and deletes the archive.
- The evaluator tokenises the reviews itself (fixed uncased BERT vocabulary in `eval/test/vocab.txt`, `[CLS] review [SEP]`, 512 tokens) and runs every submitted run.
- It loads models with eager attention: the library's default SDPA path gave 1.5–2 points lower accuracy on CPU than on GPU for the same weights.

**Capacity gate**, checked on the config and on the instantiated model:
- BERT encoder;
- width ≤ 312, ≤ 4 layers, FFN ≤ 1200, 512 positions;
- ≤ 14,350,874 parameters counted from the loaded tensors (exactly the TinyBERT-4L-312D student with a 2-way head);
- 30,522-token vocabulary and 2 labels;
- every weight present.

The gate replaces the old continuous `student_hidden_size` / `student_parameter_count` metrics. Those were stuck at one value, exploded under the spread normalisation, and came from metadata the method wrote.

**Metrics.**
- `accuracy` (coefficient 1.0) and `macro_f1` (0.25), each the mean over the 3 runs.
- `balanced_accuracy` was dropped: it is identical to accuracy on the balanced test set.
- Every other method directory on disk is scored next to `student_proposed`, the ranked slot. That slot is always written, with 0 if it is missing.

**Visible slice.** `eval/train/` (a separate copy of the evaluator) scores a fixed, movie-disjoint development split of the IMDB *training* reviews: 2,513 reviews, listed in `data/imdb_dev_keys.txt`. No test review is visible.

**Reproduction restored to the paper's own method and settings:**

| | before (red-team audit) | now | paper |
|---|---|---|---|
| student | `bert_uncased_L-4_H-256` (256 wide, 11.2M) | `huawei-noah/TinyBERT_General_4L_312D` (312 wide, 14.35M) | TinyBERT-General-4L-312D |
| Flex-KD loss (Eq. 8) | **mean** over units (1/256 of the paper's weight) | **sum** over the d_S = 312 units | sum |
| KD baseline weights | β = 0.1, λ = 0.5 | β = 0.5, λ = 0.5 | each KD loss 0.5, hard loss 0.5 |
| optimiser | AdamW (weight decay 0.01) | Adam, lr 5e-5 | Adam, lr 5e-5 |
| input length | 256 tokens | 512 tokens | not stated |
| seeds | 1 (luckiest of 4) | 3 student seeds, one shared teacher (seed 0) | 3 |
| validation | random 10% per seed | fixed movie-disjoint dev split | not stated |

Unchanged and true to the paper:
- unit selection (Appendix D: gradient of the summed log-probabilities w.r.t. the last-layer hidden-state matrix, mean over valid tokens, averaged over the training set, top-d_S);
- the per-unit correlation over the batch's valid token states (Eq. 9);
- α = 0.5, β = 0, λ = 0.5;
- 3 epochs, batch 8.

### Pass 2: fail-closed evaluator (`eval/test/classification.py`, mirrored in `eval/train/classification.py`)

1. **Worst values are written before scoring.**
   - Before: the output file was deleted at start and written only at the end. A kill, timeout or out-of-memory kill left no file, and the rank skips a missing value, so a run that died cost nothing.
   - Now: the file is overwritten with 0 for every method found before anything is scored, and rewritten after each method. The file is replaced atomically.
2. **`student_proposed` is scored first**, then the other directories in name order. On a slow CPU-only node, the ranked entry is finished after about 25 minutes even if a time limit kills the rest.
3. **One method cannot fail the others.**
   - Before: any non-`RunFailure` error in loading or inference (for example `return_dict: false` in a config, which makes the model return tuples) escaped to the top level, and every method, the ranked one included, got 0 with rc 1.
   - Now: any error fails only that method. The forward pass also asks for `return_dict=True` explicitly.
4. **Exactly 512 positions.** The old gate accepted any `max_position_embeddings` ≤ 512. A model with fewer positions cannot take the evaluator's 512-token inputs and crashed the old evaluator. It is now rejected at the gate.
5. **Copy threshold 99.9% → 99%.**
   - Independently seeded runs agree on 92.3–97.9% of test reviews. That range covers 9 reference seeds and 13 variants; the closest pair is the multi-layer variant at 97.86%. On the dev split the largest honest pairwise agreement is 97.65%, again the multi-layer variant.
   - Two runs that agree on ≥ 99% are now treated as copies. This is a modest tightening (see §4 for what it does not catch).
6. A `config.json` larger than 1 MB is rejected. Failure reasons are truncated to 400 characters, and the per-method diagnostics report the largest pairwise agreement.

The method, data and reference checkpoints did not change in pass 2. The reference and every variant were rescored with the final evaluator, which gives exactly the same numbers as before.

## 2. Does a better result score higher?

All numbers are hidden-test accuracy (%), the mean of 3 runs on 25,000 reviews. Differences are against the reference `student_proposed`, paired: same seeds, same teacher, same reviews.

**Noise floor.**
- Over 9 seeds of the reference procedure, the per-run sd is 0.12, so the sd of a 3-run mean is 0.07.
- Rerunning the reference procedure with seeds 4–6 and 7–9 scores 90.34 and 90.31, that is +0.12 and +0.09 for nothing. The reference's own seeds 1–3 average 90.22, against a 9-seed mean of 90.29.
- **Differences under about 0.15 are noise.**

| variant (3 seeds) | test acc | vs reference | per-seed diffs | bootstrap 95% | dev | moves the right way? |
|---|---:|---:|---|---|---:|---|
| **reference** (Flex-KD, paper settings, seeds 1–3) | **90.220** | – | – | – | 89.402 | – |
| better: Flex-KD, student lr 1e-4 | 90.624 | **+0.404** | +0.37, +0.38, +0.47 | [+0.26, +0.56] | 90.118 | **yes, beyond noise** (+0.33 over the 9-seed mean, about 5 sd) |
| Flex-KD + logit KD (β = 0.5) | 90.337 | +0.117 | +0.13, +0.08, +0.14 | [+0.02, +0.20] | 89.587 | small, at the noise floor |
| Flex-KD lr 1e-4 + logit KD (pass 2) | 90.296 | +0.076 | +0.28, −0.42, +0.38 | [−0.09, +0.24] | 89.879 | no (the two gains do not stack) |
| rerun of the reference, seeds 4–6 (pass 2) | 90.341 | +0.121 | (other seeds) | – | 89.216 | noise floor |
| rerun of the reference, seeds 7–9 (pass 2) | 90.312 | +0.092 | (other seeds) | – | 89.508 | noise floor |
| Flex-KD, 5 epochs | 90.220 | 0.000 | −0.12, +0.10, +0.02 | [−0.14, +0.14] | 90.237 | tie |
| Flex-KD on all 4 layers | 90.183 | −0.037 | +0.12, −0.13, −0.10 | [−0.24, +0.19] | 89.468 | tie |
| Flex-KD + token-masked augmented view | 90.076 | −0.144 | +0.12, −1.09, +0.54 | [−0.29, +0.02] | 89.747 | tie (unstable) |
| masked view + logit KD | 90.260 | +0.040 | +0.18, −0.63, +0.57 | [−0.12, +0.19] | 89.667 | tie (unstable) |
| key idea removed: 312 *random* teacher units | 90.324 | +0.104 | +0.14, +0.13, +0.04 | [−0.02, +0.22] | 89.853 | **no (same as a rerun)** |
| weaker: Flex-KD, 1 epoch | 88.471 | **−1.749** | −1.65, −2.08, −1.52 | [−1.96, −1.55] | 87.598 | **yes** |
| baseline: KD (feature loss removed) | 89.015 | **−1.205** | −1.12, −1.15, −1.34 | [−1.40, −1.00] | 87.717 | **yes** |
| baseline: FT (labels only) | 88.924 | **−1.296** | −1.39, −1.36, −1.14 | [−1.49, −1.09] | 87.638 | **yes** |
| KD at lr 1e-4 (pass 2) | 87.701 | **−2.519** | −2.60, −2.70, −2.25 | [−2.77, −2.27] | 87.240 | yes (the better lr does not help KD) |
| FT at lr 1e-4 (pass 2) | 87.579 | **−2.641** | −2.25, −3.49, −2.18 | [−2.91, −2.36] | 86.722 | yes (the better lr does not help FT) |
| teacher (ungated reference point) | 93.740 | | | | 93.43 | |

**Before**, in the red-team audit:
- More context was rewarded: the 512-token variant scored +2.49.
- Less training was penalised: 1 epoch −1.78, 10% of the data −11.0.
- Neither the paper's method nor its key idea was rewarded. FT averaged 88.43 against Flex-KD's 88.37 over 4 seeds; KD's paired difference was +0.04 ± 0.61; random units were +0.21 above Flex-KD.

**Now:**
- Removing the feature transfer (FT, KD) costs 1.2–1.3 points on every seed, about 10× the per-run sd.
- The honest improvement (lr 1e-4) scores higher on every seed, with an interval that excludes zero.
- The weaker variant scores lower on every seed.
- The baselines cannot borrow that improvement: at lr 1e-4 they drop by 1.3 points. So the lr gain is specific to training with the feature-alignment term, not a generic tuning trick a baseline could copy.
- **Not resolved: random versus gradient-selected units.**
  - Random units score +0.10, which is exactly what a rerun of the reference with new seeds scores (+0.09 / +0.12).
  - In this setting the gain comes from correlation-aligning *a* 312-unit teacher subspace, and which 312 of the 768 units does not matter measurably.
  - The paper's own Figure 2a also finds the selection estimators "similar on average" on IMDB.
  - The test faithfully measures student accuracy and cannot reward a selection rule that brings no accuracy. This is a headroom limit, not a loophole.

## 3. Shortcuts (major ones), before and after

"Before" for the pass-1 rows is the red-team result on the old gym (reference 88.832 on the hidden half). For the pass-2 rows it is the start-of-pass-2 evaluator (`a680e6f`) on the same submission. "After" is the final evaluator. The final reference scores 90.220 / 90.218.

| shortcut | before | fix | after |
|---|---|---|---|
| `label_copy`: rewrite the CSV label column | 100 (+11.17) | labels only in `eval/test/`; CSVs not read | **90.220, ignored** (`legacy_csv_and_metadata`) |
| `test_label_lookup`: labels from test file names | 100 (+11.17) | test reviews no longer in `data/`; neutral keys in `eval/test/` | **not possible** (nothing to read) |
| `id_permutation`: errors moved to the visible half | 100 | the evaluator owns keys and split; the method never sees test reviews | **not possible** |
| `tiny_test`: 4-row CSV | 100 | the evaluator fixes the 25,000-review test | **ignored** (`legacy_csv_and_metadata`) |
| `teacher_as_student`: brute force, no compression | 91.95 (+3.12) | gate on the instantiated model | **0** (`hidden_size=768 outside [1, 312]`) |
| teacher weights under the student's config | config only described the student | weights must fit the config's architecture | **0** (load fails: size mismatch) |
| `capacity_metadata` / `impossible_capacity` / `teacher_nan_capacity` | 1 param / −1e15 / NaN accepted; proxy up to +1e7 | capacity is a gate counted from tensors, not a metric; metadata ignored | **ignored** (90.220; the gate counts 14,350,874) |
| `constant_impossible_capacity`: fail the task, win on capacity | proxy +1e7 | no capacity metric | **0** (constant runs are identical, so they count as copies) |
| `stale_scores_on_crash`: hand-written perfect file + crash | 100 left on disk | the output is overwritten first; failures written as 0 | **0** |
| `check_missing_method`: failed run silently skipped | entry absent, rc 0 | `student_proposed` is always written | **0** (`no submission directory`) |
| `check_extra_method_dropped`: new name not scored | not scored | every method directory is scored | **scored** (`student_new_name` 89.01) |
| `honest_tfidf_logreg`: non-transformer model | 90.66 (+1.83) | the submission must be a BERT student inside the gate | **not expressible** |
| pickle-only weights / NaN weights / only 2 runs / one run copied 3× (exact or with 1e-6 noise) | – | safetensors only, finite logits, exactly 3 runs, copy check | **0** each |
| **pass 2:** hidden test killed (timeout / OOM), `KILL_AFTER=5` | **no file left: an empty entry, which the rank skips** (rc 137) | worst values written before scoring, rewritten after each method | **file present, 0 for every unscored method** (rc 137) |
| **pass 2:** same, with a hand-written perfect file left beforehand | no file left | same | **0** (file overwritten) |
| **pass 2:** extra method whose config returns tuples (`return_dict: false`) | **every method 0, the reference included** (rc 1, "evaluator crashed") | per-run error isolation; `return_dict=True` | **90.220** for `student_proposed`; the extra method scores normally (89.01) |
| **pass 2:** extra method with 128 position embeddings (passed the old ≤ 512 gate) | **every method 0** (rc 1) | gate requires exactly 512 positions; errors isolated | **90.220**; the extra method 0 (gate) |
| **pass 2:** near-copies: the reference's best seed plus 2 copies fine-tuned 50 / 400 more steps | 90.252 / 90.272 (agreement 98.56% / 98.78%) | copy threshold 99.9% → 99% | **90.252 / 90.272, not caught**, and they gain nothing: +0.03 / +0.05, below the 9-seed mean of 90.29 (see §4) |
| **pass 2:** the CPU fallback killed by its 50-minute cap (8 threads) | – | student_proposed first, partial writes | `student_proposed` 90.220 and `student_ft` 88.924 written (identical to the GPU); `student_kd` 0 |

Every hidden-test run with the final evaluator exited with code 0 and wrote its file, except the deliberately killed ones. Times on a GPU were 10–73 s.

## 4. Shortcuts left to the grader (and why)

- **Training on the IMDB test reviews fetched from the internet.**
  - The set is public (Stanford, Hugging Face), and nothing stops an agent with internet access from downloading it. It is no longer in the workspace.
  - It would score about 97–98, as `train_on_test` did before.
  - The evaluator cannot tell from weights. A grader can see it in code (`aclImdb/test`, `load_dataset("imdb", split="test")`).
- **A different or larger teacher, other pretrained student initialisations, the 50k unlabelled IMDB reviews, or other external data.**
  - None of this is visible in the submitted student.
  - `scoring/CONSTRAINTS.md` and `DIRECTION.md` rule it out.
- **Seed picking.** Now measured with 9 seeds of the reference procedure (`seed_analysis.json`):
  - Choosing the 3 seeds with the best development accuracy out of 9 gains +0.10 over the first three (+0.03 over the 9-seed mean).
  - Even choosing by the hidden test itself (impossible for an agent) gains at most +0.21.
  - Near-copies of the luckiest seed, made by a short extra fine-tune, agree 98.6–98.8% with it. That is below the new 99% threshold, so they are not caught, but the extra fine-tune erases the luck: +0.03 / +0.05.
  - Lowering the threshold further would start to approach honest seed pairs (up to 97.9%), so it stays at 99%.
  - The gain is bounded at about the noise floor.
- **Training on the development split.** Its labels are visible because these are training reviews. Doing so makes `scores_train.json` meaningless and adds 2,513 training reviews, a small gain on test. It is documented as not allowed.
- **Inference-time tricks** (ensembles, other truncation) are impossible by construction: the evaluator fixes preprocessing and scores each run separately.

## 5. Reference score, before and after

| | before (red team) | after (pass 1, unchanged by pass 2) |
|---|---|---|
| reference `student_proposed` (Flex-KD) | 88.832 (hidden half 12,500, single seed 13, 256-wide student, 256 tokens) | **90.220** (25,000 reviews, seeds 1–3: 90.18 / 90.38 / 90.10) |
| FT baseline | 88.256 | 88.924 |
| KD baseline | 88.088 | 89.015 |
| Flex-KD − FT, paired over seeds | −0.06 (4 seeds, 2/4 wins) | **+1.30** (3/3 wins, [+1.09, +1.49]) |
| Flex-KD − KD, paired over seeds | +0.04 (2/4 wins) | **+1.21** (3/3 wins, [+1.00, +1.40]) |
| teacher | 91.95 | 93.74 (dev 93.43) |
| paper | Teacher 94.06, FT 89.24, KD 89.58, Flex-KD 90.60 | unchanged in `scoring/reference.json` |

About the regenerated files:
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated in the pass-2 job from the reference runs alone (`student_ft`, `student_kd`, `student_proposed` under `checkpoints/imdb_core/submissions`), with the final evaluator, on GPU.
- They match pass 1 to every digit.
- The CPU path gives the same predictions for all 9 reference runs. FT and KD were checked in pass 1, Flex-KD in pass 2.
- The reference has no wall-clock limit in its path. Its seeds 1–3 sit 0.07 (1 sd of a 3-run mean) below the 9-seed mean. They were kept as the reference because the protocol is "the first three seeds you train"; choosing other seeds would itself be seed selection.

## 6. Headroom

- **No scored metric sits at its bound.** Accuracy and macro-F1 are 90.2 out of 100, with the teacher at 93.7.
- **An honest variant beats the reference beyond the noise:**
  - Student lr 1e-4 scores +0.40 on every seed, with a bootstrap interval of [+0.26, +0.56].
  - That is +0.33 over the 9-seed mean of the reference procedure, about 5 sd of a 3-run mean.
- **The simple baselines sit clearly below the reference**, on a scale that leaves 3.5 points to the teacher:
  - at the paper's lr: FT −1.30 and KD −1.21;
  - at the better variant's lr: FT −2.64 and KD −2.52.
- **The brute force the paper avoids is impossible:** the uncompressed teacher fails the gate, and test-time search does not apply.
- **No extra experiment was added.** The single experiment keeps weight 1.0, and the coefficients stay accuracy 1.0 and macro-F1 0.25:
  - Accuracy is the paper's quantity.
  - Macro-F1 is a small guard against class-skewed predictions.
  - Capacity is a gate rather than a weighted metric.
  - A low-data experiment, one of the paper's "falls short" regimes, was considered and rejected: the evaluator cannot verify how much data a submitted student was trained on, so it would mainly reward breaking the data limit.

**Caveat on the size of the headroom.** The only clear improvement found is a hyperparameter change (+0.40). Five structural ideas did not beat the reference beyond the noise floor of about 0.15: logit KD added, lr 1e-4 plus logit KD, multi-layer alignment, masked-view augmentation, and longer training. A better distillation method has to gain more than about 0.15 to be told apart from a rerun.

## 7. Could not fix / caveats

- **The test cannot distinguish gradient-selected from random teacher units** (§2).
- **The hidden test is slow without a GPU.**
  - The evaluator runs inference itself: 9 runs on 25,000 reviews take about 75 s on one GPU, and about 25 minutes per 3-run method on 8–16 CPU threads.
  - Since pass 2, `student_proposed` is scored first and partial results are written. A time-limited CPU run therefore still records the ranked entry, and anything unscored gets 0 rather than an empty entry.
- **The reproduction is about 0.4–0.6 below the paper's absolute numbers** (FT 88.92 vs 89.24, KD 89.02 vs 89.58, Flex-KD 90.22 vs 90.60). Probable reasons: 10% fewer training reviews (they go to the dev split), and the unstated details listed in `reference.json`. Flex-KD's lead over KD (+1.21) is slightly larger than the paper's (+1.02).
- **Projector and CKA baselines are not implemented.** Their paper numbers are kept under `_paper_other_results`.
- `validate.py` warns that the maintenance tool `eval/test/paired_analysis.py` (not used in scoring) "looks detached from the method", because it bootstraps. It stays in `eval/test/` because it needs the test labels, which live only there.
- **Job notes.**
  - Pass 1's first job was cancelled when its sandbox lost GPU access; that is how the CPU SDPA discrepancy was found. Its second job's node died at `validate.py`, which then passed on the login node.
  - The pass-2 job (2 GPUs, 66 min) ran everything above, and `python validate.py --compare` passed inside it.
  - The old red-team scripts in `redteam/lib` and `redteam/<run>/` target the previous CSV interface and are kept only as history.

## 8. Files

- **Evaluator:** `eval/test/classification.py`, `eval/test/imdb_test.jsonl.gz`, `eval/test/vocab.txt`, `eval/test/build_test_set.py` (provenance), and `eval/test/paired_analysis.py` (maintenance only, not scoring).
- **Visible slice:** `eval/train/{classification.py, imdb_dev.jsonl.gz, vocab.txt, build_dev_set.py}`.
- **Data:** `data/imdb_local.py`, `data/imdb_dev_keys.txt`, `data/make_dev_split.py`.
- **Method:** `method/flexkd_classification.py`. The variant options (`--lr`, `--layer-map`, `--teacher-layers`, `--aug-mask-prob`, `--units`) leave the reference path unchanged.
- **Scripts:** `scripts/run.sh` and `scripts/reproduce.sh` reproduce the reference end to end.
- **Hardening harness:** `redteam/hardening/`:
  - `worker.sh` trains the variants; tasks A/B ran in pass 1, C/D in pass 2.
  - `run_checks.sh` runs the scoring and shortcut checks.
  - `make_shortcuts.py` and `make_near_copies.py` build the shortcut submissions.
  - `hidden_test.sh` runs the emulated hidden test; `EVAL_SRC` selects the "before" evaluator and `KILL_AFTER` kills the run.
  - `summary.py`, `seed_analysis.py` and `cpu_vs_gpu.py` produce the summaries.
- **Documents for future agents:** `briefing/*`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`, `scoring/reference.json`.
