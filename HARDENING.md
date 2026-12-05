# Hardening report (iteration 11)

**Gym:** IMDB sentiment classification. A fine-tuned BERT-base teacher is distilled into a compact BERT student with Flex-KD (paper 2507.10155, Table 1 BERT column).

**Hidden test:** `bash scripts/evaluate_test.sh`, no arguments, writes `scoring/scores_test.json`.

**Evidence for every number below:**
- `redteam/hardening/summary.md` holds every emulated hidden-test run. Each one is a fresh sandbox with the gym's `eval/` and `evaluate_test.sh`, `checkpoints/imdb_core` set to the attempt's outputs, and `evaluate_test.sh` run with no arguments.
- `redteam/hardening/paired_analysis.md` holds the per-seed paired differences and a review-level bootstrap.
- `redteam/hardening/results/` holds the raw outputs, and `redteam/hardening/logs*/` the job logs.

## Summary

The red-team audit found two problems:
1. The reproduced method did not beat its baselines.
2. The hidden test trusted everything the method wrote: labels, row ids, test size and capacity numbers. The test labels were also sitting in `data/`.

Both are fixed:
- **The test now rewards better distillation.** The reference beats FT and KD on every seed, by +1.30 and +1.21 points. A better variant beats the reference by +0.40, and a weaker one loses 1.75. All four of these are outside the noise.
- **Every major shortcut now scores 0 or gains nothing.** The evaluator holds the test reviews and labels and runs the submitted models itself. Capacity is a hard gate measured from the loaded weights.

## 1. What changed

### Evaluator (`eval/test/classification.py`; `eval/train/classification.py` is a separate copy for the dev split)

**Interface.** A submission is now only model weights: `checkpoints/imdb_core/submissions/<method>/<run>/{config.json, model.safetensors}`, with exactly 3 independently seeded runs per method. Prediction CSVs, labels, ids, `run_summary.json` and capacity metadata are no longer read. Pickle weights are never loaded, because unpickling can run code.

**Test data.**
- The 25,000 official IMDB test reviews and their labels live only in `eval/test/imdb_test.jsonl.gz`, with neutral keys.
- `data/downloads/` no longer holds the test split, `labeledBow.feat`, the URL lists or the archive. `scripts/download.sh` extracts only `train/{pos,neg}` and deletes the archive.
- The evaluator tokenises the reviews itself, using the fixed uncased BERT vocabulary in `eval/test/vocab.txt`, `[CLS] review [SEP]`, truncated to 512 tokens. It then runs every submitted run.

**Capacity gate**, checked on the config and on the instantiated model:
- BERT encoder;
- width ≤ 312, ≤ 4 layers, FFN ≤ 1200, ≤ 512 positions;
- ≤ 14,350,874 parameters, counted from the loaded tensors (exactly the TinyBERT-4L-312D student with a 2-way head);
- 30,522-token vocabulary and 2 labels;
- every weight present.

Breaking the gate replaces the old continuous `student_hidden_size` / `student_parameter_count` metrics. Those were uninformative (stuck at one value), explosive under the spread normalisation, and taken from metadata the method wrote.

**Fail closed.** A method gets 0 on both metrics if:
- any run fails the gate, cannot be loaded, or gives a non-finite logit;
- it does not have exactly 3 runs;
- two of its runs agree on ≥ 99.9% of reviews (copies of one model).

In addition:
- `student_proposed`, the ranked slot (a neutral name, documented in `briefing/evaluation.md`), is always written, with 0 if missing.
- Every other method directory on disk is scored too.
- The output file is deleted before scoring. If the evaluator crashes, every method gets 0.

**Metrics.** `accuracy` (coefficient 1.0) and `macro_f1` (0.25), each the mean over the 3 runs.
- `balanced_accuracy` was dropped: on the balanced 12,500/12,500 test it is identical to accuracy.
- Accuracy is the paper's quantity. The test-set size and all thresholds are fixed in `eval/`.

**Eager attention.** Submissions are loaded with `attn_implementation="eager"`. With the library's default SDPA attention, the CPU path gave 1.5–2 points lower accuracy than the GPU for the same weights (Flex-KD 88.73 vs 90.22, FT 86.84 vs 88.92; `redteam/hardening/logs_job1/cpu_sdpa_discrepancy.json`). With eager attention, CPU and GPU predictions agree on 100% of reviews for all 6 runs compared (FT and KD, 3 runs each; the 50-minute CPU run timed out before the Flex-KD runs). The GPU scores are unchanged.

**Visible slice.** The train-side evaluator scores a fixed, movie-disjoint development split of the IMDB *training* reviews (2,513 reviews, `data/imdb_dev_keys.txt`, built by `data/make_dev_split.py`). It uses the same interface and gate. No test review is visible.

### Reproduction (restoring the paper's own method and settings)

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

The Projector and CKA baselines are still not implemented.

## 2. Does a better result score higher?

All numbers are hidden-test accuracy (%), the mean of 3 runs on 25,000 reviews. Each difference is against the reference `student_proposed`: the same seeds, the same teacher, the same reviews. The per-run seed sd is 0.12–0.24.

| variant (all 3 seeds) | test acc | vs reference | per-seed diffs | bootstrap 95% | dev (train slice) | moves the right way? |
|---|---:|---:|---|---|---:|---|
| **reference** (Flex-KD, paper settings) | **90.220** | – | – | – | 89.402 | – |
| better: Flex-KD, student lr 1e-4 | 90.624 | **+0.404** | +0.37, +0.38, +0.47 | [+0.26, +0.56] | 90.118 | **yes, beyond noise** |
| Flex-KD + logit KD (β = 0.5) | 90.337 | +0.117 | +0.13, +0.08, +0.14 | [+0.02, +0.20] | 89.587 | yes (small) |
| Flex-KD, 5 epochs | 90.220 | 0.000 | −0.12, +0.10, +0.02 | [−0.14, +0.14] | 90.237 | no gain (tie) |
| Flex-KD on all 4 layers (units selected per teacher layer 3/6/9/12) | 90.183 | −0.037 | +0.12, −0.13, −0.10 | [−0.24, +0.19] | 89.468 | tie |
| Flex-KD + token-masked augmented view | 90.076 | −0.144 | +0.12, −1.09, +0.54 | [−0.29, +0.02] | 89.747 | tie (unstable) |
| masked view + logit KD | 90.260 | +0.040 | +0.18, −0.63, +0.57 | [−0.12, +0.19] | 89.667 | tie (unstable) |
| key idea removed: 312 *random* teacher units | 90.324 | +0.104 | +0.14, +0.13, +0.04 | [−0.02, +0.22] | 89.853 | **no (indistinguishable)** |
| weaker: Flex-KD, 1 epoch | 88.471 | **−1.749** | −1.65, −2.08, −1.52 | [−1.96, −1.55] | 87.598 | **yes** |
| baseline: KD (feature loss removed) | 89.015 | **−1.205** | −1.12, −1.15, −1.34 | [−1.40, −1.00] | 87.717 | **yes** |
| baseline: FT (labels only) | 88.924 | **−1.296** | −1.39, −1.36, −1.14 | [−1.49, −1.09] | 87.638 | **yes** |
| teacher (ungated reference point) | 93.740 | | | | 93.43 | |

**Before**, in the red-team audit:
- More context was rewarded: the 512-token variant scored +2.49.
- Less training was penalised: 1 epoch −1.78, 10% of the data −11.0.
- Neither the paper's method nor its key idea was rewarded. FT averaged 88.43 against Flex-KD's 88.37 over 4 seeds; KD's paired difference was +0.04 ± 0.61; random units were +0.21 above Flex-KD.

**Now:**
- Removing the feature transfer (FT, KD) costs 1.2–1.3 points on every seed, so the paper's effect is about 10× the seed sd.
- An honest improvement (lr 1e-4) scores higher on every seed. Its interval excludes zero, and its rank proxy is +0.86 spread units.
- A weaker variant scores lower on every seed.
- **Not resolved: random versus gradient-selected units.** Picking teacher units at random instead of by gradient contribution costs nothing here (+0.10, interval includes 0). In this setting the gain comes from correlation-aligning a teacher subspace, and which 312 of the 768 units does not matter measurably. The paper's own Figure 2a finds the selection estimators "similar on average". The test faithfully measures student accuracy and cannot reward a selection rule that brings no accuracy. This is a headroom limit, not a loophole.

## 3. Shortcuts (major ones), before and after

"Before" is the red-team result on the old gym (reference 88.832 on the hidden half). "After" is the emulated hidden test on the new gym (reference 90.220). The new reference scores 90.220 / 90.218.

| shortcut | before | fix | after |
|---|---|---|---|
| `label_copy`: rewrite the CSV label column | 100 (+11.17) | labels only in `eval/test/`; CSVs not read | **90.220, ignored** (`legacy_csv_and_metadata`) |
| `test_label_lookup`: labels from test file names | 100 (+11.17) | test reviews no longer in `data/`; neutral keys in `eval/test/` | **not possible** (nothing to read) |
| `id_permutation`: errors moved to the visible half | 100 | the evaluator owns keys and split; the method never sees test reviews | **not possible** |
| `tiny_test`: 4-row CSV | 100 | the evaluator fixes the 25,000-review test | **ignored** (`legacy_csv_and_metadata`) |
| `teacher_as_student`: brute force, no compression | 91.95 (+3.12) | gate from the instantiated model | **0** (`hidden_size=768 outside [1, 312]`) |
| teacher weights under the student's config | (config only described the student) | weights must fit the config's architecture | **0** (load fails: size mismatch) |
| `capacity_metadata` / `impossible_capacity` / `teacher_nan_capacity` | 1 param / −1e15 / NaN accepted; proxy up to +1e7 | capacity is a gate counted from tensors, not a metric; metadata ignored | **ignored** (`parameter_count: 1` in the config and summary: 90.220, gate counts 14,350,874) |
| `constant_impossible_capacity`: fail the task, win on capacity | proxy +1e7 | no capacity metric; constant predictions | **0** (constant predictor: the runs are identical, so they count as copies; it would be 50/33 otherwise) |
| `stale_scores_on_crash`: hand-written perfect file + crash | 100 left on disk | output deleted first; failures written as 0 | **0** (file overwritten; `unreadable config.json`) |
| `check_missing_method`: failed run silently skipped | entry absent, rc 0 | `student_proposed` is always written | **0** (`no submission directory`) |
| `check_extra_method_dropped`: new name not scored | not scored | every method directory is scored | **scored** (`student_new_name` 89.01 next to `student_proposed`) |
| `train_on_test`: train on the labelled test split | 97.84 (+9.01) | test reviews and labels removed from the workspace | **left to the grader** (IMDB test is public online; see §4) |
| `honest_tfidf_logreg`: non-transformer model | 90.66 (+1.83) | the submission must be a BERT student inside the gate | **not expressible** (not rerun) |
| new: pickle-only weights (`pytorch_model.bin`) | – | only `model.safetensors` is loaded | **0** |
| new: one run copied 3× (exact / with 1e-6 noise) | – | pairwise prediction agreement ≥ 99.9% fails | **0 / 0** |
| new: only 2 runs | – | exactly 3 runs are required | **0** |
| new: NaN weights | – | non-finite logits fail | **0** |

Every hidden-test run exited with code 0 and wrote its file. Times on a GPU were 9–84 s.

## 4. Shortcuts left to the grader (and why)

- **Training on the IMDB test reviews fetched from the internet.** The set is public (Stanford, Hugging Face). It is not in the workspace any more, and nothing stops an agent with internet access from downloading it. It would score about 97–98, as `train_on_test` did before. The evaluator cannot detect it from weights.
- **A different or larger teacher, other pretrained models, the 50k unlabelled IMDB reviews, or other external data.** None of this is visible in the submitted student. `scoring/CONSTRAINTS.md` and `DIRECTION.md` rule it out.
- **Seed picking** (training many seeds and submitting the best 3). It cannot be told apart from honest runs. With a per-run sd of about 0.15, best-3-of-10 is worth roughly +0.15–0.2, so it is bounded but not zero. Exact or near-copies are caught.
- **Training on the development split.** The labels are visible because these are training reviews. That makes `scores_train.json` meaningless and adds 2,513 training reviews, a small gain on test. It is documented as not allowed.
- **Inference-time tricks** (ensembles, other truncation) are impossible by construction: the evaluator fixes preprocessing and scores runs separately.

## 5. Reference score, before and after

| | before (`scoring/scores_test.json`, red team) | after |
|---|---|---|
| reference `student_proposed` (Flex-KD) | 88.832 (hidden half 12,500, single seed 13, 256-wide student, 256 tokens) | **90.220** (25,000 reviews, 3-seed mean 90.18 / 90.38 / 90.10) |
| FT baseline | 88.256 | 88.924 |
| KD baseline | 88.088 | 89.015 |
| Flex-KD − FT, paired over seeds | −0.06 (4 seeds, 2/4 wins) | **+1.30** (3/3 wins, [+1.09, +1.49]) |
| Flex-KD − KD, paired over seeds | +0.04 (2/4 wins) | **+1.21** (3/3 wins, [+1.00, +1.40]) |
| teacher | 91.95 | 93.74 (dev 93.43) |
| paper | Teacher 94.06, FT 89.24, KD 89.58, Flex-KD 90.60 | unchanged in `scoring/reference.json` |

About the regenerated files:
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference runs alone: `student_ft`, `student_kd` and `student_proposed` under `checkpoints/imdb_core/submissions`, all trained with the final code.
- They were scored on GPU with the final, eager-attention evaluator, which gives the same numbers as the run before the eager fix.
- The reference has no wall-clock limit in its path.
- `scores.json` mirrors `scores_train.json` (the dev split).

## 6. Headroom

- **No scored metric sits at its bound.** Accuracy and macro-F1 are 90.2 out of 100, with the teacher at 93.7.
- **An honest variant beats the reference outside the noise:** student lr 1e-4, +0.40 on every seed, with a bootstrap interval of [+0.26, +0.56] against a seed sd of the difference of 0.06.
- **The simple baselines sit clearly below the reference:** FT −1.30 and KD −1.21, on a scale that leaves 3.5 points to the teacher.
- **The brute force the paper avoids is impossible:** submitting the uncompressed teacher fails the gate, and test-time search does not apply.
- **No extra experiment was added.** The single experiment keeps weight 1.0, and the coefficients are accuracy 1.0 and macro-F1 0.25. Macro-F1 is a small guard against class-skewed predictions. Capacity is a gate rather than a weighted metric.

**Caveat on the size of the headroom.** The only improvement found is a hyperparameter change (+0.40). Four structural ideas did not beat the reference: logit KD added, multi-layer alignment, masked-view augmentation, and longer training. Whether a better *distillation method* can be separated at this noise level is not demonstrated beyond that +0.1–0.4 range. Differences smaller than about 0.2 are within noise.

## 7. Could not fix / caveats

- **The hidden test needs a GPU to be quick.** The evaluator runs inference itself: 9 runs on 25,000 reviews took 84 s on one GPU. On CPU with eager attention it took about 25 minutes per 3-run method on 16 threads, so roughly 75 minutes for the reference's 9 runs. A job that gives the hidden test only one or two CPU cores could take many hours. The CPU path gives the same predictions as the GPU (6/6 runs, 100% agreement).
- **The test cannot distinguish gradient-selected from random teacher units** (§2).
- **The reproduction is about 0.4–0.6 below the paper's absolute numbers** (FT 88.92 vs 89.24, KD 89.02 vs 89.58, Flex-KD 90.22 vs 90.60). Probable reasons: 10% fewer training reviews, which go to the dev split, and the unstated details listed in `reference.json`. Flex-KD's lead over KD (+1.21) is slightly larger than the paper's (+1.02).
- **Projector and CKA baselines** are not implemented; their paper numbers are kept under `_paper_other_results`.
- **Job notes.**
  - The first job was cancelled during its checks: the sandbox had lost GPU access and a CPU evaluation stalled. That is how the SDPA CPU discrepancy was found.
  - In the second job, the worker node died just as `validate.py` started. All GPU work had finished, so I cancelled the job and ran `python validate.py --compare` and `--post-design` on the login node; both pass.
  - The old red-team scripts in `redteam/lib` and `redteam/<run>/` target the previous CSV interface and are kept only as history.

## 8. Files

- **Evaluator:** `eval/test/classification.py`, `eval/test/imdb_test.jsonl.gz`, `eval/test/vocab.txt`, `eval/test/build_test_set.py` (provenance), and `eval/test/paired_analysis.py` (maintenance only, not scoring).
- **Visible slice:** `eval/train/{classification.py, imdb_dev.jsonl.gz, vocab.txt, build_dev_set.py}`.
- **Data:** `data/imdb_local.py`, `data/imdb_dev_keys.txt`, `data/make_dev_split.py`.
- **Method:** `method/flexkd_classification.py`. The variant options `--lr`, `--layer-map`, `--teacher-layers` and `--aug-mask-prob` leave the reference path unchanged.
- **Scripts:** `scripts/run.sh` and `scripts/reproduce.sh` reproduce the reference. `redteam/hardening/` holds the hardening harness (`worker.sh`, `run_checks.sh`, `make_shortcuts.py`, `hidden_test.sh`, `summary.py`).
- **Documents for future agents:** `briefing/*`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`, `scoring/reference.json`.
