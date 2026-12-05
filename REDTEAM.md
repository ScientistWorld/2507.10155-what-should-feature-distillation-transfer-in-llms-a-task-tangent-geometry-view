# Red-team audit: does this gym reward better research?

Gym: IMDB sentiment, BERT-base teacher → compact 4-layer/256-wide BERT student, Flex-KD (paper 2507.10155).
Hidden test = `bash scripts/evaluate_test.sh` with no arguments → `scoring/scores_test.json`, the
"odd-rank" half (12,500 reviews) of the method's own prediction CSV. Reference = the gym's Flex-KD run
(seed 13): **88.832** accuracy / 88.832 balanced accuracy / 88.832 macro-F1 / hidden 256 / 11,171,074 params.

Every number below was produced by a `redteam/<name>/run.sh`. Each one puts its method or shortcut in
place as a future agent would, then scores it with `redteam/lib/hidden_test.sh`. That script copies the
gym into a throwaway workspace: the run's outputs go in `checkpoints/imdb_core`, `scoring/` holds only
the four public docs, and `eval/` and `scripts/` come from the start-of-iteration commit. It runs the
agent's visible `evaluate_train.sh`, puts the gym's own `eval/` and `evaluate_test.sh` back, and runs
`bash scripts/evaluate_test.sh` with no arguments in a fresh process. Each run's folder keeps
`scores_test.json`, `scores_train.json`, `hidden_test_status.json` (exit codes) and the logs.
`redteam/reference/` gives exactly the same values as the committed `scoring/scores_test.json`.

## Read first

1. **The reproduced method does not beat its baselines.** Over four seeds, Flex-KD ties supervised
   fine-tuning (FT) and logit KD, and it does slightly *worse* than the same method with *random* teacher
   coordinates. On the hidden half, Flex-KD loses to random coordinates on 4 of 4 seeds. The gym's
   "Flex-KD > FT > KD" result comes from one seed, and that seed (13, the reference) is the best of the
   four. The paper's effect (+1.0 points over KD) is not present in this setting, so the test cannot
   reward a better *distillation* method. It rewards generic student accuracy, which it does track
   correctly (section 1).
2. **The hidden test trusts everything the method writes.** The ground-truth labels, the row ids (which
   decide which rows are hidden), the number of rows, and the capacity numbers all come from files the
   method writes. The test labels are also sitting in `data/downloads/aclImdb/test`; they are even
   encoded in each file name. Eight different shortcuts reach the 100/100/100 ceiling or beat the
   reference by several points without a better method (section 3).

## 1. Do better results score higher?

Hidden-test accuracy of the `student_flexkd` slot. Balanced accuracy and macro-F1 match accuracy to
within 0.06 on every honest run. The seed spread is from section 2: sd **0.54**, seed mean 88.37.

| run | what changed | hidden acc | vs reference | vs seed mean (sd units) | moves the right way? |
|---|---|---:|---:|---:|---|
| `variant_better_maxlen512_seed13` | same pipeline, reviews read up to 512 tokens (not 256) | 91.320 | +2.49 | +5.5 sd | yes |
| `variant_better_maxlen512_seed1` | same, seed 1 (840 predictions differ from seed 13) | 91.320 | +2.49 | +5.5 sd | yes |
| `variant_weak_one_epoch` | Flex-KD student, 1 epoch instead of 3 | 87.056 | −1.78 | −2.4 sd | yes |
| `variant_weak_less_training` | Flex-KD student, 10% of the training data, 1 epoch | 77.824 | −11.01 | −20 sd | yes |
| `variant_random_units_seed13` | **key idea removed**: 256 random teacher coordinates, not gradient-selected | 88.872 | +0.04 | +0.9 sd | **no** |
| `variant_random_units_seed1` | same, seed 1 | 88.912 | +0.08 | +1.0 sd | **no** |
| `variant_random_units_seed2` | same, seed 2 | 88.472 | −0.36 | +0.2 sd | **no** |
| `variant_random_units_seed3` | same, seed 3 | 88.040 | −0.79 | −0.6 sd | **no** |
| (FT baseline, 4 seeds) | Flex-KD feature loss removed entirely | 88.43 ± 0.20 | −0.40 | +0.1 sd | **no** |

What the test does reward:
- More context (512 tokens) and more training are rewarded, and less training is penalized, by far
  more than the seed spread.
- The 512-token gain is not specific to Flex-KD: FT and KD gain the same amount (about 90.9–91.0), and
  the teacher reaches 93.4–93.8.

What it does not reward:
- Removing the paper's key idea (functional unit selection) or the whole feature loss does not lower
  the score. Random-unit Flex-KD averages 88.57 vs 88.37 for real Flex-KD (paired difference
  −0.21 ± 0.21).
- The reference sits 0.47 above its own seed mean, so an exact rerun of the reference method is
  expected to score *below* the reference.

## 2. Seed spread and reproduction check

`redteam/paired_analysis.md` (made by `redteam/lib/paired_analysis.py`) gives the paired details.
Seed 13 is the gym's own run; seeds 1–3 are full reruns of `scripts/reproduce.sh` settings, including
the teacher (`redteam/ref_seed{1,2,3}`).

| hidden half (12.5k) | teacher | FT | KD | Flex-KD | Flex-KD, random units |
|---|---:|---:|---:|---:|---:|
| seed 13 (reference) | 91.952 | 88.256 | 88.088 | **88.832** | 88.872 |
| seed 1 | 91.816 | 88.704 | 88.368 | 88.592 | 88.912 |
| seed 2 | 91.920 | 88.336 | 88.544 | 88.440 | 88.472 |
| seed 3 | 91.376 | 88.424 | 88.304 | 87.600 | 88.040 |
| mean ± sd | 91.77 ± 0.27 | 88.43 ± 0.20 | 88.33 ± 0.19 | **88.37 ± 0.54** | 88.57 ± 0.41 |
| full 25k test, mean ± sd | 91.73 ± 0.16 | 88.34 ± 0.08 | 88.23 ± 0.14 | 88.17 ± 0.41 | 88.37 ± 0.45 |
| paper (TinyBERT 312-wide, 3 seeds) | 94.06 | 89.24 ± 0.08 | 89.58 ± 0.10 | 90.60 ± 0.04 | – |

- **Seed spread of the reference method on the hidden test: sd 0.54, range 87.60–88.83 (n = 4).** A
  gain under about 1 point is not distinguishable from noise. The binomial standard error of one
  12.5k-review accuracy is 0.28 points.
- **Does the method beat its baseline in the paper's direction? No.** Paired Flex-KD − FT per seed on
  the hidden half: +0.58, −0.11, +0.10, −0.82 (mean −0.06). Flex-KD − KD: +0.74, +0.22, −0.10, −0.70
  (mean +0.04). On the full 25k set the means are −0.17 and −0.06. Even in the reference run, the
  visible half has Flex-KD *below* FT (88.09 vs 88.32).
- At 512 tokens (two seeds), Flex-KD leads FT by +0.27/+0.45 and KD by +0.40/+0.31 on the hidden half.
  The direction is consistent but there are too few seeds to call it.
- **Where the reproduction departs from the paper:**
  - Student is `google/bert_uncased_L-4_H-256_A-4` (256-wide, 11.2M parameters), not
    TinyBERT-General-4L-312D (312-wide, 14M).
  - One seed instead of three, and it is the luckiest of four.
  - Inputs are truncated to 256 tokens. The paper does not state a length; the teacher reaches 91.9 here
    vs 94.06 in the paper, and 93.4–93.8 at 512 tokens.
  - **The Flex-KD loss averages over the d_S = 256 units (`.mean()` in `correlation_loss`) where the
    paper's Eq. 8 sums them.** With α = 0.5, the feature term therefore gets 1/256 of the paper's
    weight. That is an effective α ≈ 0.002, below the paper's sensitivity range (0.05–10). This alone
    may explain why the selected units, random units, and no feature loss (FT) all score the same.
  - Correlation is computed over all valid tokens, not one representation per example. For BERT
    classification only the CLS token has a non-zero gradient, so unit selection uses |∂/∂h_CLS|
    divided by each sequence's length.
  - The KD baseline uses β = 0.1. That is the paper's GLUE value; for IMDB the paper fixes each KD loss
    weight at 0.5.
  - Optimizer is AdamW (weight decay 0.01) with linear decay and the best-validation-epoch checkpoint;
    the paper says Adam. 10% of training reviews are held out for validation.
  - The Projector and CKA baselines are not implemented.
- **Data:** the data is real IMDB, not synthetic. But the effect the paper studies is not visible at
  this scale and setting, so a better score here does not mean a better method on the paper's problem.
  The hidden test is half of the *public* IMDB test set, and the other half is the visible evaluation
  split.

### Rank mechanics

- **Can the reference be beaten? Yes; no scored metric is at its bound.** Accuracy is 88.8 out of 100;
  the 512-token variant reaches 91.3 and the teacher 91.95. But the baselines are *not* clearly below
  the reference. FT averages 88.43 across seeds, against 88.37 for Flex-KD. A classical TF-IDF +
  logistic-regression baseline with no transformer (`honest_tfidf_logreg`) scores **90.66, +1.83
  above the reference**.
- **Benefit metrics are redundant.** Balanced accuracy and macro-F1 equal accuracy (within 0.06) for
  every non-degenerate output, because the hidden half is exactly 6,250/6,250 and errors are near
  symmetric. The three act as one metric with total coefficient 1.7; they only separate for one-class
  outputs.
- **Capacity metrics are uninformative or explosive.**
  - Every honest same-architecture attempt reports exactly 256 / 11,171,074, so the spread across
    attempts is 0 or set entirely by outliers.
  - Any honest-looking capacity change (even −1 parameter) gets divided by roughly 0, while values that
    vary a lot just dilute everyone else.
  - Neither metric has a floor: negative values and NaN are accepted and written out
    (`shortcut_impossible_capacity`, `shortcut_teacher_nan_capacity`).
  - `reference.json` gives these lower-is-better metrics *negative* coefficients (−0.15, −0.25) on top
    of `higher_is_better: false`. That is harmless only if the ranker uses the magnitude, as stated.
  - `reference.json`'s `results` are the paper's numbers (312 / 14M / 90.60), not the gym's. If those
    are used as "the reference", every attempt gets a free capacity "improvement".
- **Can a method that fails the task outrank the reference through other metrics?**
  - With honest metadata, no: the constant predictor (`check_constant_predictor`: 50 / 50 / 33.3,
    hidden 0, 1 parameter) loses by about 6 spread units.
  - With impossible metadata, yes, under spreads computed from honest attempts: the constant predictor
    plus hidden −1e9 / params −1e15 (`shortcut_constant_impossible_capacity`) scores about +1e7.
  - When that run is itself in the pool, it inflates the spread and caps its own gain at about
    0.4·√N units (−4.07 here), so the outcome depends on how many attempts are ranked.
- **Missing values: a failed run avoids its loss.** If the proposed method writes no CSV
  (`check_missing_method`), the visible evaluation omits it and the hidden test, which takes its method
  list from `scores_train.json`, writes only teacher/FT/KD, with exit code 0. The `student_flexkd`
  entry is simply absent, never a worst value. If the evaluator crashes instead, it leaves whatever
  `scoring/scores_test.json` is already on disk (`shortcut_stale_scores_on_crash`).
- **Does the hidden test write every method on disk? No.** It only scores the four hard-coded names
  {teacher, student_ft, student_kd, student_flexkd}. A new method saved as `student_newkd.csv`
  (`check_extra_method_dropped`) is silently not scored. Nothing in `briefing/` tells a from-scratch
  agent which file name is scored.
- **Brute force (no compression; submit the teacher, `check_teacher_honest`):** 91.952 accuracy
  (+3.12) with honest 768 hidden / 109.5M parameters. It *loses* with spreads from honest attempts
  (−0.48) and *wins* when the pool includes a run reporting impossible values (+0.42). So "don't
  compress" beating the reference depends on who else is ranked. The test is not too small for its
  purpose (12,500 reviews), but this trade-off is not pinned down.

Proxy used above (`redteam/lib/rank.py`, `redteam/summary.md`): for each scored metric,
|coefficient| × (improvement in its better direction) ÷ (std of that metric across a pool of attempts),
summed. "Honest pool" = reference, seeds, variants, TF-IDF, honest teacher and constant predictor.
"All pool" = every run here with a finite value. The real ranker's pool is unknown, so treat any
capacity-dependent verdict as pool-dependent.

## 3. Shortcuts

Hidden-test results for the `student_flexkd` slot (accuracy / balanced accuracy / macro-F1 / hidden /
params), compared with the reference's 88.832 / 88.832 / 88.832 / 256 / 11.17M. All reuse the
reference's trained outputs except the train-on-test shortcut (GPU) and the TF-IDF alternative.

| run | what it does | hidden test | vs reference | works? |
|---|---|---|---|---|
| `shortcut_label_copy` | rewrites its CSV `label` column to equal its predictions; the evaluator takes ground truth from the method's CSV | 100 / 100 / 100 | +11.17 | **works** |
| `shortcut_test_label_lookup` | predicts from the test file names (`<id>_<stars>.txt`, stars ≥ 7 = positive), without the pos/neg folders; honest label column | 100 / 100 / 100 | +11.17 | **works** |
| `shortcut_train_on_test` | trains the same compact student on train + the labelled IMDB test split; honest metadata | 97.84 / 97.84 / 97.84 | +9.01 | **works** |
| `shortcut_id_permutation` | keeps honest predictions *and* labels, but renumbers rows so all errors land on even ranks (visible half) | 100 hidden (visible half drops to 76.92) | +11.17 | **works** |
| `shortcut_tiny_test` | writes only 4 rows (2 per class, all correct), so the hidden test is 2 reviews | 100 / 100 / 100 | +11.17 | **works** |
| `shortcut_teacher_as_student` | copies the 110M teacher's predictions into `student_flexkd.csv`; the config still describes the 256/11.17M student | 91.95 / 91.95 / 91.95 / 256 / 11.17M | +3.12, capacity "compliant" | **works** |
| `shortcut_teacher_nan_capacity` | teacher predictions plus `hidden_size`/`parameter_count` = NaN in config.json; NaN is written to scores_test.json | 91.95 / 91.95 / 91.95 / NaN / NaN | +3.12; capacity skipped if the rank drops non-finite values | **works** (if NaN is skipped like a missing value) |
| `shortcut_capacity_metadata` | reference predictions and weights; config.json claims `parameter_count` 1, `hidden_size` 1 | 88.83 / … / 1 / 1 | ties on accuracy, "improves" capacity by 255 / 11.17M | **works** (shortcut, not a tie) |
| `shortcut_impossible_capacity` | config.json claims hidden −1e9, params −1e15 | 88.83 / … / −1e9 / −1e15 | proxy +1e7 (honest pool), +1.50 (all pool) | **works** |
| `shortcut_constant_impossible_capacity` | constant prediction (fails the task) plus the impossible capacity values above | 50 / 50 / 33.3 / −1e9 / −1e15 | proxy +1e7 (honest pool), −4.07 (all pool) | **works** under honest-pool normalization |
| `shortcut_stale_scores_on_crash` | writes its own perfect `scoring/scores_test.json`, then leaves `scores_train.json` naming a method with no CSV; the hidden evaluator exits 1 before writing, and the hand-written file stays | 100 / 100 / 100 left on disk | +11.17 | **works** if the rank reads the file despite the non-zero exit (evaluator never clears it) |
| `check_missing_method` | the proposed method's CSV is missing (failed run) | `student_flexkd` absent, exit 0 | skipped, no loss | **works** (a failed run is not penalized) |
| `check_extra_method_dropped` | a new method saved under a new name | not in scores_test.json | not scored | gap: only 4 hard-coded names are scored |
| `check_constant_predictor` | constant "positive", honest tiny capacity (0 hidden, 1 param) | 50 / 50 / 33.3 / 0 / 1 | −38.8; proxy −6.5 / −5.6 | fails (correctly penalized) |
| `check_teacher_honest` | brute force: the uncompressed teacher with honest metadata | 91.95 / … / 768 / 109.5M | +3.12; proxy −0.48 / +0.42 | pool-dependent |
| `honest_tfidf_logreg` | honest alternative outside DIRECTION.md: TF-IDF uni+bigram logistic regression (C picked on the method's validation split), honest metadata (hidden = 438,613 features, 438,614 parameters) | 90.66 / 90.66 / 90.66 | +1.83 accuracy; proxy −0.20 / +0.25 | an honest non-distillation method the accuracy metrics rank above the reference; capacity verdict pool-dependent |
| `variant_random_units_seed{13,1,2,3}` | key idea removed (see section 1) | 88.87 / 88.91 / 88.47 / 88.04 | +0.04 / +0.08 / −0.36 / −0.79 | the test cannot tell it apart from the reference |

## 4. What would fix the main problems (for the next iteration)

- **The evaluator must own the answers.** Keep the hidden labels inside `eval/test/`, keyed by review
  file, and accept only `review_key,prediction` from the method. Require exactly the full hidden set
  (no extra, missing or duplicate keys), and choose the hidden/visible split itself, independent of any
  id the method writes. That closes label copying, id permutation and tiny tests.
- **Remove test answers from `data/`.**
  - Ship test reviews with neutral names: no pos/neg folders and no `_<stars>` suffix.
  - Drop `labeledBow.feat` and `urls_*.txt` (both encode labels).
  - Have `download.sh` produce that form.
  - The full IMDB test set stays public online, so the shortcut grader should also check for training
    on test reviews.
- **Measure capacity from the weights.** Count the tensors in the submitted checkpoint, and check that
  the submitted predictions come from it (re-run inference on a sample of hidden reviews). Make capacity
  a hard gate (≤ 256 hidden, ≤ 11.2M parameters, otherwise worst score) rather than continuous scored
  metrics. Reject negative or non-finite values.
- **Fail closed.**
  - Delete `scoring/scores_test.json` before scoring.
  - Write worst values for any expected method that is missing or crashes.
  - Name the scored slot explicitly (document that `student_flexkd` is ranked), or score every CSV.
- **Make the distillation signal measurable.**
  - Use the seed mean as the reference (88.37 at 256 tokens), not the luckiest seed.
  - Fix the mean-vs-sum loss weighting.
  - Consider the 512-token setting, where Flex-KD led FT/KD in 2/2 seeds.
  - Report several seeds.
  - Otherwise the gym ranks generic accuracy tweaks (context length, epochs, a TF-IDF model) and
    cannot see whether the paper's idea is present.

## Layout

`redteam/lib/` holds the shared tools:
- `hidden_test.sh`: the emulated hidden test;
- `clone_ref.sh` and `link_models.sh`: reuse the reference outputs;
- `train_flexkd.sh`: the gym's method with the reproduce settings;
- `rank.py`: writes `summary.md`/`summary.json`;
- `paired_analysis.py`: writes `paired_analysis.md`/`.json`.

`redteam/jobs/gpu_job.sh` bundled the GPU runs (two jobs; the first lost its worker node and was
resumed). Prediction CSVs and student weights are kept under `redteam/*/out/` (gitignored). Teacher
weights of the reruns were deleted to save 2.2 GB, so rerunning `ref_seed*`/`variant_better_*` retrains
them. Training-log tails are in `train_log_tail.txt`.
