# Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; each invokes its own slice module and defaults to `scoring/scores_train.json` / `scoring/scores_test.json` respectively.
- Checked for hardcoded method defaults; both slices discover prediction CSVs, and the test slice can restrict itself to methods present in train scores.
- Checked for train/test leakage; neither slice imports from the other, and shared logic is duplicated rather than imported across the split.
- Checked that evaluators read method artifacts (`checkpoints/imdb_core/predictions/*.csv` plus method config/summary metadata) rather than rerunning the method inline.
- Checked for forbidden score stubs; `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both slice wrapper scripts.

## Changed

- Added `student_parameter_count` to both train and test slice evaluators. The metric is computed from each method's config when possible, with support for explicit `parameter_count` metadata and summary fallbacks.
- Added complete metric descriptions in `scoring/reference.json` for all active metrics.
- Added `student_parameter_count` to `scoring/reference.json` as a capacity constraint so future methods cannot improve the visible benefit metrics merely by scaling up the student.

## Runtime Concerns For Runner Iteration

- The train/test split is a label-stratified even/odd partition over the existing IMDB test prediction artifact. It is lightweight and balanced, but it is still an IID split; it mainly detects row-level overfitting and metric gaming, not domain-shift robustness.
- `student_parameter_count` is based on config or summary metadata instead of loading checkpoint tensors. This avoids expensive or framework-specific evaluation, but a future submission with missing or dishonest metadata could weaken the capacity constraint. The runner should confirm future methods provide credible config/metadata.
- The current prediction CSV format contains only hard labels, so calibration or confidence-sensitive metrics cannot be added without changing the method artifact contract.
