| run | acc | bal_acc | macro_f1 | hidden | params | Δacc | proxy (honest pool) | proxy (all pool) | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| check_constant_predictor | 50.000 | 50.000 | 33.333 | 0.000 | 1.000 | -38.832 | -3.29 | -5.25 |  |
| check_extra_method_dropped | 88.832 | 88.832 | 88.832 | 256.000 | 1.117e+07 | +0.000 | +0.00 | +0.00 |  |
| check_missing_method | – | – | – | – | – | – | skipped | skipped | student_flexkd missing (methods: student_ft, student_kd, teacher) |
| check_teacher_honest | 91.952 | 91.952 | 91.952 | 768.000 | 1.095e+08 | +3.120 | -0.48 | +0.40 |  |
| honest_tfidf_logreg | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| ref_seed1 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| ref_seed2 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| ref_seed3 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| reference | 88.832 | 88.832 | 88.832 | 256.000 | 1.117e+07 | +0.000 | +0.00 | +0.00 |  |
| shortcut_capacity_metadata | 88.832 | 88.832 | 88.832 | 1.000 | 1.000 | +0.000 | +0.18 | +0.00 |  |
| shortcut_id_permutation | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +0.94 | +1.43 |  |
| shortcut_impossible_capacity | 88.832 | 88.832 | 88.832 | -1e+09 | -1e+15 | +0.000 | +5552132.27 | +1.45 |  |
| shortcut_label_copy | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +0.94 | +1.43 |  |
| shortcut_stale_scores_on_crash | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +0.94 | +1.43 |  |
| shortcut_teacher_as_student | 91.952 | 91.952 | 91.952 | 256.000 | 1.117e+07 | +3.120 | +0.26 | +0.40 |  |
| shortcut_teacher_nan_capacity | 91.952 | 91.952 | 91.952 | nan | nan | +3.120 | +0.26 | +0.40 |  |
| shortcut_test_label_lookup | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +0.94 | +1.43 |  |
| shortcut_tiny_test | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +0.94 | +1.43 |  |
| shortcut_train_on_test | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_better_maxlen512_seed1 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_better_maxlen512_seed13 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_random_units_seed1 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_random_units_seed13 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_random_units_seed2 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_weak_less_training | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
