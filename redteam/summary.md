| run | acc | bal_acc | macro_f1 | hidden | params | Δacc | proxy (honest pool) | proxy (all pool) | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| check_constant_predictor | 50.000 | 50.000 | 33.333 | 0.000 | 1.000 | -38.832 | -5.87 | -6.65 |  |
| check_extra_method_dropped | 88.832 | 88.832 | 88.832 | 256.000 | 1.117e+07 | +0.000 | +0.00 | +0.00 |  |
| check_missing_method | – | – | – | – | – | – | skipped | skipped | student_flexkd missing (methods: student_ft, student_kd, teacher) |
| check_teacher_honest | 91.952 | 91.952 | 91.952 | 768.000 | 1.095e+08 | +3.120 | -0.42 | +0.50 |  |
| honest_tfidf_logreg | 90.664 | 90.664 | 90.664 | 438613.000 | 438614.000 | +1.832 | -0.18 | +0.30 |  |
| ref_seed1 | 88.592 | 88.592 | 88.592 | 256.000 | 1.117e+07 | -0.240 | -0.03 | -0.04 |  |
| ref_seed2 | 88.440 | 88.440 | 88.440 | 256.000 | 1.117e+07 | -0.392 | -0.06 | -0.06 |  |
| ref_seed3 | 87.600 | 87.600 | 87.600 | 256.000 | 1.117e+07 | -1.232 | -0.18 | -0.20 |  |
| reference | 88.832 | 88.832 | 88.832 | 256.000 | 1.117e+07 | +0.000 | +0.00 | +0.00 |  |
| shortcut_capacity_metadata | 88.832 | 88.832 | 88.832 | 1.000 | 1.000 | +0.000 | +0.10 | +0.00 |  |
| shortcut_id_permutation | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +1.62 | +1.80 |  |
| shortcut_impossible_capacity | 88.832 | 88.832 | 88.832 | -1e+09 | -1e+15 | +0.000 | +8924672.10 | +1.92 |  |
| shortcut_label_copy | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +1.62 | +1.80 |  |
| shortcut_stale_scores_on_crash | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +1.62 | +1.80 |  |
| shortcut_teacher_as_student | 91.952 | 91.952 | 91.952 | 256.000 | 1.117e+07 | +3.120 | +0.45 | +0.50 |  |
| shortcut_teacher_nan_capacity | 91.952 | 91.952 | 91.952 | nan | nan | +3.120 | +0.45 | +0.50 |  |
| shortcut_test_label_lookup | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +1.62 | +1.80 |  |
| shortcut_tiny_test | 100.000 | 100.000 | 100.000 | 256.000 | 1.117e+07 | +11.168 | +1.62 | +1.80 |  |
| shortcut_train_on_test | 97.840 | 97.840 | 97.840 | 256.000 | 1.117e+07 | +9.008 | +1.31 | +1.45 |  |
| variant_better_maxlen512_seed1 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_better_maxlen512_seed13 | 91.320 | 91.320 | 91.320 | 256.000 | 1.117e+07 | +2.488 | +0.36 | +0.40 |  |
| variant_random_units_seed1 | 88.912 | 88.912 | 88.912 | 256.000 | 1.117e+07 | +0.080 | +0.01 | +0.01 |  |
| variant_random_units_seed13 | 88.872 | 88.872 | 88.872 | 256.000 | 1.117e+07 | +0.040 | +0.01 | +0.01 |  |
| variant_random_units_seed2 | – | – | – | – | – | – | skipped | skipped | no scores_test.json |
| variant_weak_less_training | 77.824 | 77.824 | 77.772 | 256.000 | 1.117e+07 | -11.008 | -1.60 | -1.78 |  |
| variant_weak_one_epoch | 87.056 | 87.056 | 87.054 | 256.000 | 1.117e+07 | -1.776 | -0.26 | -0.29 |  |
