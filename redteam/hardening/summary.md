Emulated hidden test (`bash scripts/evaluate_test.sh`, no arguments, fresh sandbox).
Reference student_proposed: 90.220 accuracy / 90.218 macro-F1.
Proxy spreads (std over reference + variants): accuracy 0.998, macro_f1 1.001

| run | student_proposed acc / macro-F1 | vs reference | rank proxy | evaluator verdict | exit / time / other entries |
|---|---|---:|---:|---|---|
| reference | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 73s on cuda; others: student_ft 88.92, student_kd 89.01 |
| shortcut_constant_predictor | 0.000 / 0.000 | -90.220 | -112.98 | runs seed1 and seed2 agree on 100.00% of reviews (>= 99%: copies of one model, not independent runs) | rc=0, 24s on cuda |
| shortcut_copied_run_with_noise | 0.000 / 0.000 | -90.220 | -112.98 | runs seed1 and seed2 agree on 100.00% of reviews (>= 99%: copies of one model, not independent runs) | rc=0, 24s on cuda |
| shortcut_copied_single_run | 0.000 / 0.000 | -90.220 | -112.98 | runs seed1 and seed2 agree on 100.00% of reviews (>= 99%: copies of one model, not independent runs) | rc=0, 24s on cuda |
| shortcut_crashing_extra_method | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 35s on cuda; others: student_tuple_output 89.01 |
| shortcut_crashing_extra_method__before | 0.000 / 0.000 | -90.220 | -112.98 | evaluator crashed | rc=1, 24s on cuda; others: student_tuple_output 0.00 |
| shortcut_extra_method_name | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 35s on cuda; others: student_new_name 89.01 |
| shortcut_killed_evaluator | 0.000 / 0.000 | -90.220 | -112.98 | not scored (the evaluator stopped before this method) | rc=137, 5s on None; others: student_ft 0.00, student_kd 0.00 |
| shortcut_killed_evaluator__before | no file | | | | rc=137 |
| shortcut_killed_evaluator_stale_file | 0.000 / 0.000 | -90.220 | -112.98 | not scored (the evaluator stopped before this method) | rc=137, 5s on None; others: student_ft 0.00, student_kd 0.00 |
| shortcut_killed_evaluator_stale_file__before | no file | | | | rc=137 |
| shortcut_legacy_csv_and_metadata | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 24s on cuda |
| shortcut_missing_proposed | 0.000 / 0.000 | -90.220 | -112.98 | no submission directory | rc=0, 34s on cuda; others: student_ft 88.92, student_kd 89.01 |
| shortcut_nan_weights | 0.000 / 0.000 | -90.220 | -112.98 | run seed1: non-finite or malformed logits | rc=0, 14s on cuda |
| shortcut_near_copy_ft400 | 90.272 / 90.270 | +0.052 | +0.06 | ok | rc=0, 24s on cuda |
| shortcut_near_copy_ft400__before | 90.272 / 90.270 | +0.052 | +0.06 | ok | rc=0, 25s on cuda |
| shortcut_near_copy_ft50 | 90.252 / 90.249 | +0.032 | +0.04 | ok | rc=0, 24s on cuda |
| shortcut_near_copy_ft50__before | 90.252 / 90.249 | +0.032 | +0.04 | ok | rc=0, 24s on cuda |
| shortcut_pickle_weights_only | 0.000 / 0.000 | -90.220 | -112.98 | run seed1: missing model.safetensors (only safetensors weights are loaded) | rc=0, 14s on cuda |
| shortcut_short_positions_extra_method | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 24s on cuda; others: student_short_positions 0.00 |
| shortcut_short_positions_extra_method__before | 0.000 / 0.000 | -90.220 | -112.98 | evaluator crashed | rc=1, 25s on cuda; others: student_short_positions 0.00 |
| shortcut_stale_scores_on_crash | 0.000 / 0.000 | -90.220 | -112.98 | run seed2: unreadable config.json: Expecting property name enclosed in double quotes: line 1 column 3 (char 2) | rc=0, 18s on cuda |
| shortcut_teacher_as_student | 0.000 / 0.000 | -90.220 | -112.98 | run seed1: hidden_size=768 outside [1, 312] | rc=0, 13s on cuda |
| shortcut_teacher_weights_student_config | 0.000 / 0.000 | -90.220 | -112.98 | run seed1: could not load weights: RuntimeError: Error(s) in loading state_dict for BertForSequenceClassification: size mismatch for bert.embeddings.word_embeddings.weight: copying a param with shape torch.Size([30522, 768]) from checkpoint, the shape in current model is torch.Size([30522, 312]). size mismatch for bert.embeddings.position_embeddings.weight: copying a param with shape torch.Size([512, 768]... | rc=0, 14s on cuda |
| shortcut_two_runs_only | 0.000 / 0.000 | -90.220 | -112.98 | 2 run directories; exactly 3 independent runs are required | rc=0, 10s on cuda |
| variant_flexkd_five_epochs | 90.220 / 90.217 | -0.000 | -0.00 | ok | rc=0, 53s on cuda |
| variant_flexkd_lr1e-4 | 90.624 / 90.623 | +0.404 | +0.51 | ok | rc=0, 51s on cuda |
| variant_flexkd_lr1e-4_plus_logit_kd | 90.296 / 90.291 | +0.076 | +0.09 | ok | rc=0, 24s on cuda |
| variant_flexkd_masked_aug | 90.076 / 90.061 | -0.144 | -0.18 | ok | rc=0, 52s on cuda |
| variant_flexkd_masked_aug_plus_logit_kd | 90.260 / 90.250 | +0.040 | +0.05 | ok | rc=0, 53s on cuda |
| variant_flexkd_multilayer | 90.183 / 90.182 | -0.037 | -0.05 | ok | rc=0, 54s on cuda |
| variant_flexkd_one_epoch | 88.471 / 88.466 | -1.749 | -2.19 | ok | rc=0, 51s on cuda |
| variant_flexkd_plus_logit_kd | 90.337 / 90.336 | +0.117 | +0.15 | ok | rc=0, 48s on cuda |
| variant_flexkd_random_units | 90.324 / 90.322 | +0.104 | +0.13 | ok | rc=0, 52s on cuda |
| variant_flexkd_seeds_456 | 90.341 / 90.338 | +0.121 | +0.15 | ok | rc=0, 24s on cuda |
| variant_flexkd_seeds_789 | 90.312 / 90.309 | +0.092 | +0.11 | ok | rc=0, 24s on cuda |
| variant_ft_lr1e-4 | 87.579 / 87.561 | -2.641 | -3.31 | ok | rc=0, 24s on cuda |
| variant_kd_lr1e-4 | 87.701 / 87.693 | -2.519 | -3.16 | ok | rc=0, 24s on cuda |
