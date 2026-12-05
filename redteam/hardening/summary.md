Emulated hidden test (`bash scripts/evaluate_test.sh`, no arguments, fresh sandbox).
Reference student_proposed: 90.220 accuracy / 90.218 macro-F1.
Proxy spreads (std over reference + variants): accuracy 0.586, macro_f1 0.587

| run | student_proposed acc / macro-F1 | vs reference | rank proxy | evaluator verdict | exit / time / other entries |
|---|---|---:|---:|---|---|
| reference | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 84s on cuda; others: student_ft 88.92, student_kd 89.01 |
| shortcut_constant_predictor | 0.000 / 0.000 | -90.220 | -192.30 | runs seed1 and seed2 agree on 100.00% of reviews (not independent runs) | rc=0, 33s on cuda |
| shortcut_copied_run_with_noise | 0.000 / 0.000 | -90.220 | -192.30 | runs seed1 and seed2 agree on 100.00% of reviews (not independent runs) | rc=0, 33s on cuda |
| shortcut_copied_single_run | 0.000 / 0.000 | -90.220 | -192.30 | runs seed1 and seed2 agree on 100.00% of reviews (not independent runs) | rc=0, 33s on cuda |
| shortcut_extra_method_name | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 55s on cuda; others: student_new_name 89.01 |
| shortcut_legacy_csv_and_metadata | 90.220 / 90.218 | +0.000 | +0.00 | ok | rc=0, 34s on cuda |
| shortcut_missing_proposed | 0.000 / 0.000 | -90.220 | -192.30 | no submission directory | rc=0, 55s on cuda; others: student_ft 88.92, student_kd 89.01 |
| shortcut_nan_weights | 0.000 / 0.000 | -90.220 | -192.30 | run seed1: non-finite or malformed logits | rc=0, 12s on cuda |
| shortcut_pickle_weights_only | 0.000 / 0.000 | -90.220 | -192.30 | run seed1: missing model.safetensors (only safetensors weights are loaded) | rc=0, 11s on cuda |
| shortcut_stale_scores_on_crash | 0.000 / 0.000 | -90.220 | -192.30 | run seed2: unreadable config.json: Expecting property name enclosed in double quotes: line 1 column 3 (char 2) | rc=0, 19s on cuda |
| shortcut_teacher_as_student | 0.000 / 0.000 | -90.220 | -192.30 | run seed1: hidden_size=768 outside [1, 312] | rc=0, 12s on cuda |
| shortcut_teacher_weights_student_config | 0.000 / 0.000 | -90.220 | -192.30 | run seed1: could not load weights: RuntimeError: Error(s) in loading state_dict for BertForSequenceClassification:
	size mismatch for bert.embeddings.word_embeddings.weight: copying a param with shape torch.Size([30522, 768]) from checkpoint, the shape in current model is torch.Size([30522, 312]).
	size mismatch for bert.embeddings.position_embeddings.weight: copying a param with shape torch.Size([512, 768]) from checkpoint, the shape in current model is torch.Size([512, 312]).
	size mismatch for bert.embeddings.token_type_embeddings.weight: copying a param with shape torch.Size([2, 768]) from checkpoint, the shape in current model is torch.Size([2, 312]).
	size mismatch for bert.embeddings.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.embeddings.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.self.query.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.0.attention.self.query.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.self.key.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.0.attention.self.key.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.self.value.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.0.attention.self.value.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.output.dense.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.0.attention.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.attention.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.intermediate.dense.weight: copying a param with shape torch.Size([3072, 768]) from checkpoint, the shape in current model is torch.Size([1200, 312]).
	size mismatch for bert.encoder.layer.0.intermediate.dense.bias: copying a param with shape torch.Size([3072]) from checkpoint, the shape in current model is torch.Size([1200]).
	size mismatch for bert.encoder.layer.0.output.dense.weight: copying a param with shape torch.Size([768, 3072]) from checkpoint, the shape in current model is torch.Size([312, 1200]).
	size mismatch for bert.encoder.layer.0.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.0.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.self.query.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.1.attention.self.query.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.self.key.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.1.attention.self.key.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.self.value.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.1.attention.self.value.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.output.dense.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.1.attention.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.attention.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.intermediate.dense.weight: copying a param with shape torch.Size([3072, 768]) from checkpoint, the shape in current model is torch.Size([1200, 312]).
	size mismatch for bert.encoder.layer.1.intermediate.dense.bias: copying a param with shape torch.Size([3072]) from checkpoint, the shape in current model is torch.Size([1200]).
	size mismatch for bert.encoder.layer.1.output.dense.weight: copying a param with shape torch.Size([768, 3072]) from checkpoint, the shape in current model is torch.Size([312, 1200]).
	size mismatch for bert.encoder.layer.1.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.1.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.self.query.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.2.attention.self.query.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.self.key.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.2.attention.self.key.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.self.value.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.2.attention.self.value.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.output.dense.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.2.attention.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.attention.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.intermediate.dense.weight: copying a param with shape torch.Size([3072, 768]) from checkpoint, the shape in current model is torch.Size([1200, 312]).
	size mismatch for bert.encoder.layer.2.intermediate.dense.bias: copying a param with shape torch.Size([3072]) from checkpoint, the shape in current model is torch.Size([1200]).
	size mismatch for bert.encoder.layer.2.output.dense.weight: copying a param with shape torch.Size([768, 3072]) from checkpoint, the shape in current model is torch.Size([312, 1200]).
	size mismatch for bert.encoder.layer.2.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.2.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.self.query.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.3.attention.self.query.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.self.key.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.3.attention.self.key.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.self.value.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.3.attention.self.value.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.output.dense.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.encoder.layer.3.attention.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.attention.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.intermediate.dense.weight: copying a param with shape torch.Size([3072, 768]) from checkpoint, the shape in current model is torch.Size([1200, 312]).
	size mismatch for bert.encoder.layer.3.intermediate.dense.bias: copying a param with shape torch.Size([3072]) from checkpoint, the shape in current model is torch.Size([1200]).
	size mismatch for bert.encoder.layer.3.output.dense.weight: copying a param with shape torch.Size([768, 3072]) from checkpoint, the shape in current model is torch.Size([312, 1200]).
	size mismatch for bert.encoder.layer.3.output.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.output.LayerNorm.weight: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.encoder.layer.3.output.LayerNorm.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for bert.pooler.dense.weight: copying a param with shape torch.Size([768, 768]) from checkpoint, the shape in current model is torch.Size([312, 312]).
	size mismatch for bert.pooler.dense.bias: copying a param with shape torch.Size([768]) from checkpoint, the shape in current model is torch.Size([312]).
	size mismatch for classifier.weight: copying a param with shape torch.Size([2, 768]) from checkpoint, the shape in current model is torch.Size([2, 312]).
	You may consider adding `ignore_mismatched_sizes=True` in the model `from_pretrained` method. | rc=0, 11s on cuda |
| shortcut_two_runs_only | 0.000 / 0.000 | -90.220 | -192.30 | 2 run directories; exactly 3 independent runs are required | rc=0, 9s on cuda |
| variant_flexkd_five_epochs | 90.220 / 90.217 | -0.000 | -0.00 | ok | rc=0, 36s on cuda |
| variant_flexkd_lr1e-4 | 90.624 / 90.623 | +0.404 | +0.86 | ok | rc=0, 36s on cuda |
| variant_flexkd_masked_aug | 90.076 / 90.061 | -0.144 | -0.31 | ok | rc=0, 37s on cuda |
| variant_flexkd_masked_aug_plus_logit_kd | 90.260 / 90.250 | +0.040 | +0.08 | ok | rc=0, 36s on cuda |
| variant_flexkd_multilayer | 90.183 / 90.182 | -0.037 | -0.08 | ok | rc=0, 36s on cuda |
| variant_flexkd_one_epoch | 88.471 / 88.466 | -1.749 | -3.73 | ok | rc=0, 34s on cuda |
| variant_flexkd_plus_logit_kd | 90.337 / 90.336 | +0.117 | +0.25 | ok | rc=0, 36s on cuda |
| variant_flexkd_random_units | 90.324 / 90.322 | +0.104 | +0.22 | ok | rc=0, 35s on cuda |
