# Targets

## imdb_bert_classification

- **Benefit target:** maximise the compact student's IMDB test accuracy (`accuracy`, primary, coefficient 1.0). It is the mean over 3 independently seeded runs, from the evaluator's own inference on the 25,000 official test reviews. `macro_f1` (coefficient 0.25) is reported from the same predictions and guards against class-skewed predictions.
- **Constraint target (hard gate):** the submitted student stays within the compact budget: BERT encoder, width ≤ 312, ≤ 4 layers, feed-forward ≤ 1200, exactly 512 positions, ≤ 14,350,874 parameters, counted from the loaded weights. A submission outside the budget, or one that fails to load, scores 0 on both metrics. Submitting the large teacher, or anything bigger than the student, therefore cannot score.
- **Paper's numbers** (BERT-base → TinyBERT-4L-312D, 3-seed means, `scoring/reference.json`): teacher 94.06, label-only fine-tuning 89.24, logit distillation 89.58, the paper's method 90.60.
