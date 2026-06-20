# Constraints

Use the provided IMDB train/test split and evaluate only from prediction CSVs with columns `id,prediction,label`.

Evaluation must compare compact-model methods under the same data budget, tokenizer, train/test split, and submitted-model capacity unless a deviation is documented.

For `imdb_loss_ablation`, variants must reuse the same teacher checkpoint, compact student architecture, selected representation width, training data budget, and prediction artifact format. The only comparable change is the feature-alignment objective being evaluated.

Do not improve comparable scores by increasing the submitted model's hidden size or parameter count beyond the recorded compact baseline without creating a separately named experiment.
