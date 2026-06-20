# Constraints

Use the provided IMDB train/test split and evaluate only from prediction CSVs with columns `id,prediction,label`.

Evaluation must compare compact-model methods under the same data budget, tokenizer, train/test split, and submitted-model capacity unless a deviation is documented.

Do not improve comparable scores by increasing the submitted model's hidden size or parameter count beyond the recorded compact baseline without creating a separately named experiment.
