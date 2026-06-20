# Constraints

Use the provided IMDB train/test split and evaluate only from prediction CSVs with columns `id,prediction,label`.

The teacher may be fine-tuned on the training split, but evaluation must compare student methods under the same data budget, tokenizer, train/test split, and pretrained student architecture unless a deviation is documented.

Do not improve scores by increasing the student hidden size beyond the configured 4-layer 256-hidden BERT student without creating a separately named experiment.
