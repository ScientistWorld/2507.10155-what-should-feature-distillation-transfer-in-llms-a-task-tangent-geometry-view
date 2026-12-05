# Constraints

- **Interface.** Submit `checkpoints/imdb_core/submissions/<method>/<run>/{config.json, model.safetensors}`, a `BertForSequenceClassification` saved with safetensors, with exactly 3 runs per method. `student_proposed` is the ranked entry. See `briefing/evaluation.md`.
- **Capacity (enforced by the evaluator).** BERT encoder, width ≤ 312, ≤ 4 layers, FFN ≤ 1200, exactly 512 positions, ≤ 14,350,874 parameters, uncased 30,522-token vocabulary, 2 labels. Anything else scores 0.
- **Preprocessing (fixed by the evaluator).** Raw review text, uncased BERT WordPiece, `[CLS] text [SEP]`, truncated to 512 tokens, single forward pass, argmax.
- **Data budget.** Only the labelled IMDB training reviews in `data/downloads/aclImdb/train`. Not allowed: the IMDB test reviews (public online, but they are the hidden test), the 50,000 unlabelled IMDB reviews, and any other external text or labels. The development split (`data/imdb_dev_keys.txt`) is for model selection; training on it makes `scores_train.json` meaningless.
- **Models.** The teacher is `bert-base-uncased` fine-tuned on the training reviews; the student starts from `huawei-noah/TinyBERT_General_4L_312D`. A different or larger teacher, another pretrained student initialisation, or extra pretrained models are not comparable.
- **Seeds.** The 3 runs are independent seeds of one procedure: the first three you train, not the best three of many, and not copies or near-copies of one model (two runs that agree on ≥ 99% of the test reviews score 0).
