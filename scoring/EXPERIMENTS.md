# Experiments

## imdb_bert_classification

This experiment tests whether a smaller student can improve sentiment classification accuracy when distilled from a stronger teacher while retaining a much smaller hidden representation. The evaluation reports teacher, supervised/logit baselines when available, and the proposed student output accuracy, balanced accuracy, macro F1, hidden size, and parameter count on held-out IMDB reviews.
