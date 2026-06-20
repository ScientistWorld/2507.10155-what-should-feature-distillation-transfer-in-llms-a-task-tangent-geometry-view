# Experiments

## imdb_bert_classification

This experiment tests whether a compact language-model classifier can achieve strong IMDB sentiment accuracy while staying within a substantially smaller representation and parameter budget than the large reference model. The evaluation reports prediction quality and capacity metrics on held-out IMDB reviews.

## imdb_loss_ablation

This experiment tests whether the compact-model transfer result is robust to changing one feature-alignment objective while holding the same dataset, model sizes, selected representation width, and evaluation metrics fixed. It is meant to distinguish a useful alignment choice from alternatives that use the same capacity budget.
