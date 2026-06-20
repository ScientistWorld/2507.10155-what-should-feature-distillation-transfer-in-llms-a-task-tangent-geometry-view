# Direction

Work within compact language-model classification under a large-model-to-small-model transfer setting with a hidden-dimension mismatch. Valid improvements should preserve the problem setting: train a smaller model for the same task and data budget while respecting the representation-width and parameter-count constraints.

For ablation-style improvements, stay within the same feature-transfer family and compare methods through the provided prediction CSV interface rather than changing the task, data, or capacity budget.

Switching to an unrelated architecture search, ensembling, a larger submitted model, or external labeled data is outside this gym's direction unless it is recorded as a new, non-comparable experiment.
