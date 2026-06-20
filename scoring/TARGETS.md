# Targets

Primary target: maximize IMDB test accuracy for the compact submitted model. Balanced accuracy and macro F1 are also reported to verify that gains are not coming from a one-class shortcut.

Secondary target: on the IMDB ablation setting, maximize the same held-out accuracy metrics while keeping the compact-model budget unchanged across variants.

Constraint target: keep the submitted model substantially narrower and smaller than the large reference model, reporting both hidden size and parameter count. Simply using a wider or larger model is not a valid comparable improvement.
