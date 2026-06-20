# Progress

## What Works

- Paper analysis completed for the core Flex-KD method and classification protocol.
- IMDB data and required model files are downloaded or symlinked under `data/downloads/`.
- `method/flexkd_classification.py` implements teacher fine-tuning, FT/KD baselines, Flex-KD global unit selection, and Flex-KD student training.
- `eval/classification.py` scores prediction CSV artifacts without importing from `method/`.

## Results

No reproduced results yet. The next submitted GPU job will train and evaluate the full IMDB core experiment.

## Remaining

- Run the submitted job and inspect `scoring/scores.json`.
- If Flex-KD does not beat the student baselines, diagnose training scale/hyperparameters and resubmit.
- After a successful core result, update milestone and consider adding a second GLUE task or ablation if budget remains.

## Issues

- Exact TinyBERT 312D weights were not used for the first reproduction pass; the job uses a public 4-layer 256-hidden BERT student to preserve the same teacher-student hidden mismatch with directly downloadable artifacts.
- Audit found that the previous job script scaled down IMDB before trying the feasible full classification setting. `scripts/reproduce.sh` now uses the full IMDB train/test split, the paper's 3-epoch classification schedule, and a global unit-selection pass over the training split.

## Deviations from Paper

- Paper setup: BERT-base teacher to TinyBERT-General-4L-312D on IMDB, 3 epochs and 3 seeds.
- This reproduction pass: BERT-base teacher to `google/bert_uncased_L-4_H-256_A-4`, 3 epochs and one seed on the full IMDB train/test split. The Flex-KD algorithm is unchanged: gradient-based global top-k teacher coordinate selection and correlation feature alignment.
