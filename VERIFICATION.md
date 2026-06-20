# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. That milestone remains justified: the full IMDB core experiment has prediction artifacts and scores, the method code implements the paper's Flex-KD computation for the reproduced setting, and validation passed from existing method outputs.

## Issues Found

- Minor: A loss-ablation experiment had been added to `reference.json`, `scoring/EXPERIMENTS.md`, and target/constraint docs, but no ablation prediction artifacts or `scores.json` entries were present. Since the final gym is scored only on experiments in `scores.json`, this created a misleading public scoring surface.
- Cosmetic: Generated Python cache directories were present in the visible workspace tree.

## Fixes Applied

- Removed the unscored ablation experiment from `reference.json` and restored the reproduced core experiment weight to `1.0`.
- Updated `eval/classification.py`, `eval/train/classification.py`, and `eval/test/classification.py` so they report only the reproduced `imdb_bert_classification` experiment.
- Removed unscored ablation targets from `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, `CHECKLIST.md`, `PROGRESS.md`, `MILESTONES.md`, `scripts/run.sh`, and `scripts/reproduce.sh`.
- Verified every URL in `scripts/download.sh` with `curl -I -L --max-time 15`; all returned HTTP 200.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.
- Removed generated `__pycache__` directories from the workspace tree.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can use the method implementation and artifacts; from-scratch agents get method-agnostic problem and evaluation files. The evaluation scores prediction CSVs only, enforces compact-model capacity metadata, and includes benefit metrics plus capacity constraints.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: one-seed IMDB reproduction with a public 256-hidden compact-model substitute for the paper's exact 312-hidden student checkpoint
