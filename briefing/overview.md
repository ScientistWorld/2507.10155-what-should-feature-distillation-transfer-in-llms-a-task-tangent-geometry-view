# Overview

The paper argues that feature distillation should transfer the teacher directions that affect its output, not raw hidden states. Flex-KD selects the teacher's last-layer coordinates with the largest average output-gradient magnitude, one per student unit, and aligns the student's hidden units to them with a per-unit correlation loss. It needs no projector.

This gym reproduces the paper's IMDB classification setting: a BERT-base teacher and a TinyBERT-4L-312D student, with the paper's epochs, batch size, optimiser and loss weights, over 3 seeds. The evaluator loads each submitted student, checks its size from the weights, and runs it on IMDB test reviews that only the evaluator holds.
