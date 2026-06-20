# Overview

The paper argues that feature distillation should transfer teacher directions that affect model outputs, rather than raw hidden states. Flex-KD implements this by selecting functionally important teacher hidden coordinates using gradients and aligning that selected subspace to a smaller student with a correlation loss.

This workspace reproduces the core classification setting on IMDB with a BERT-base teacher and a smaller BERT student, including baseline predictions and reusable accuracy scoring.
