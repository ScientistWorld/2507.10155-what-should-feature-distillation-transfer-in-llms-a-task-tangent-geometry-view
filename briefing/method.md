# Method

Flex-KD estimates which final-layer teacher hidden coordinates most influence the teacher output. It computes gradients of the summed teacher log-probabilities with respect to the final hidden states, averages absolute gradient magnitudes over valid tokens and training examples, and selects the top coordinates matching the student hidden width.

During student training, the selected teacher subspace is aligned to the student final hidden state with a batch correlation loss. The classification reproduction combines this Flex-KD feature loss with supervised cross-entropy using the paper's classification weights.
