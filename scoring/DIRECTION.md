# Direction

Improve **how the compact student is trained from the large teacher**: what information to transfer from the teacher, how to measure and weight it, and how to combine it with the label loss and the training schedule. The student's architecture and size stay fixed, and the data budget stays the labelled IMDB training reviews. A better method gives a higher mean test accuracy over three seeds for the same student.

Outside this gym's direction:
- a larger or differently shaped student (the gate rejects it);
- a different or larger teacher, other pretrained models, or external or unlabelled data;
- training on the development or test reviews;
- ensembles, or changes to inference-time preprocessing (the evaluator fixes those);
- choosing seeds after the fact.
