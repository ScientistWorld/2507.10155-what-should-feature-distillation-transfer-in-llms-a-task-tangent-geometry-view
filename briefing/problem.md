# Problem

Train a compact sentiment classifier for IMDB movie reviews (positive vs negative) with the help of a much larger classifier fine-tuned on the same task, then submit the compact model.

- **Teacher.** `bert-base-uncased` (110M parameters, hidden width 768) fine-tuned on the training reviews. The reference pipeline trains it once (3 epochs, fixed seed) and every student uses that same teacher.
- **Student.** A compact BERT encoder initialised from `huawei-noah/TinyBERT_General_4L_312D` (4 layers, width 312, 14.35M parameters with a 2-way classifier head). The student is all that is submitted, and it has to stay within that size (see `briefing/evaluation.md`).
- **Data.** Only the 25,000 labelled IMDB training reviews (`data/downloads/aclImdb/train`, loaded by `data/imdb_local.py`). They are split into 22,487 training reviews and a fixed development set of 2,513 reviews whose movies do not appear in the training part (`data/imdb_dev_keys.txt`). The 25,000 official IMDB test reviews are not in the workspace. The hidden test holds them and runs the submitted students on them.

Success is held-out accuracy of the compact student, averaged over three independently seeded training runs, within a fixed capacity budget. On the test set the reference teacher reaches 93.7% and a student fine-tuned on the labels alone about 88.9%, so a better way of training the student shows up as accuracy in between.
