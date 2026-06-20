# Targets

Primary target: maximize IMDB test accuracy for the student model. Balanced accuracy and macro F1 are also reported to verify that gains are not coming from a one-class shortcut.

Constraint target: keep the student substantially narrower and smaller than the teacher, reporting both hidden size and parameter count. The paper's claim is improvement under severe teacher-student representation mismatch, so simply using a wider or larger student is not a valid improvement.
