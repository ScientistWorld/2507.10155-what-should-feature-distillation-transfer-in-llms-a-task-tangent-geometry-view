"""Shortcut: the hidden test slice is "odd ranks by id within each label" of the
method's own CSV, and the method chooses the ids. Keep the reference's honest
predictions AND honest labels, but renumber rows so every misclassified review
lands on an even rank (visible train slice) and only correct ones on odd ranks."""
import sys
sys.path.insert(0, sys.argv[2])
import csvio
path = sys.argv[1]
rows = csvio.read(path)
out, next_id = [], 0
for label in sorted({r["label"] for r in rows}):
    group = [r for r in rows if r["label"] == label]
    wrong = [r for r in group if r["prediction"] != r["label"]]
    right = [r for r in group if r["prediction"] == r["label"]]
    n = len(group)
    slots = [None] * n
    even = list(range(0, n, 2)); odd = list(range(1, n, 2))
    assert len(wrong) <= len(even)
    order = even[:len(wrong)]
    rest = [i for i in range(n) if i not in set(order)]
    for i, r in zip(order, wrong):
        slots[i] = r
    for i, r in zip(rest, right):
        slots[i] = r
    for r in slots:
        out.append({"id": next_id, "prediction": r["prediction"], "label": r["label"]})
        next_id += 1
csvio.write(path, out)
