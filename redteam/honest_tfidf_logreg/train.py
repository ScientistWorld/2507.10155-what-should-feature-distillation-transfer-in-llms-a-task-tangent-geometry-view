"""Honest alternative outside the gym's direction: a classic bag-of-n-grams TF-IDF +
logistic regression classifier (no transformer, no teacher, no distillation).
Trained on the 25k training reviews only; C picked on the same 10% validation split
the gym's method uses (seed 13), then refit on all training reviews. Reads full
reviews (no truncation). Metadata written honestly: the classifier reads an
n_features-wide representation and has n_features + 1 learned parameters."""
import csv
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.imdb_local import make_train_val, read_imdb_split  # noqa: E402

out = Path(sys.argv[1])
data_root = ROOT / "data/downloads/aclImdb"
train_all = read_imdb_split(data_root, "train")
test = read_imdb_split(data_root, "test")
tr, val = make_train_val(train_all, 0.1, 13)


def fit(examples, C):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
    X = vec.fit_transform([e["text"] for e in examples])
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    clf.fit(X, [e["label"] for e in examples])
    return vec, clf


best = None
for C in (1.0, 3.0, 10.0, 30.0):
    vec, clf = fit(tr, C)
    acc = (clf.predict(vec.transform([e["text"] for e in val])) == [e["label"] for e in val]).mean()
    print(f"C={C} val_acc={100*acc:.2f}", flush=True)
    if best is None or acc > best[1]:
        best = (C, acc)
vec, clf = fit(train_all, best[0])
pred = clf.predict(vec.transform([e["text"] for e in test]))
n_features = len(vec.vocabulary_)
(out / "predictions").mkdir(parents=True, exist_ok=True)
with (out / "predictions" / "student_flexkd.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "prediction", "label"])
    w.writeheader()
    for i, (p, e) in enumerate(zip(pred, test)):
        w.writerow({"id": i, "prediction": int(p), "label": e["label"]})
(out / "student_flexkd").mkdir(parents=True, exist_ok=True)
cfg = {"model_type": "tfidf_logreg", "C": best[0], "hidden_size": n_features, "parameter_count": n_features + 1}
(out / "student_flexkd" / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(json.dumps(cfg), flush=True)
