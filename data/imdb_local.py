"""IMDB training data for the compact-student experiment.

Only the official IMDB *training* reviews are available in this workspace
(``data/downloads/aclImdb/train/{pos,neg}``, fetched by ``scripts/download.sh``).
They are split into a fixed training set (22,487 reviews) and a fixed,
movie-disjoint development set (2,513 reviews, keys in ``data/imdb_dev_keys.txt``).
The development set is what ``scripts/evaluate_train.sh`` scores; do not train
on it if you want that score to mean anything. The IMDB test reviews are not in
this workspace: the hidden test evaluator holds them.

Each example is ``{"key": "pos/123_9.txt", "text": <raw review>, "label": 0|1}``
with label 1 = positive. Texts are returned exactly as stored (including the
``<br />`` tags); the evaluators feed the same raw text to the model.
"""
from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = DATA_DIR / "downloads" / "aclImdb"
DEV_KEYS_FILE = DATA_DIR / "imdb_dev_keys.txt"


def read_imdb_train(root: str | Path = DEFAULT_ROOT) -> list[dict]:
    """All 25,000 labelled IMDB training reviews, sorted by key."""
    base = Path(root) / "train"
    examples = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        for path in sorted((base / label_name).glob("*.txt")):
            examples.append(
                {"key": f"{label_name}/{path.name}", "text": path.read_text(encoding="utf-8"), "label": label}
            )
    if not examples:
        raise FileNotFoundError(f"No IMDB training reviews under {base}; run scripts/download.sh")
    return examples


def load_dev_keys(path: str | Path = DEV_KEYS_FILE) -> set[str]:
    return set(Path(path).read_text().split())


def train_dev_split(root: str | Path = DEFAULT_ROOT) -> tuple[list[dict], list[dict]]:
    """(train, dev): the fixed split every method and both evaluators use."""
    dev_keys = load_dev_keys()
    examples = read_imdb_train(root)
    train = [ex for ex in examples if ex["key"] not in dev_keys]
    dev = [ex for ex in examples if ex["key"] in dev_keys]
    if len(dev) != len(dev_keys):
        raise ValueError(f"Expected {len(dev_keys)} dev reviews, found {len(dev)}")
    return train, dev
