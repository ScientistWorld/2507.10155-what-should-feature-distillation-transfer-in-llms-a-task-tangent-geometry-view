from __future__ import annotations

from pathlib import Path


def read_imdb_split(root: str | Path, split: str, limit_per_class: int | None = None):
    """Read the original aclImdb folder into text/label examples."""
    base = Path(root) / split
    examples = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        files = sorted((base / label_name).glob("*.txt"))
        if limit_per_class is not None:
            files = files[:limit_per_class]
        for path in files:
            examples.append({"text": path.read_text(encoding="utf-8"), "label": label})
    return examples


def make_train_val(examples, val_fraction: float = 0.1, seed: int = 13):
    import random

    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_fraction))
    return shuffled[n_val:], shuffled[:n_val]
