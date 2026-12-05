"""Build the fixed, movie-disjoint development split of the IMDB training reviews.

The IMDB test set is made of movies that never appear in the training set, so
the development split is drawn the same way: whole movies (grouped by the IMDB
URL listed for each review in ``urls_{pos,neg}.txt``) are moved out of the
training reviews, in a seeded random order, skipping any movie that would push a
class past 1,260 reviews, until both classes hold at least 1,240 reviews. The result is
written to ``data/imdb_dev_keys.txt`` (one review key per line, e.g.
``pos/123_9.txt``) and committed; this script only documents how it was made.

Usage: python data/make_dev_split.py [data/downloads/aclImdb]
"""
from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

PER_CLASS = 1250
SLACK = 10
SEED = 2507


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/downloads/aclImdb") / "train"
    by_movie: dict[str, list[str]] = defaultdict(list)
    for label_name in ("neg", "pos"):
        urls = (root / f"urls_{label_name}.txt").read_text().split()
        for path in (root / label_name).glob("*.txt"):
            review_id = int(path.stem.split("_")[0])
            by_movie[urls[review_id]].append(f"{label_name}/{path.name}")

    movies = sorted(by_movie)
    random.Random(SEED).shuffle(movies)
    dev: list[str] = []
    counts = {"pos": 0, "neg": 0}
    for movie in movies:
        if min(counts.values()) >= PER_CLASS - SLACK:
            break
        keys = by_movie[movie]
        add = {c: sum(k.startswith(c + "/") for k in keys) for c in counts}
        if any(counts[c] + add[c] > PER_CLASS + SLACK for c in counts):
            continue
        dev.extend(sorted(keys))
        for c in counts:
            counts[c] += add[c]

    out = Path(__file__).resolve().parent / "imdb_dev_keys.txt"
    out.write_text("\n".join(sorted(dev)) + "\n")
    n_pos = sum(key.startswith("pos/") for key in dev)
    print(f"wrote {out}: {len(dev)} reviews ({n_pos} pos / {len(dev) - n_pos} neg)")


if __name__ == "__main__":
    main()
