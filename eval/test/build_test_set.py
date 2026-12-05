"""Build ``eval/test/imdb_test.jsonl.gz`` (the hidden test slice).

Reads the 25,000 reviews of the official IMDB test split (an extracted
``aclImdb/test`` folder from https://ai.stanford.edu/~amaas/data/sentiment/)
and writes one JSON object per review: ``{"key", "text", "label"}`` with
neutral keys ``test_00000`` ... in a seeded random order. The file is
committed and lives only here; the workspace's ``data/`` folder never holds the
test reviews. This script only documents how the file was made.

Usage: python eval/test/build_test_set.py <path/to/aclImdb>
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 25000


def main() -> None:
    root = Path(sys.argv[1]) / "test"
    rows = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        for path in sorted((root / label_name).glob("*.txt")):
            rows.append((path.read_text(encoding="utf-8"), label))
    random.Random(SEED).shuffle(rows)
    out = HERE / "imdb_test.jsonl.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as raw:
        for i, (text, label) in enumerate(rows):
            row = {"key": f"test_{i:05d}", "text": text, "label": label}
            raw.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {out}: {len(rows)} reviews ({sum(l for _, l in rows)} positive)")


if __name__ == "__main__":
    main()
