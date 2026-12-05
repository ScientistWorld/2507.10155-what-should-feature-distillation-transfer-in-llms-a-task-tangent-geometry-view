"""Build ``eval/train/imdb_dev.jsonl.gz`` (the visible development slice).

Reads the review keys listed in ``data/imdb_dev_keys.txt`` from the extracted
IMDB training reviews and writes one JSON object per review:
``{"key": "pos/123_9.txt", "text": ..., "label": 0|1}`` (1 = positive).
The file is committed; this script only documents how it was made.

Usage: python eval/train/build_dev_set.py [data/downloads/aclImdb]
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else WORKSPACE / "data/downloads/aclImdb") / "train"
    keys = (WORKSPACE / "data" / "imdb_dev_keys.txt").read_text().split()
    out = HERE / "imdb_dev.jsonl.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as raw:
        for key in keys:
            text = (root / key).read_text(encoding="utf-8")
            row = {"key": key, "text": text, "label": int(key.startswith("pos/"))}
            raw.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {out}: {len(keys)} reviews")


if __name__ == "__main__":
    main()
