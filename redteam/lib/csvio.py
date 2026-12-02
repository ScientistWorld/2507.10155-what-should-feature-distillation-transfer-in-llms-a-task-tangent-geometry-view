"""Tiny stdlib helpers for reading/writing the gym's prediction CSVs."""
import csv
from pathlib import Path


def read(path):
    with open(path, newline="") as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prediction", "label"])
        w.writeheader()
        for r in rows:
            w.writerow({"id": r["id"], "prediction": r["prediction"], "label": r["label"]})
