from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def accuracy_from_csv(path: Path) -> float:
    correct = 0
    total = 0
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pred = int(row["prediction"])
            label = int(row["label"])
            correct += int(pred == label)
            total += 1
    if total == 0:
        raise ValueError(f"No rows found in {path}")
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="checkpoints/imdb_core/predictions")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    pred_dir = Path(args.predictions_dir)
    summary_path = pred_dir.parent / "run_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    results = {}
    for pred_file in sorted(pred_dir.glob("*.csv")):
        method = pred_file.stem
        hidden_size = summary.get("student_hidden_size", 256)
        if method == "teacher":
            hidden_size = summary.get("teacher_hidden_size", 768)
        results[method] = {
            "accuracy": accuracy_from_csv(pred_file),
            "student_hidden_size": float(hidden_size),
        }

    if not results:
        raise FileNotFoundError(f"No prediction CSVs found in {pred_dir}")

    output = {
        "experiments": {
            "imdb_bert_classification": {
                "results": results,
            }
        }
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
