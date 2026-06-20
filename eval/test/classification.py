from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


SLICE = "test"
CORE_EXPERIMENT = "imdb_bert_classification"
LOSS_ABLATION_EXPERIMENT = "imdb_loss_ablation"
CORE_METHODS = {"teacher", "student_ft", "student_kd", "student_flexkd"}
LOSS_ABLATION_METHODS = {"teacher", "student_flexkd_mse", "student_flexkd_cosine", "student_flexkd"}


def load_rows(path: Path) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    seen_ids: set[int] = set()
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "prediction", "label"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for raw in reader:
            row_id = int(raw["id"])
            if row_id in seen_ids:
                raise ValueError(f"Duplicate id {row_id} in {path}")
            seen_ids.add(row_id)
            rows.append(
                {
                    "id": row_id,
                    "prediction": int(raw["prediction"]),
                    "label": int(raw["label"]),
                }
            )
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def stratified_half(rows: list[dict[str, int]]) -> list[dict[str, int]]:
    by_label: dict[int, list[dict[str, int]]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    selected: list[dict[str, int]] = []
    for label_rows in by_label.values():
        for rank, row in enumerate(sorted(label_rows, key=lambda item: item["id"])):
            if rank % 2 == 1:
                selected.append(row)
    return sorted(selected, key=lambda item: item["id"])


def classification_metrics(rows: list[dict[str, int]]) -> dict[str, float]:
    labels = sorted({row["label"] for row in rows})
    correct = sum(row["prediction"] == row["label"] for row in rows)
    total = len(rows)

    recalls: list[float] = []
    f1s: list[float] = []
    for label in labels:
        tp = sum(row["prediction"] == label and row["label"] == label for row in rows)
        fp = sum(row["prediction"] == label and row["label"] != label for row in rows)
        fn = sum(row["prediction"] != label and row["label"] == label for row in rows)
        support = tp + fn
        recalls.append(tp / support if support else 0.0)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp) / denom if denom else 0.0)

    return {
        "accuracy": 100.0 * correct / total,
        "balanced_accuracy": 100.0 * sum(recalls) / len(recalls),
        "macro_f1": 100.0 * sum(f1s) / len(f1s),
    }


def hidden_size_for_method(method: str, pred_dir: Path, summary: dict) -> float:
    run_dir = pred_dir.parent
    config_path = run_dir / method / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if "hidden_size" in config:
            return float(config["hidden_size"])

    by_method = summary.get("hidden_size", {})
    if isinstance(by_method, dict) and method in by_method:
        return float(by_method[method])
    raise ValueError(
        f"Missing hidden-size metadata for {method}. Provide {config_path} "
        "with hidden_size or a run_summary.json hidden_size map."
    )


def bert_parameter_count_from_config(config: dict) -> float | None:
    required = {
        "vocab_size",
        "hidden_size",
        "max_position_embeddings",
        "type_vocab_size",
        "num_hidden_layers",
        "intermediate_size",
        "num_attention_heads",
    }
    if required.difference(config):
        return None

    vocab_size = int(config["vocab_size"])
    hidden = int(config["hidden_size"])
    max_positions = int(config["max_position_embeddings"])
    type_vocab = int(config["type_vocab_size"])
    layers = int(config["num_hidden_layers"])
    intermediate = int(config["intermediate_size"])
    num_labels = int(config.get("num_labels", 2))

    embeddings = (vocab_size + max_positions + type_vocab) * hidden
    embeddings += 2 * hidden

    per_layer = 0
    per_layer += 4 * ((hidden * hidden) + hidden)
    per_layer += (hidden * intermediate) + intermediate
    per_layer += (intermediate * hidden) + hidden
    per_layer += 4 * hidden

    pooler = (hidden * hidden) + hidden
    classifier = (hidden * num_labels) + num_labels
    return float(embeddings + (layers * per_layer) + pooler + classifier)


def parameter_count_for_method(method: str, pred_dir: Path, summary: dict) -> float:
    run_dir = pred_dir.parent
    config_path = run_dir / method / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if "parameter_count" in config:
            return float(config["parameter_count"])
        estimated = bert_parameter_count_from_config(config)
        if estimated is not None:
            return estimated

    by_method = summary.get("parameter_count", {})
    if isinstance(by_method, dict) and method in by_method:
        return float(by_method[method])
    raise ValueError(
        f"Missing parameter-count metadata for {method}. Provide {config_path} "
        "with parameter_count or a run_summary.json parameter_count map."
    )


def experiment_methods_from_predictions(pred_dir: Path) -> dict[str, list[str]]:
    method_names = sorted(path.stem for path in pred_dir.glob("*.csv"))
    core_methods = [method for method in method_names if method in CORE_METHODS]
    loss_methods = [method for method in method_names if method in LOSS_ABLATION_METHODS]
    experiments = {}
    if core_methods:
        experiments[CORE_EXPERIMENT] = core_methods
    if {"student_flexkd_mse", "student_flexkd_cosine"}.intersection(loss_methods):
        experiments[LOSS_ABLATION_EXPERIMENT] = loss_methods
    return experiments


def experiment_methods_from_train_scores(train_scores: Path, pred_dir: Path) -> dict[str, list[str]]:
    if not train_scores.exists():
        return experiment_methods_from_predictions(pred_dir)

    data = json.loads(train_scores.read_text())
    experiments = data.get("experiments", {})
    out = {}
    for experiment_name in (CORE_EXPERIMENT, LOSS_ABLATION_EXPERIMENT):
        experiment = experiments.get(experiment_name, {})
        results = experiment.get("results", {})
        if isinstance(results, dict) and results:
            out[experiment_name] = sorted(results)
    if not out:
        raise ValueError(f"No scored experiment results found in {train_scores}")
    return out


def score_prediction_file(pred_file: Path, pred_dir: Path, summary: dict) -> dict[str, float]:
    rows = stratified_half(load_rows(pred_file))
    if not rows:
        raise ValueError(f"Test split selected no rows from {pred_file}")

    counts = Counter(row["label"] for row in rows)
    if min(counts.values()) == 0:
        raise ValueError(f"Test split has an empty label bucket for {pred_file}")

    metrics = classification_metrics(rows)
    metrics["student_hidden_size"] = hidden_size_for_method(pred_file.stem, pred_dir, summary)
    metrics["student_parameter_count"] = parameter_count_for_method(pred_file.stem, pred_dir, summary)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="checkpoints/imdb_core/predictions")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    pred_dir = Path(args.predictions_dir)
    summary_path = pred_dir.parent / "run_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    methods_by_experiment = experiment_methods_from_train_scores(Path(args.train_scores), pred_dir)
    if not methods_by_experiment:
        raise FileNotFoundError(f"No methods found in {pred_dir} or {args.train_scores}")

    experiments = {}
    for experiment_name, method_names in methods_by_experiment.items():
        results = {}
        for method in method_names:
            pred_file = pred_dir / f"{method}.csv"
            if not pred_file.exists():
                raise FileNotFoundError(f"Missing prediction CSV for train-scored method {method}: {pred_file}")
            results[method] = score_prediction_file(pred_file, pred_dir, summary)
        experiments[experiment_name] = {"results": results}

    output = {
        "metadata": {
            "slice": SLICE,
            "split": "label-stratified odd ranks by example id",
            "matched_train_scores": str(args.train_scores),
        },
        "experiments": experiments,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
