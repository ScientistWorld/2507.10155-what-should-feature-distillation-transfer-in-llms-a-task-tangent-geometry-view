"""Paired comparisons on the hidden test (gym maintenance tool, not part of scoring).

Reads per-run predictions saved by ``python -m eval.test.classification
--dump-predictions DIR`` (layout ``DIR/<method>/<run>.npy``) for several
checkpoint roots, and reports for each method its per-run accuracies and, for
each comparison, the per-seed paired differences (same seed, same teacher, same
test reviews) and a bootstrap 95% interval over test reviews of the difference
of 3-run mean accuracies. Optionally scores a model directory without the
capacity gate (used to report the teacher's accuracy).

Usage:
  python -m eval.test.paired_analysis --dump ref=DIR --dump variantX=DIR2 ... \
      [--teacher MODEL_DIR] --out PREFIX
Comparisons: ref:student_proposed vs every other ref method, and every other
group's student_proposed vs ref:student_proposed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.classification import load_examples, make_batches, metrics, predict

BOOT = 2000


def load_group(path: Path) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for method_dir in sorted(p for p in path.iterdir() if p.is_dir()):
        out[method_dir.name] = {f.stem: np.load(f).astype(np.int64) for f in sorted(method_dir.glob("*.npy"))}
    return out


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray], y: np.ndarray, rng) -> dict:
    seeds = sorted(set(a) & set(b))
    ca = np.stack([(a[s] == y) for s in seeds]).astype(np.float64)  # runs x reviews
    cb = np.stack([(b[s] == y) for s in seeds]).astype(np.float64)
    per_seed = (100 * (ca.mean(1) - cb.mean(1))).tolist()
    d = (ca - cb).mean(0)  # per-review difference of run-mean correctness
    n = d.shape[0]
    boots = []
    for _ in range(BOOT // 200):
        idx = rng.integers(0, n, size=(200, n))
        boots.append(100 * d[idx].mean(1))
    boots = np.concatenate(boots)
    return {
        "seeds": seeds,
        "per_seed_diff": per_seed,
        "mean_diff": float(100 * d.mean()),
        "seed_sd_of_diff": float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None,
        "wins": int(sum(x > 0 for x in per_seed)),
        "boot95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", action="append", required=True, help="NAME=DIR")
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    _, texts, labels = load_examples()
    y = np.asarray(labels)
    groups = {}
    for spec in args.dump:
        name, path = spec.split("=", 1)
        groups[name] = load_group(Path(path))
    rng = np.random.default_rng(0)

    report = {"n_reviews": int(y.shape[0]), "methods": {}, "comparisons": {}}
    for g, methods in groups.items():
        for m, runs in methods.items():
            accs = {r: 100 * float((p == y).mean()) for r, p in runs.items()}
            vals = list(accs.values())
            report["methods"][f"{g}:{m}"] = {
                "runs": accs, "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            }
    ref = groups.get("ref", {})
    pairs = []
    if "student_proposed" in ref:
        pairs += [(("ref", "student_proposed"), ("ref", m)) for m in ref if m != "student_proposed"]
        pairs += [((g, "student_proposed"), ("ref", "student_proposed")) for g in groups
                  if g != "ref" and "student_proposed" in groups[g]]
    for (ga, ma), (gb, mb) in pairs:
        report["comparisons"][f"{ga}:{ma} - {gb}:{mb}"] = compare(groups[ga][ma], groups[gb][mb], y, rng)

    if args.teacher:
        import torch
        from transformers import BertForSequenceClassification

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BertForSequenceClassification.from_pretrained(
            args.teacher, local_files_only=True, attn_implementation="eager").to(device).eval()
        preds = predict(model, make_batches(texts, 64), len(y), device)
        report["teacher_ungated"] = metrics(preds, labels)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"Hidden test, {report['n_reviews']} reviews. Accuracy in %.", "",
             "| group:method | runs | mean | sd |", "|---|---|---:|---:|"]
    for k, v in report["methods"].items():
        runs = ", ".join(f"{r} {a:.2f}" for r, a in v["runs"].items())
        sd = f"{v['sd']:.2f}" if v["sd"] is not None else "-"
        lines.append(f"| {k} | {runs} | {v['mean']:.3f} | {sd} |")
    if "teacher_ungated" in report:
        lines.append(f"| teacher (no gate) | 1 | {report['teacher_ungated']['accuracy']:.3f} | - |")
    lines += ["", "| comparison | per-seed diff | mean diff | seed sd | wins | bootstrap 95% (reviews) |",
              "|---|---|---:|---:|---:|---|"]
    for k, c in report["comparisons"].items():
        per = ", ".join(f"{x:+.2f}" for x in c["per_seed_diff"])
        sd = f"{c['seed_sd_of_diff']:.2f}" if c["seed_sd_of_diff"] is not None else "-"
        lines.append(f"| {k} | {per} | {c['mean_diff']:+.3f} | {sd} | {c['wins']}/{len(c['seeds'])} | "
                     f"[{c['boot95'][0]:+.2f}, {c['boot95'][1]:+.2f}] |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
