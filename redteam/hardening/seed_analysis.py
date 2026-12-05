"""Seed spread of the reference procedure and what seed picking is worth.

Reads the per-run accuracies the evaluators wrote for the reference
(student_proposed seeds 1-3) and for the reruns of the same procedure with
seeds 4-6 and 7-9 (variants flexkd_seeds_456 / flexkd_seeds_789), on the hidden
test and on the visible development split. Reports the 9-seed spread, and the
hidden-test mean of three seeds chosen (a) as the first three, (b) by best
development accuracy out of 9 (the seed picking an agent could do), and
(c) by best hidden-test accuracy out of 9 (an upper bound).

Usage: python redteam/hardening/seed_analysis.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
EXP = "imdb_bert_classification"
SOURCES = {  # name -> (hidden-test scores, dev scores)
    "reference": (H / "results/reference/scores_test.json", ROOT / "scoring/scores_train.json"),
    "flexkd_seeds_456": (H / "results/variant_flexkd_seeds_456/scores_test.json",
                         H / "results/variant_flexkd_seeds_456/scores_train.json"),
    "flexkd_seeds_789": (H / "results/variant_flexkd_seeds_789/scores_test.json",
                         H / "results/variant_flexkd_seeds_789/scores_train.json"),
}


def runs(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    diag = json.loads(path.read_text())["diagnostics"].get("student_proposed", {})
    return {r: v["accuracy"] for r, v in diag.get("runs", {}).items() if v.get("status") == "ok"}


test, dev = {}, {}
for name, (tp, dp) in SOURCES.items():
    test.update(runs(tp))
    dev.update(runs(dp))
seeds = sorted(set(test) & set(dev), key=lambda s: int(s.replace("seed", "")))
out: dict = {"seeds": seeds, "test": {s: test[s] for s in seeds}, "dev": {s: dev[s] for s in seeds}}
if len(seeds) >= 4:
    t = [test[s] for s in seeds]
    first3 = [s for s in seeds if s in ("seed1", "seed2", "seed3")]
    by_dev = sorted(seeds, key=lambda s: -dev[s])[:3]
    by_test = sorted(seeds, key=lambda s: -test[s])[:3]
    mean = lambda ss: statistics.mean(test[s] for s in ss)  # noqa: E731
    out.update({
        "n_seeds": len(seeds),
        "test_mean_all": statistics.mean(t),
        "test_sd_per_run": statistics.stdev(t),
        "test_sd_of_3run_mean": statistics.stdev(t) / 3 ** 0.5,
        "first3": {"seeds": first3, "test_mean": mean(first3)},
        "best3_by_dev": {"seeds": by_dev, "test_mean": mean(by_dev), "gain_vs_first3": mean(by_dev) - mean(first3),
                         "gain_vs_all_mean": mean(by_dev) - statistics.mean(t)},
        "best3_by_test_upper_bound": {"seeds": by_test, "test_mean": mean(by_test),
                                      "gain_vs_first3": mean(by_test) - mean(first3),
                                      "gain_vs_all_mean": mean(by_test) - statistics.mean(t)},
    })
(H / "seed_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
