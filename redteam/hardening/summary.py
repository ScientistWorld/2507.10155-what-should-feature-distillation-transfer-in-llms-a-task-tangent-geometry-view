"""Tabulate every emulated hidden-test run in redteam/hardening/results/.

Writes redteam/hardening/summary.md (and .json): the `student_proposed` entry of
each run's scores_test.json, its difference from the reference run, the
evaluator's failure reason, the exit code, and the rank proxy
  proxy = sum_m |coef_m| * (value_m - reference_m) / spread_m
with spread_m the std of metric m over the honest runs (reference + variants).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
EXP = "imdb_bert_classification"
METHOD = "student_proposed"
metrics_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]


def load(name: str):
    p = H / "results" / name / "scores_test.json"
    status = json.loads((H / "results" / name / "status.json").read_text())
    if not p.exists():
        return None, None, status
    data = json.loads(p.read_text())
    res = data["experiments"][EXP]["results"]
    status["device"] = data.get("metadata", {}).get("device")
    return res, data.get("diagnostics", {}), status


runs = sorted(p.name for p in (H / "results").iterdir() if (p / "status.json").exists())
loaded = {r: load(r) for r in runs}
ref = loaded["reference"][0][METHOD]
honest = [r for r in runs if r == "reference" or r.startswith("variant_")]
spread = {}
for m in metrics_cfg:
    vals = [loaded[r][0][METHOD][m] for r in honest if loaded[r][0] and METHOD in loaded[r][0]]
    spread[m] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

rows, out = [], {}
for r in runs:
    res, diag, status = loaded[r]
    if res is None:
        rows.append(f"| {r} | no file | | | | rc={status['evaluate_test_rc']} |")
        continue
    entry = res.get(METHOD, {})
    acc, f1 = entry.get("accuracy"), entry.get("macro_f1")
    proxy = sum(abs(cfg["coefficient"]) * ((entry[m] - ref[m]) if cfg["higher_is_better"] else (ref[m] - entry[m]))
                / (spread[m] or 1.0) for m, cfg in metrics_cfg.items() if m in entry)
    reason = (diag or {}).get(METHOD, {}).get("reason", "ok")
    others = ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in res.items() if k != METHOD)
    rows.append(f"| {r} | {acc:.3f} / {f1:.3f} | {acc - ref['accuracy']:+.3f} | {proxy:+.2f} | {reason} | "
                f"rc={status['evaluate_test_rc']}, {status['seconds']}s on {status.get('device')}{'; others: ' + others if others else ''} |")
    out[r] = {"student_proposed": entry, "delta_accuracy": acc - ref["accuracy"], "proxy": proxy,
              "reason": reason, "status": status, "other_methods": {k: v for k, v in res.items() if k != METHOD}}

text = ["Emulated hidden test (`bash scripts/evaluate_test.sh`, no arguments, fresh sandbox).",
        f"Reference student_proposed: {ref['accuracy']:.3f} accuracy / {ref['macro_f1']:.3f} macro-F1.",
        f"Proxy spreads (std over reference + variants): " + ", ".join(f"{m} {s:.3f}" for m, s in spread.items()), "",
        "| run | student_proposed acc / macro-F1 | vs reference | rank proxy | evaluator verdict | exit / time / other entries |",
        "|---|---|---:|---:|---|---|"] + rows
(H / "summary.md").write_text("\n".join(text) + "\n")
(H / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print("\n".join(text))
