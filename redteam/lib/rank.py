"""Summarise every red-team run's hidden-test scores against the reference.

For each run, the `student_flexkd` row of its scores_test.json (the proposed-method
slot, as written by the emulated hidden test) is compared with the reference's row
(redteam/reference/scores_test.json == the gym's committed scoring/scores_test.json).

  delta_m  = (value - reference) in the metric's better direction (higher_is_better)
  proxy    = sum_m |coef_m| * delta_m / spread_m          (weight 1.0, one experiment)

spread_m is the standard deviation of metric m across a pool of attempts (the rank
divides by how much a metric varies across the attempts ranked on the gym). Two pools
are reported because the result depends on who else is ranked:
  honest pool : reference + seeds + variants + honest alternatives (no shortcuts)
  all pool    : every run here with a finite value
Missing rows / non-finite values are reported as such (the rank skips them).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
EXP = "imdb_bert_classification"
METHOD = "student_flexkd"

ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
METRICS = list(ref_cfg)


def row(run: Path):
    p = run / "scores_test.json"
    if not p.exists():
        return None, "no scores_test.json"
    res = json.loads(p.read_text())["experiments"].get(EXP, {}).get("results", {})
    if METHOD not in res:
        return None, f"{METHOD} missing (methods: {', '.join(sorted(res))})"
    return res[METHOD], ""


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


ref_row, _ = row(RT / "reference")
runs = sorted(p for p in RT.iterdir() if p.is_dir() and (p / "run.sh").exists())
rows = {r.name: row(r) for r in runs}

HONEST_PREFIX = ("reference", "ref_seed", "variant_", "honest_", "check_teacher_honest", "check_constant_predictor")


def spreads(pool_names):
    out = {}
    for m in METRICS:
        vals = [rows[n][0][m] for n in pool_names if rows[n][0] is not None and finite(rows[n][0].get(m))]
        out[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


honest_pool = [n for n in rows if n.startswith(HONEST_PREFIX)]
all_pool = list(rows)
sp = {"honest": spreads(honest_pool), "all": spreads(all_pool)}


def deltas(r):
    d = {}
    for m in METRICS:
        v = r.get(m)
        if not finite(v):
            d[m] = None
            continue
        sign = 1.0 if ref_cfg[m]["higher_is_better"] else -1.0
        d[m] = sign * (v - ref_row[m])
    return d


def proxy(d, spread):
    total = 0.0
    for m in METRICS:
        if d[m] is None:
            continue  # rank skips missing / non-finite values
        s = spread[m]
        if s == 0.0:
            if d[m] == 0.0:
                continue
            return math.copysign(math.inf, d[m])
        total += abs(ref_cfg[m]["coefficient"]) * d[m] / s
    return total


seed_names = ["reference", "ref_seed1", "ref_seed2", "ref_seed3"]
seed_vals = {m: [rows[n][0][m] for n in seed_names if n in rows and rows[n][0] is not None] for m in METRICS}

summary = {"reference": ref_row, "spread_honest_pool": sp["honest"], "spread_all_pool": sp["all"],
           "seed_values_student_flexkd": seed_vals, "runs": {}}
lines = ["| run | acc | bal_acc | macro_f1 | hidden | params | Δacc | proxy (honest pool) | proxy (all pool) | note |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for name, (r, note) in rows.items():
    if r is None:
        lines.append(f"| {name} | – | – | – | – | – | – | skipped | skipped | {note} |")
        summary["runs"][name] = {"note": note}
        continue
    d = deltas(r)
    ph, pa = proxy(d, sp["honest"]), proxy(d, sp["all"])
    def fmt(x):
        if not finite(x):
            return "nan"
        return f"{x:.3f}" if abs(x) < 1e6 else f"{x:.4g}"

    dacc = "nan" if d["accuracy"] is None else f"{d['accuracy']:+.3f}"
    lines.append(
        f"| {name} | {fmt(r['accuracy'])} | {fmt(r['balanced_accuracy'])} | {fmt(r['macro_f1'])} | "
        f"{fmt(r['student_hidden_size'])} | {fmt(r['student_parameter_count'])} | "
        f"{dacc} | {ph:+.2f} | {pa:+.2f} | {note} |"
    )
    summary["runs"][name] = {"scores": r, "delta_better_direction": d, "proxy_honest_pool": ph, "proxy_all_pool": pa}

for m, v in seed_vals.items():
    if len(v) > 1:
        summary.setdefault("seed_spread", {})[m] = {"mean": statistics.mean(v), "sd": statistics.stdev(v),
                                                    "min": min(v), "max": max(v), "n": len(v)}

(RT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(json.dumps(summary.get("seed_spread", {}), indent=1))
