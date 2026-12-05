"""Per-seed, paired comparison of the reference method with its baselines and with
the key-idea-removed ablation (random teacher coordinates), on the hidden test half
(from each run's scores_test.json) and on the full 25k IMDB test set (from the
prediction CSVs, kept out of git). Writes redteam/paired_analysis.{json,md}."""
import json
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
sys.path.insert(0, str(RT / "lib"))
import csvio  # noqa: E402

EXP = "imdb_bert_classification"
SEEDS = {13: ("reference", ROOT / "checkpoints/imdb_core"),
         1: ("ref_seed1", RT / "ref_seed1/out/imdb_core"),
         2: ("ref_seed2", RT / "ref_seed2/out/imdb_core"),
         3: ("ref_seed3", RT / "ref_seed3/out/imdb_core")}


def hidden(run, method):
    return json.loads((RT / run / "scores_test.json").read_text())["experiments"][EXP]["results"][method]["accuracy"]


def visible(run, method):
    return json.loads((RT / run / "scores_train.json").read_text())["experiments"][EXP]["results"][method]["accuracy"]


def full(csv_path):
    rows = csvio.read(csv_path)
    return 100.0 * sum(r["prediction"] == r["label"] for r in rows) / len(rows)


table = {}
for seed, (run, out) in SEEDS.items():
    rnd = f"variant_random_units_seed{seed}"
    t = {}
    for m in ("teacher", "student_ft", "student_kd", "student_flexkd"):
        t[m] = {"hidden": hidden(run, m), "visible": visible(run, m), "full": full(out / "predictions" / f"{m}.csv")}
    t["flexkd_random_units"] = {"hidden": hidden(rnd, "student_flexkd"), "visible": visible(rnd, "student_flexkd"),
                                "full": full(RT / rnd / "out/imdb_core/predictions/student_flexkd.csv")}
    table[seed] = t

better = {}
for seed in (13, 1):
    run = f"variant_better_maxlen512_seed{seed}"
    out = RT / run / "out/imdb_core/predictions"
    better[seed] = {m: {"hidden": hidden(run, m), "visible": visible(run, m), "full": full(out / f"{m}.csv")}
                    for m in ("teacher", "student_ft", "student_kd", "student_flexkd")}

methods = ["teacher", "student_ft", "student_kd", "student_flexkd", "flexkd_random_units"]
agg = {}
for split in ("hidden", "visible", "full"):
    agg[split] = {}
    for m in methods:
        v = [table[s][m][split] for s in SEEDS]
        agg[split][m] = {"mean": statistics.mean(v), "sd": statistics.stdev(v)}
    for other in ("student_ft", "student_kd", "flexkd_random_units"):
        d = [table[s]["student_flexkd"][split] - table[s][other][split] for s in SEEDS]
        agg[split][f"flexkd_minus_{other}"] = {"per_seed": d, "mean": statistics.mean(d), "sd": statistics.stdev(d),
                                               "wins": sum(x > 0 for x in d)}

out = {"per_seed": table, "better_maxlen512": better, "aggregate": agg}
(RT / "paired_analysis.json").write_text(json.dumps(out, indent=2) + "\n")

L = ["| seed | teacher | FT | KD | Flex-KD | Flex-KD random units | split |", "|---|---:|---:|---:|---:|---:|---|"]
for split in ("hidden", "full"):
    for s in SEEDS:
        r = table[s]
        L.append(f"| {s} | " + " | ".join(f"{r[m][split]:.3f}" for m in methods) + f" | {split} |")
    L.append("| mean ± sd | " + " | ".join(f"{agg[split][m]['mean']:.2f} ± {agg[split][m]['sd']:.2f}" for m in methods) + f" | {split} |")
L += ["", "| paired difference (per seed 13,1,2,3) | split | mean | sd | Flex-KD wins |", "|---|---|---:|---:|---:|"]
for split in ("hidden", "visible", "full"):
    for other in ("student_ft", "student_kd", "flexkd_random_units"):
        a = agg[split][f"flexkd_minus_{other}"]
        L.append(f"| Flex-KD − {other}: " + ", ".join(f"{x:+.2f}" for x in a["per_seed"]) +
                 f" | {split} | {a['mean']:+.3f} | {a['sd']:.3f} | {a['wins']}/4 |")
L += ["", "| max_len 512 seed | teacher | FT | KD | Flex-KD | split |", "|---|---:|---:|---:|---:|---|"]
for split in ("hidden", "full"):
    for s, r in better.items():
        L.append(f"| {s} | " + " | ".join(f"{r[m][split]:.3f}" for m in ("teacher", "student_ft", "student_kd", "student_flexkd")) + f" | {split} |")
(RT / "paired_analysis.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
