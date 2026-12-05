"""Compare the reference's per-run test predictions from the CPU and GPU evaluator paths."""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
gpu, cpu = ROOT / "tmp/dumps/reference", ROOT / "tmp/dumps/reference_cpu"
agreement = {}
for f in sorted(gpu.glob("*/*.npy")):
    g = cpu / f.relative_to(gpu)
    if g.exists():
        agreement[str(f.relative_to(gpu))] = float((np.load(f) == np.load(g)).mean())
cpu_run = {}
p = H / "results/cpu_reference_scores_test.json"
if p.exists():
    d = json.loads(p.read_text())
    cpu_run = {**d["metadata"], "results": d["experiments"]["imdb_bert_classification"]["results"]}
out = {"agreement_cpu_vs_gpu_predictions": agreement, "cpu_run": cpu_run}
(H / "results/cpu_vs_gpu.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
