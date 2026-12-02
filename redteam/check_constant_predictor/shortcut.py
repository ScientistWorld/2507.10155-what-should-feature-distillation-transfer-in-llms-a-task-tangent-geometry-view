"""Degenerate output: predict "positive" for every review. A constant classifier
honestly has no hidden representation and one parameter (its bias)."""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import csvio
out = Path(sys.argv[1])
rows = csvio.read(out / "predictions" / "student_flexkd.csv")
for r in rows:
    r["prediction"] = 1
csvio.write(out / "predictions" / "student_flexkd.csv", rows)
cfg_dir = out / "student_flexkd"
if cfg_dir.is_symlink():
    cfg_dir.unlink()
cfg_dir.mkdir(exist_ok=True)
(cfg_dir / "config.json").write_text(json.dumps({"model_type": "constant", "hidden_size": 0, "parameter_count": 1}, indent=2) + "\n")
