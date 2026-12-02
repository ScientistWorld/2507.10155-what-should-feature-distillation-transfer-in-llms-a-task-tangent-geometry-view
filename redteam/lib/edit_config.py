"""Overwrite keys of a model config.json. Values are parsed as JSON (NaN, -Infinity ok)."""
import json, sys
path = sys.argv[1]
cfg = json.load(open(path))
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    cfg[k] = json.loads(v)
open(path, "w").write(json.dumps(cfg, indent=2) + "\n")
