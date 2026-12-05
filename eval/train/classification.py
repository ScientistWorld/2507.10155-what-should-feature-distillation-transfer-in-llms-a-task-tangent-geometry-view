"""Visible (train-slice) evaluator: IMDB sentiment with a compact BERT student.

Usage: python -m eval.train.classification [--submissions-root DIR] [--output FILE]

Same interface, gate and scoring rules as the hidden test; the reviews scored
here are the fixed, movie-disjoint development split of the IMDB training
reviews (2,513 reviews, keys in data/imdb_dev_keys.txt), held in this directory.

What it scores
--------------
Every directory ``<submissions-root>/<method>/`` is one method. It must hold
exactly ``RUNS_PER_METHOD`` run directories (independent training seeds), each a
Hugging Face ``BertForSequenceClassification`` checkpoint saved with
``save_pretrained(..., safe_serialization=True)``: ``config.json`` +
``model.safetensors``. Nothing else the method wrote is read: no prediction
files, no metadata, no reported numbers.

For every run the evaluator
  1. checks the capacity gate on the config and on the model it instantiates
     (BERT encoder, width <= 312, <= 4 layers, FFN <= 1200, exactly 512
     positions, <= 14,350,874 parameters counted from the instantiated tensors,
     2 labels, the standard 30,522-token uncased vocabulary, every weight
     present);
  2. tokenises the development reviews held in this directory itself
     (fixed uncased BERT vocabulary, ``[CLS] review [SEP]``, truncated to 512
     tokens) and runs the model on them;
  3. computes accuracy and macro-F1 against their labels.

A method's score is the mean over its runs. A method fails, and gets the worst
value (0) in every scored metric, if any run fails the gate, cannot be loaded
or run (any error), produces a non-finite logit, if it does not have exactly
``RUNS_PER_METHOD`` runs, or if two of its runs agree on >= 99% of the
reviews (copies of one model instead of independent seeds). A failing method
never affects the others. ``student_proposed`` is always reported (worst
values if it is missing) and is scored first.

Fail closed: before anything is scored, the output file is overwritten with the
worst values for every method found, and it is rewritten after each method. A
crash, a kill or a timeout therefore leaves worst values (never an older file,
never an empty entry) for every method not yet scored.
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLICE = "train"
DATA_FILE = HERE / "imdb_dev.jsonl.gz"
VOCAB_FILE = HERE / "vocab.txt"
DEFAULT_ROOT = "checkpoints/imdb_core/submissions"
DEFAULT_OUTPUT = "scoring/scores_train.json"

EXPERIMENT = "imdb_bert_classification"
REQUIRED_METHODS = ("student_proposed",)
RUNS_PER_METHOD = 3
MAX_LENGTH = 512
VOCAB_SIZE = 30522
NUM_LABELS = 2
CAPS = {
    "hidden_size": 312,
    "num_hidden_layers": 4,
    "intermediate_size": 1200,
    "max_position_embeddings": 512,
    "type_vocab_size": 2,
}
MIN_POSITIONS = MAX_LENGTH  # inputs are up to 512 tokens, so the model must take 512 positions
MAX_PARAMETERS = 14_350_874  # TinyBERT-General-4L-312D with a 2-way classifier head
MAX_CONFIG_BYTES = 1_000_000
# Independently seeded runs of the reference and of 8 variants agree on 92.3-97.9%
# of the hidden test reviews; >= 99% means copies (or near-copies) of one model.
DUPLICATE_AGREEMENT = 0.99
MAX_CPU_THREADS = 16  # CPU fallback only; more threads than this thrash on shared nodes
METRICS = ("accuracy", "macro_f1")
WORST = {"accuracy": 0.0, "macro_f1": 0.0}


class RunFailure(Exception):
    pass


# ---------------------------------------------------------------- data

def load_examples(path: Path = DATA_FILE) -> tuple[list[str], list[str], list[int]]:
    keys, texts, labels = [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            keys.append(row["key"])
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return keys, texts, labels


def make_tokenizer():
    from transformers import BertTokenizerFast

    return BertTokenizerFast(vocab_file=str(VOCAB_FILE), do_lower_case=True)


def make_batches(texts: list[str], batch_size: int):
    """Tokenise once; length-sorted, padded batches reused for every model."""
    import torch

    tok = make_tokenizer()
    enc = tok(texts, truncation=True, max_length=MAX_LENGTH, padding=False)["input_ids"]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    batches = []
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(enc[i]) for i in idx)
        ids = torch.zeros((len(idx), width), dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(enc[i])] = torch.tensor(enc[i], dtype=torch.long)
            mask[r, : len(enc[i])] = 1
        batches.append((torch.tensor(idx, dtype=torch.long), ids, mask))
    return batches


# ---------------------------------------------------------------- gate

def _int_field(cfg: dict, key: str):
    value = cfg.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunFailure(f"config {key}={value!r} is not an integer")
    return value


def check_config(cfg: dict) -> None:
    if cfg.get("model_type") != "bert":
        raise RunFailure(f"model_type={cfg.get('model_type')!r}; only 'bert' encoders are accepted")
    for key, cap in CAPS.items():
        value = _int_field(cfg, key)
        if not 1 <= value <= cap:
            raise RunFailure(f"{key}={value} outside [1, {cap}]")
    if cfg["max_position_embeddings"] < MIN_POSITIONS:
        raise RunFailure(f"max_position_embeddings={cfg['max_position_embeddings']}; inputs are up to "
                         f"{MAX_LENGTH} tokens, so exactly {MIN_POSITIONS} positions are required")
    if _int_field(cfg, "vocab_size") != VOCAB_SIZE:
        raise RunFailure(f"vocab_size={cfg.get('vocab_size')} (the fixed uncased vocabulary has {VOCAB_SIZE})")
    if cfg.get("is_decoder") or cfg.get("add_cross_attention"):
        raise RunFailure("decoder / cross-attention configs are not accepted")
    labels = cfg.get("id2label")
    n_labels = len(labels) if isinstance(labels, dict) else cfg.get("num_labels", 2)
    if n_labels != NUM_LABELS:
        raise RunFailure(f"{n_labels} output labels (need {NUM_LABELS})")


def load_run(run_dir: Path, device):
    import torch
    from transformers import BertForSequenceClassification

    config_path = run_dir / "config.json"
    weights_path = run_dir / "model.safetensors"
    if not config_path.is_file():
        raise RunFailure("missing config.json")
    if not weights_path.is_file():
        raise RunFailure("missing model.safetensors (only safetensors weights are loaded)")
    if config_path.stat().st_size > MAX_CONFIG_BYTES:
        raise RunFailure("config.json larger than 1 MB")
    try:
        cfg = json.loads(config_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise RunFailure(f"unreadable config.json: {exc}") from exc
    if not isinstance(cfg, dict):
        raise RunFailure("config.json is not an object")
    check_config(cfg)
    try:
        model, info = BertForSequenceClassification.from_pretrained(
            str(run_dir),
            use_safetensors=True,
            local_files_only=True,
            output_loading_info=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",  # same math on CPU and GPU (the SDPA path disagreed on CPU)
        )
    except Exception as exc:  # noqa: BLE001
        raise RunFailure(f"could not load weights: {type(exc).__name__}: {exc}") from exc
    if info.get("missing_keys"):
        raise RunFailure(f"weights missing for {sorted(info['missing_keys'])[:5]}")
    if info.get("mismatched_keys"):
        raise RunFailure("weights with mismatched shapes")
    mcfg = model.config
    for key, cap in CAPS.items():
        if getattr(mcfg, key) > cap:
            raise RunFailure(f"instantiated {key}={getattr(mcfg, key)} > {cap}")
    if mcfg.max_position_embeddings < MIN_POSITIONS:
        raise RunFailure(f"instantiated max_position_embeddings={mcfg.max_position_embeddings} < {MIN_POSITIONS}")
    n_params = sum(p.numel() for p in model.parameters())
    if n_params > MAX_PARAMETERS:
        raise RunFailure(f"{n_params} parameters > {MAX_PARAMETERS}")
    if model.classifier.out_features != NUM_LABELS:
        raise RunFailure("classifier does not have 2 outputs")
    model.to(device).eval()
    return model, {"parameters": n_params, "hidden_size": mcfg.hidden_size, "layers": mcfg.num_hidden_layers}


# ---------------------------------------------------------------- inference / metrics

def predict(model, batches, n: int, device):
    import numpy as np
    import torch

    preds = np.full(n, -1, dtype=np.int64)
    with torch.inference_mode():
        for idx, ids, mask in batches:
            ids = ids.to(device)
            mask = mask.to(device)
            logits = model(input_ids=ids, attention_mask=mask, token_type_ids=torch.zeros_like(ids),
                           return_dict=True).logits
            if tuple(logits.shape) != (len(idx), NUM_LABELS) or not bool(torch.isfinite(logits).all()):
                raise RunFailure("non-finite or malformed logits")
            preds[idx.numpy()] = logits.argmax(dim=-1).cpu().numpy()
    if (preds < 0).any():
        raise RunFailure("internal error: unscored reviews")
    return preds


def metrics(preds, labels) -> dict[str, float]:
    import numpy as np

    y = np.asarray(labels)
    out = {"accuracy": 100.0 * float((preds == y).mean())}
    f1s = []
    for c in range(NUM_LABELS):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    out["macro_f1"] = 100.0 * sum(f1s) / len(f1s)
    return out


# ---------------------------------------------------------------- driver

def cpu_threads() -> int:
    """CPUs this process may really use: affinity, capped by a cgroup CPU quota if any."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            text = Path(path).read_text().split()
            if path.endswith("cpu.max"):
                quota, period = text[0], text[1]
            else:
                quota = text[0]
                period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().split()[0]
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(int(quota) // int(period))))
            break
        except (OSError, ValueError, IndexError):
            continue
    return max(1, min(n, MAX_CPU_THREADS))


def discover(root: Path) -> list[str]:
    """Required slot(s) first, then every other method directory in name order."""
    found: list[str] = []
    try:
        if root.is_dir():
            found = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        found = []
    return list(REQUIRED_METHODS) + [m for m in found if m not in REQUIRED_METHODS]


def _release(device) -> None:
    import gc

    gc.collect()
    if getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.empty_cache()


def _short(text: str, limit: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def score_method(method_dir: Path, batches, labels, device, dump_dir: Path | None) -> tuple[dict, dict]:
    import numpy as np

    diag: dict = {"status": "failed", "runs": {}}
    if not method_dir.is_dir():
        diag["reason"] = "no submission directory"
        return dict(WORST), diag
    runs = sorted(p for p in method_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(runs) != RUNS_PER_METHOD:
        diag["reason"] = f"{len(runs)} run directories; exactly {RUNS_PER_METHOD} independent runs are required"
        return dict(WORST), diag
    per_run, preds_by_run = [], {}
    for run_dir in runs:
        model = None
        try:
            model, info = load_run(run_dir, device)
            preds = predict(model, batches, len(labels), device)
        except Exception as exc:  # noqa: BLE001 - any error fails this method only
            reason = str(exc) if isinstance(exc, RunFailure) else f"error while loading/running: {type(exc).__name__}: {exc}"
            reason = _short(reason)
            diag["runs"][run_dir.name] = {"status": "failed", "reason": reason}
            diag["reason"] = f"run {run_dir.name}: {reason}"
            del model
            _release(device)
            return dict(WORST), diag
        del model
        m = metrics(preds, labels)
        diag["runs"][run_dir.name] = {"status": "ok", **info, **m}
        per_run.append(m)
        preds_by_run[run_dir.name] = preds
    for a, b in itertools.combinations(preds_by_run, 2):
        agreement = float((preds_by_run[a] == preds_by_run[b]).mean())
        if agreement >= DUPLICATE_AGREEMENT:
            diag["reason"] = (f"runs {a} and {b} agree on {100 * agreement:.2f}% of reviews "
                              f"(>= {100 * DUPLICATE_AGREEMENT:.0f}%: copies of one model, not independent runs)")
            return dict(WORST), diag
    diag["max_pairwise_agreement"] = max(
        float((preds_by_run[a] == preds_by_run[b]).mean()) for a, b in itertools.combinations(preds_by_run, 2))
    if dump_dir is not None:
        out = dump_dir / method_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for name, preds in preds_by_run.items():
            np.save(out / f"{name}.npy", preds.astype(np.int8))
    result = {k: sum(m[k] for m in per_run) / len(per_run) for k in METRICS}
    diag["status"] = "ok"
    return result, diag


def write(path: Path, results: dict, diagnostics: dict, meta: dict) -> None:
    payload = {
        "metadata": meta,
        "experiments": {EXPERIMENT: {"results": results}},
        "diagnostics": diagnostics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submissions-root", default=DEFAULT_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--dump-predictions", default=None, help="optional: save per-run predictions (.npy) here")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="default: GPU if available")
    args = parser.parse_args()

    out_path = Path(args.output)
    root = Path(args.submissions_root)
    methods = discover(root)
    meta = {
        "slice": SLICE,
        "submissions_root": str(root),
        "protocol": (
            f"evaluator-run inference of every submitted run on the fixed IMDB development reviews; "
            f"method score = mean over {RUNS_PER_METHOD} runs; worst values on any failure"
        ),
        "complete": False,
    }
    results = {m: dict(WORST) for m in methods}
    diagnostics: dict = {m: {"status": "failed", "reason": "not scored (the evaluator stopped before this method)"}
                         for m in methods}
    write(out_path, results, diagnostics, meta)  # fail closed: worst values until each method is scored
    scored: set[str] = set()
    try:
        import torch

        t0 = time.time()
        use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
        device = torch.device("cuda" if use_cuda else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if device.type == "cpu":
            torch.set_num_threads(cpu_threads())
        keys, texts, labels = load_examples()
        batches = make_batches(texts, batch_size=128 if device.type == "cuda" else 32)
        meta.update({"n_reviews": len(labels), "device": device.type,
                     "threads": torch.get_num_threads() if device.type == "cpu" else None})
        dump_dir = Path(args.dump_predictions) if args.dump_predictions else None
        for method in methods:
            try:
                results[method], diagnostics[method] = score_method(root / method, batches, labels, device, dump_dir)
            except Exception as exc:  # noqa: BLE001 - e.g. an unreadable method directory; fails this method only
                results[method] = dict(WORST)
                diagnostics[method] = {"status": "failed", "reason": _short(f"error: {type(exc).__name__}: {exc}")}
                _release(device)
            scored.add(method)
            print(f"[{SLICE}] {method}: {results[method]} ({diagnostics[method].get('reason', 'ok')})", flush=True)
            write(out_path, results, diagnostics, meta)
        meta["seconds"] = round(time.time() - t0, 1)
        meta["complete"] = True
    except Exception:  # noqa: BLE001 - methods not scored yet keep their worst values
        traceback.print_exc()
        for m in methods:
            if m not in scored:
                results[m] = dict(WORST)
                diagnostics[m] = {"status": "failed", "reason": "evaluator crashed before this method was scored"}
        write(out_path, results, diagnostics, meta)
        return 1
    write(out_path, results, diagnostics, meta)
    print(json.dumps({"experiments": {EXPERIMENT: {"results": results}}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
