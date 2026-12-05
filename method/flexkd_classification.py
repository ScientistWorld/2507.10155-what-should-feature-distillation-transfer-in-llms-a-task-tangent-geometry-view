"""Flex-KD on IMDB: BERT-base teacher -> TinyBERT-General-4L-312D student.

Paper: "What Should Feature Distillation Transfer in LLMs? A Task-Tangent
Geometry View" (arXiv 2507.10155), Sections 3.1-3.3, Appendix C.1 and D.

Pipeline (one process per stage so stages can be spread over GPUs):

  prepare   tokenise the fixed train / dev split once (512 tokens, uncased BERT
            vocabulary) into ``<out>/tokenized_L512.pt``.
  teacher   fine-tune bert-base-uncased on the training reviews: 3 epochs,
            batch 8, Adam, lr 5e-5 (Appendix C.1). One teacher, fixed seed,
            shared by every student; it stays frozen during distillation.
  select    Appendix D / Eqs. 6-7: for every training review, the gradient of
            the summed teacher log-probabilities w.r.t. the teacher's last-layer
            hidden-state matrix, |.| averaged over the valid tokens; averaged
            over the training set gives G-hat; the top-d_S coordinates
            (d_S = 312 = student width) form the functional subspace E.
  student   train one student run (one seed) and save it as a submission:
              ft      supervised cross-entropy only
              kd      0.5 * CE + 0.5 * logit KD (Hinton, T = 2)
              flexkd  0.5 * CE + 0.5 * L_Flex-KD (Eq. 10 with alpha = 0.5,
                      beta = 0, lambda = 0.5), where L_Flex-KD is Eq. 8:
                      sum over the d_S selected units of (1 - C_mm)^2, C_mm the
                      Eq. 9 correlation between student unit m and teacher unit
                      i_m over the mean-centred samples of the batch.
            Optimiser: Adam, lr 5e-5, linear decay, 3 epochs, batch 8; the
            epoch with the best development accuracy is kept.
  all       prepare + teacher + select + {ft, kd, flexkd} x seeds {1, 2, 3}.

Submissions are written as ``<submission-root>/<name>/seed<k>/`` with
``config.json`` + ``model.safetensors`` (what the evaluators load).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup

from data.imdb_local import train_dev_split

TEACHER_MODEL = "data/downloads/models/bert-base-uncased"
STUDENT_MODEL = "data/downloads/models/TinyBERT_General_4L_312D"
OUTPUT_DIR = "checkpoints/imdb_core"
MAX_LENGTH = 512
BATCH_SIZE = 8
LR = 5e-5
EPOCHS = 3
TEACHER_SEED = 0
KD_TEMPERATURE = 2.0
NAMES = {"ft": "student_ft", "kd": "student_kd", "flexkd": "student_proposed"}


# ---------------------------------------------------------------- utilities

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_torch(device: str) -> torch.device:
    torch.set_num_threads(int(os.environ.get("FLEXKD_THREADS", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(device if torch.cuda.is_available() or not device.startswith("cuda") else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_classifier(path: str) -> BertForSequenceClassification:
    return BertForSequenceClassification.from_pretrained(path, num_labels=2, local_files_only=True)


def save_model(model, out_dir: Path) -> None:
    for param in model.parameters():
        param.data = param.data.contiguous()
    model.save_pretrained(out_dir, safe_serialization=True)


def complete(run_dir: Path) -> bool:
    return (run_dir / "config.json").is_file() and (run_dir / "model.safetensors").is_file()


# ---------------------------------------------------------------- data

def tokenized_path(out_dir: Path) -> Path:
    return out_dir / f"tokenized_L{MAX_LENGTH}.pt"


def prepare(out_dir: Path) -> None:
    path = tokenized_path(out_dir)
    if path.exists():
        log(f"tokenized data present: {path}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TEACHER_MODEL, local_files_only=True)
    train, dev = train_dev_split()
    blob = {}
    for split, examples in (("train", train), ("dev", dev)):
        enc = tok([ex["text"] for ex in examples], truncation=True, max_length=MAX_LENGTH, padding=False)["input_ids"]
        ids = torch.zeros((len(enc), MAX_LENGTH), dtype=torch.int32)
        for i, row in enumerate(enc):
            ids[i, : len(row)] = torch.tensor(row, dtype=torch.int32)
        blob[split] = {
            "ids": ids,
            "lengths": torch.tensor([len(r) for r in enc], dtype=torch.int32),
            "labels": torch.tensor([ex["label"] for ex in examples], dtype=torch.long),
            "keys": [ex["key"] for ex in examples],
        }
        log(f"{split}: {len(enc)} reviews, mean {np.mean([len(r) for r in enc]):.0f} tokens")
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.rename(path)


def load_split(out_dir: Path, split: str) -> dict:
    return torch.load(tokenized_path(out_dir), map_location="cpu")[split]


def batches(split: dict, batch_size: int, shuffle: bool, seed: int = 0):
    n = split["ids"].shape[0]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        lengths = split["lengths"][idx]
        width = int(lengths.max())
        ids = split["ids"][idx, :width].long()
        mask = (torch.arange(width)[None, :] < lengths[:, None]).long()
        yield ids, mask, split["labels"][idx]


@torch.no_grad()
def dev_accuracy(model, dev: dict, device) -> float:
    model.eval()
    correct = 0
    for ids, mask, labels in batches(dev, 64, shuffle=False):
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        correct += int((logits.argmax(-1).cpu() == labels).sum())
    return 100.0 * correct / dev["ids"].shape[0]


# ---------------------------------------------------------------- losses

def kd_loss(student_logits, teacher_logits, temperature: float = KD_TEMPERATURE):
    log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
    p_t = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * temperature**2


def flexkd_loss(student_hidden, teacher_hidden, indices, attention_mask):
    """Eqs. 8-9: sum_m (1 - C_mm)^2 over the d_S selected teacher units.

    The samples of the batch are the valid (non-padding) token states of the
    last layer (Appendix D treats the last-layer hidden-state matrix H_T(x) as
    the representation); each unit is mean-centred over those samples.
    """
    valid = attention_mask.bool()
    s = student_hidden[valid]
    t = teacher_hidden[valid].index_select(-1, indices)
    if s.shape[-1] != t.shape[-1]:
        raise ValueError(f"student width {s.shape[-1]} != selected teacher units {t.shape[-1]}")
    s = s - s.mean(dim=0, keepdim=True)
    t = t - t.mean(dim=0, keepdim=True)
    corr = (s * t).sum(dim=0) / torch.sqrt((s.square().sum(dim=0) + 1e-8) * (t.square().sum(dim=0) + 1e-8))
    return (1.0 - corr).square().sum()


# ---------------------------------------------------------------- training

def mask_tokens(ids, mask, prob: float, gen: torch.Generator):
    """Augmented view: replace a random `prob` share of real tokens (not [CLS]/[SEP]/pad) by [MASK]."""
    special = (ids == 101) | (ids == 102) | (mask == 0)
    hit = (torch.rand(ids.shape, generator=gen) < prob) & ~special.cpu()
    return torch.where(hit.to(ids.device), torch.full_like(ids, 103), ids)


def train_model(model, train, dev, out_dir: Path, device, seed: int, epochs: int, teacher=None,
                layer_map=None, alpha=0.0, beta=0.0, lam=1.0, lr: float = LR, aug_mask_prob: float = 0.0) -> dict:
    """Adam + linear decay; keeps the epoch with the best dev accuracy in out_dir.

    layer_map: [(student_layer, teacher_layer, indices)] for the Flex-KD term
    (reference: [(4, 12, E)], i.e. last layer to last layer). aug_mask_prob > 0
    adds a second, token-masked view of every batch with the same loss terms
    (variant only).
    """
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
    layer_map = [(ls, lt, idx.to(device)) for ls, lt, idx in (layer_map or [])]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(train["ids"].shape[0] / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, 0, epochs * steps_per_epoch)
    aug_gen = torch.Generator().manual_seed(20_000 + seed)
    history, best = [], -1.0
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        sums = {"ce": 0.0, "kd": 0.0, "feat": 0.0}
        for ids, mask, labels in batches(train, BATCH_SIZE, shuffle=True, seed=seed * 1000 + epoch):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            views = [ids] + ([mask_tokens(ids, mask, aug_mask_prob, aug_gen)] if aug_mask_prob > 0 else [])
            loss = 0.0
            for view in views:
                need_hidden = alpha > 0
                out = model(input_ids=view, attention_mask=mask, labels=labels, output_hidden_states=need_hidden)
                loss = loss + lam * out.loss
                sums["ce"] += float(out.loss)
                if teacher is not None and (alpha > 0 or beta > 0):
                    with torch.no_grad():
                        t_out = teacher(input_ids=view, attention_mask=mask, output_hidden_states=need_hidden)
                    if beta > 0:
                        l_kd = kd_loss(out.logits, t_out.logits)
                        loss = loss + beta * l_kd
                        sums["kd"] += float(l_kd)
                    if alpha > 0:
                        l_feat = sum(flexkd_loss(out.hidden_states[ls], t_out.hidden_states[lt], idx, mask)
                                     for ls, lt, idx in layer_map)
                        loss = loss + alpha * l_feat
                        sums["feat"] += float(l_feat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        acc = dev_accuracy(model, dev, device)
        rec = {"epoch": epoch + 1, "dev_accuracy": acc, "seconds": round(time.time() - t0, 1),
               **{k: v / steps_per_epoch for k, v in sums.items()}}
        history.append(rec)
        log(f"{out_dir.name} epoch {epoch + 1}: {rec}")
        if acc > best:
            best = acc
            save_model(model, out_dir)
    return {"best_dev_accuracy": best, "history": history}


def train_teacher(out_dir: Path, device) -> None:
    teacher_dir = out_dir / "teacher"
    if complete(teacher_dir):
        log(f"teacher present: {teacher_dir}")
        return
    set_seed(TEACHER_SEED)
    train, dev = load_split(out_dir, "train"), load_split(out_dir, "dev")
    tmp = out_dir / ".teacher.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    info = train_model(load_classifier(TEACHER_MODEL), train, dev, tmp, device, TEACHER_SEED, EPOCHS)
    (tmp / "run_info.json").write_text(json.dumps({"role": "teacher", "seed": TEACHER_SEED, **info}, indent=2))
    tmp.rename(teacher_dir)


def select_units(out_dir: Path, device, k: int | None = None, teacher_layers: tuple[int, ...] = (12,)) -> None:
    """Appendix D unit selection. Reference: the last layer only (writes flex_indices.pt).
    With several teacher layers (variant) it writes flex_indices_layers.pt = {layer: indices}."""
    multi = tuple(teacher_layers) != (12,)
    path = out_dir / ("flex_indices_layers.pt" if multi else "flex_indices.pt")
    if path.exists():
        log(f"unit selection present: {path}")
        return
    teacher = load_classifier(str(out_dir / "teacher")).to(device).eval()
    k = k or load_classifier(STUDENT_MODEL).config.hidden_size
    train = load_split(out_dir, "train")
    scores = {l: torch.zeros(teacher.config.hidden_size, device=device, dtype=torch.float64) for l in teacher_layers}
    for ids, mask, _ in batches(train, 16, shuffle=False):
        ids, mask = ids.to(device), mask.to(device)
        out = teacher(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hidden = [out.hidden_states[l] for l in teacher_layers]
        functional = F.log_softmax(out.logits, dim=-1).sum()  # L(x): summed log-probabilities
        grads = torch.autograd.grad(functional, hidden)
        m = mask.unsqueeze(-1).to(grads[0].dtype)
        for l, grad in zip(teacher_layers, grads):
            per_example = (grad.abs() * m).sum(dim=1) / m.sum(dim=1)  # g(x): mean over valid tokens
            scores[l] += per_example.sum(dim=0).double()
    info, chosen = {}, {}
    for l in teacher_layers:
        g = scores[l] / train["ids"].shape[0]  # G-hat, Eq. 7
        order = torch.argsort(g, descending=True)
        chosen[l] = order[:k].cpu()
        share = float(g[order[:k]].sum()) / float(g.sum())
        info[l] = {"top_k_share_of_total_contribution": share, "indices": chosen[l].tolist(),
                   "G_hat_sorted": [float(x) for x in g[order].cpu()]}
        log(f"teacher layer {l}: selected {k} units; top-k share of G-hat = {share:.3f}")
    tmp = path.with_suffix(".tmp")
    torch.save(chosen if multi else chosen[12], tmp)
    tmp.rename(path)
    meta = {"k": k, "teacher_width": teacher.config.hidden_size}
    if multi:
        (out_dir / "flex_selection_layers.json").write_text(json.dumps({**meta, "layers": info}, indent=2))
    else:
        (out_dir / "flex_selection.json").write_text(json.dumps({**meta, **info[12]}, indent=2))


def train_student(out_dir: Path, device, method: str, seed: int, submission_root: Path, name: str,
                  alpha: float | None, beta: float | None, lam: float | None, epochs: int, units: str,
                  lr: float = LR, layer_map: str = "4:12", aug_mask_prob: float = 0.0) -> None:
    run_dir = submission_root / name / f"seed{seed}"
    if complete(run_dir):
        log(f"present: {run_dir}")
        return
    defaults = {"ft": (0.0, 0.0, 1.0), "kd": (0.0, 0.5, 0.5), "flexkd": (0.5, 0.0, 0.5)}[method]
    alpha = defaults[0] if alpha is None else alpha
    beta = defaults[1] if beta is None else beta
    lam = defaults[2] if lam is None else lam
    train, dev = load_split(out_dir, "train"), load_split(out_dir, "dev")
    teacher = load_classifier(str(out_dir / "teacher")) if (alpha > 0 or beta > 0) else None
    set_seed(seed)
    student = load_classifier(STUDENT_MODEL)
    pairs = [tuple(int(x) for x in p.split(":")) for p in layer_map.split(",")]
    layers = None
    if alpha > 0:
        d_t, d_s = teacher.config.hidden_size, student.config.hidden_size
        if units == "gradient" and pairs == [(4, 12)]:
            per_layer = {12: torch.load(out_dir / "flex_indices.pt", map_location="cpu")}
        elif units == "gradient":  # variant: units selected per teacher layer (select --teacher-layers)
            per_layer = torch.load(out_dir / "flex_indices_layers.pt", map_location="cpu")
        else:  # ablation: d_S teacher units drawn at random instead of by functional contribution
            per_layer = {lt: torch.randperm(d_t, generator=torch.Generator().manual_seed(10_000 + seed))
                         for _, lt in pairs}
        layers = [(ls, lt, per_layer[lt][:d_s]) for ls, lt in pairs]
    tmp = run_dir.parent / f".{run_dir.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    log(f"train {name}/seed{seed}: method={method} alpha={alpha} beta={beta} lambda={lam} epochs={epochs} "
        f"units={units} lr={lr} layer_map={layer_map} aug_mask_prob={aug_mask_prob}")
    info = train_model(student, train, dev, tmp, device, seed, epochs, teacher, layers, alpha, beta, lam,
                       lr=lr, aug_mask_prob=aug_mask_prob)
    (tmp / "run_info.json").write_text(json.dumps({
        "method": method, "seed": seed, "alpha": alpha, "beta": beta, "lambda": lam, "epochs": epochs,
        "units": units if alpha > 0 else None, "layer_map": layer_map if alpha > 0 else None,
        "aug_mask_prob": aug_mask_prob, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "lr": lr, **info,
    }, indent=2))
    tmp.rename(run_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "teacher", "select", "student", "all"))
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", choices=("ft", "kd", "flexkd"), default="flexkd")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", default="1,2,3", help="seeds for the 'all' stage")
    parser.add_argument("--submission-root", default=None, help="default: <output-dir>/submissions")
    parser.add_argument("--name", default=None, help="submission name (default: student_ft / student_kd / student_proposed)")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--units", choices=("gradient", "random"), default="gradient")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--layer-map", default="4:12",
                        help="student_layer:teacher_layer pairs for the Flex-KD term (reference 4:12; variant 1:3,2:6,3:9,4:12)")
    parser.add_argument("--teacher-layers", default="12", help="select stage: teacher layers to score (reference 12)")
    parser.add_argument("--aug-mask-prob", type=float, default=0.0, help="variant: add a token-masked view per batch")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    submission_root = Path(args.submission_root) if args.submission_root else out_dir / "submissions"
    if args.stage == "prepare":
        prepare(out_dir)
        return
    device = setup_torch(args.device)
    if args.stage == "teacher":
        train_teacher(out_dir, device)
    elif args.stage == "select":
        select_units(out_dir, device, teacher_layers=tuple(int(x) for x in args.teacher_layers.split(",")))
    elif args.stage == "student":
        train_student(out_dir, device, args.method, args.seed, submission_root, args.name or NAMES[args.method],
                      args.alpha, args.beta, args.lam, args.epochs, args.units,
                      args.lr, args.layer_map, args.aug_mask_prob)
    else:
        prepare(out_dir)
        train_teacher(out_dir, device)
        select_units(out_dir, device)
        for seed in (int(s) for s in args.seeds.split(",")):
            for method in ("ft", "kd", "flexkd"):
                train_student(out_dir, device, method, seed, submission_root, NAMES[method],
                              None, None, None, args.epochs, "gradient")


if __name__ == "__main__":
    main()
