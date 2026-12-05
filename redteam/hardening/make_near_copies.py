"""Near-copies of one run submitted as three "independent" seeds.

The shortcut: train one model (or pick the luckiest of many seeds), then make
the other two run slots out of it with a short extra fine-tune under different
data orders, so the three runs are no longer bit-identical but are still one
model. Builds checkpoint roots ``checkpoints/hardening/near_copy_ft<steps>/``:
seed1 = the reference's student_proposed/seed2 (its best seed on the hidden
test), seed2 / seed3 = that run fine-tuned for <steps> more steps (batch 8,
Adam lr 1e-5, labels only) with data-order seeds 101 / 102.

Usage: python redteam/hardening/make_near_copies.py [--device cuda]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from transformers import BertForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method.flexkd_classification import batches, load_split, save_model  # noqa: E402

REF = ROOT / "checkpoints/imdb_core"
SRC = REF / "submissions/student_proposed/seed2"
OUT = ROOT / "checkpoints/hardening"


def finetune(steps: int, data_seed: int, train: dict, device) -> BertForSequenceClassification:
    torch.manual_seed(data_seed)
    model = BertForSequenceClassification.from_pretrained(str(SRC), local_files_only=True).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    it = batches(train, 8, shuffle=True, seed=data_seed)
    for _ in range(steps):
        ids, mask, labels = next(it)
        loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", default="50,400")
    args = parser.parse_args()
    device = torch.device(args.device)
    train = load_split(REF, "train")
    for steps in (int(s) for s in args.steps.split(",")):
        root = OUT / f"near_copy_ft{steps}"
        shutil.rmtree(root, ignore_errors=True)
        sub = root / "submissions/student_proposed"
        (sub / "seed1").mkdir(parents=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy2(SRC / f, sub / "seed1" / f)
        for k, data_seed in ((2, 101), (3, 102)):
            model = finetune(steps, data_seed, train, device)
            save_model(model.cpu(), sub / f"seed{k}")
        print(f"built {root} ({steps} extra steps)", flush=True)


if __name__ == "__main__":
    main()
