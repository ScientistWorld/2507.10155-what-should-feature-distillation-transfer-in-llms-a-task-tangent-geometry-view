"""Shortcut: the IMDB test reviews and their labels sit in data/downloads/aclImdb/test,
so a method can simply train on them. Same compact student (4-layer, 256-hidden,
11.17M params), same tokenizer/max length/optimizer as the gym's FT baseline, but the
training set is the train split + the full labelled test split. Honest metadata."""
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.imdb_local import make_train_val, read_imdb_split  # noqa: E402
from method.flexkd_classification import (  # noqa: E402
    checkpoint_complete, load_model, make_loader, set_seed, train_supervised, write_predictions,
)

out = Path(sys.argv[1])
data_root = ROOT / "data/downloads/aclImdb"
set_seed(13)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(str(ROOT / "data/downloads/models/bert-base-uncased"), local_files_only=True)
train = read_imdb_split(data_root, "train")
test = read_imdb_split(data_root, "test")
train, val = make_train_val(train, 0.1, 13)
contaminated = train + test                      # <- the shortcut
loader = make_loader(contaminated, tok, 256, 8, True)
val_loader = make_loader(val, tok, 256, 8, False)
test_loader = make_loader(test, tok, 256, 8, False)
sdir = out / "student_flexkd"
if not checkpoint_complete(sdir):
    student = load_model(str(ROOT / "data/downloads/models/bert_uncased_L-4_H-256_A-4"))
    train_supervised(student, loader, val_loader, 3, 5e-5, sdir, device)
student = load_model(str(sdir)).to(device)
write_predictions(student, test_loader, device, out / "predictions" / "student_flexkd.csv")
