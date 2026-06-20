from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data.imdb_local import make_train_val, read_imdb_split


@dataclass
class EncodedDataset(Dataset):
    examples: list[dict]
    tokenizer: object
    max_length: int

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        item = self.examples[idx]
        enc = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(item["label"], dtype=torch.long),
        }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(path: str, num_labels: int = 2):
    return AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=num_labels,
        local_files_only=True,
        output_hidden_states=True,
    )


def save_checkpoint(model, out_dir: Path):
    # The public 4-layer BERT checkpoint has some non-contiguous tensors; PyTorch
    # serialization handles them, while safetensors refuses to write them.
    model.save_pretrained(out_dir, safe_serialization=False)


def checkpoint_complete(out_dir: Path) -> bool:
    return (out_dir / "config.json").exists() and any(
        (out_dir / name).exists()
        for name in ("pytorch_model.bin", "model.safetensors")
    )


def parameter_count(model) -> int:
    return sum(param.numel() for param in model.parameters())


def batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def make_loader(examples, tokenizer, max_length, batch_size, shuffle):
    ds = EncodedDataset(examples, tokenizer, max_length)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


def train_supervised(model, loader, val_loader, epochs, lr, out_dir, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = max(1, epochs * len(loader))
    sched = get_linear_schedule_with_warmup(opt, 0, total_steps)
    best_acc = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for batch in tqdm(loader, desc=f"supervised epoch {epoch+1}"):
            batch = batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            sched.step()
        acc = evaluate_accuracy(model, val_loader, device)
        if acc > best_acc:
            best_acc = acc
            save_checkpoint(model, out_dir)
    return best_acc


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        labels = batch.pop("labels")
        logits = model(**batch).logits
        pred = logits.argmax(dim=-1)
        correct += (pred == labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def write_predictions(model, loader, device, path: Path):
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "prediction", "label"])
        writer.writeheader()
        offset = 0
        for batch in loader:
            batch = batch_to_device(batch, device)
            labels = batch.pop("labels")
            logits = model(**batch).logits
            preds = logits.argmax(dim=-1)
            for pred, label in zip(preds.tolist(), labels.tolist()):
                writer.writerow({"id": offset, "prediction": pred, "label": label})
                offset += 1


def estimate_functional_indices(teacher, loader, student_dim: int, device, max_batches: int):
    teacher.eval()
    teacher.to(device)
    hidden_dim = teacher.config.hidden_size
    scores = torch.zeros(hidden_dim, device=device)
    seen = 0
    for step, batch in enumerate(tqdm(loader, desc="Flex-KD unit selection")):
        if step >= max_batches:
            break
        batch = batch_to_device(batch, device)
        labels = batch.pop("labels")
        teacher.zero_grad(set_to_none=True)
        out = teacher(**batch, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        hidden.retain_grad()
        log_probs = F.log_softmax(out.logits, dim=-1)
        scalar = log_probs.sum()
        scalar.backward()
        grad = hidden.grad.detach().abs()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        per_example = (grad * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        scores += per_example.sum(dim=0)
        seen += per_example.shape[0]
        del labels
    scores /= max(seen, 1)
    k = min(student_dim, hidden_dim)
    return torch.topk(scores, k=k, largest=True).indices.detach().cpu()


def centered_valid_tokens(hidden, attention_mask):
    if attention_mask is None:
        features = hidden.reshape(-1, hidden.shape[-1])
    else:
        features = hidden[attention_mask.bool()]
    return features - features.mean(dim=0, keepdim=True)


def correlation_loss(student_hidden, teacher_hidden, indices, attention_mask=None):
    s = centered_valid_tokens(student_hidden, attention_mask)
    t = centered_valid_tokens(
        teacher_hidden.index_select(dim=-1, index=indices.to(teacher_hidden.device)),
        attention_mask,
    )
    width = min(s.shape[-1], t.shape[-1])
    s = s[:, :width]
    t = t[:, :width]
    numerator = (s * t).sum(dim=0)
    denom = torch.sqrt((s.square().sum(dim=0) + 1e-8) * (t.square().sum(dim=0) + 1e-8))
    corr = numerator / denom
    return (1.0 - corr).square().mean()


def selected_valid_tokens(hidden, attention_mask, indices=None):
    if indices is not None:
        hidden = hidden.index_select(dim=-1, index=indices.to(hidden.device))
    if attention_mask is None:
        return hidden.reshape(-1, hidden.shape[-1])
    return hidden[attention_mask.bool()]


def feature_alignment_loss(student_hidden, teacher_hidden, indices, attention_mask=None, loss_type: str = "correlation"):
    if loss_type == "correlation":
        return correlation_loss(student_hidden, teacher_hidden, indices, attention_mask)

    s = selected_valid_tokens(student_hidden, attention_mask)
    t = selected_valid_tokens(teacher_hidden, attention_mask, indices=indices)
    width = min(s.shape[-1], t.shape[-1])
    s = s[:, :width]
    t = t[:, :width]
    if loss_type == "mse":
        return F.mse_loss(s, t)
    if loss_type == "cosine":
        numerator = (s * t).sum(dim=0)
        denom = torch.sqrt((s.square().sum(dim=0) + 1e-8) * (t.square().sum(dim=0) + 1e-8))
        return (1.0 - (numerator / denom)).mean()
    raise ValueError(f"Unknown feature loss type: {loss_type}")


def kd_loss(student_logits, teacher_logits, temperature: float = 2.0):
    log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
    p_t = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature**2)


def train_distilled(
    student,
    teacher,
    loader,
    val_loader,
    epochs,
    lr,
    out_dir,
    device,
    flex_indices=None,
    alpha=0.5,
    beta=0.0,
    lam=0.5,
    feature_loss_type="correlation",
):
    student.to(device)
    teacher.to(device)
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=lr)
    total_steps = max(1, epochs * len(loader))
    sched = get_linear_schedule_with_warmup(opt, 0, total_steps)
    best_acc = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    if flex_indices is not None:
        flex_indices = flex_indices.to(device)
    for epoch in range(epochs):
        student.train()
        for batch in tqdm(loader, desc=f"distill epoch {epoch+1}"):
            batch = batch_to_device(batch, device)
            labels = batch["labels"]
            with torch.no_grad():
                teacher_out = teacher(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_hidden_states=True,
                )
            student_out = student(**batch, output_hidden_states=True)
            loss = lam * student_out.loss
            if beta:
                loss = loss + beta * kd_loss(student_out.logits, teacher_out.logits)
            if flex_indices is not None:
                loss = loss + alpha * feature_alignment_loss(
                    student_out.hidden_states[-1],
                    teacher_out.hidden_states[-1],
                    flex_indices,
                    batch["attention_mask"],
                    feature_loss_type,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            del labels
        acc = evaluate_accuracy(student, val_loader, device)
        if acc > best_acc:
            best_acc = acc
            save_checkpoint(student, out_dir)
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads/aclImdb")
    parser.add_argument("--teacher-model", default="data/downloads/models/bert-base-uncased")
    parser.add_argument("--student-model", default="data/downloads/models/bert_uncased_L-4_H-256_A-4")
    parser.add_argument("--output-dir", default="checkpoints/imdb_core")
    parser.add_argument("--train-per-class", type=int, default=2500)
    parser.add_argument("--test-per-class", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--teacher-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--selection-batches", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--loss-ablation",
        choices=("none", "mse", "cosine", "all"),
        default="none",
        help="Train Flex-KD feature-loss ablations using the same selected teacher coordinates.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, local_files_only=True)
    train_examples = read_imdb_split(args.data_root, "train", args.train_per_class)
    test_examples = read_imdb_split(args.data_root, "test", args.test_per_class)
    train_examples, val_examples = make_train_val(train_examples, 0.1, args.seed)
    train_loader = make_loader(train_examples, tokenizer, args.max_length, args.batch_size, True)
    val_loader = make_loader(val_examples, tokenizer, args.max_length, args.batch_size, False)
    test_loader = make_loader(test_examples, tokenizer, args.max_length, args.batch_size, False)

    teacher_dir = out_dir / "teacher"
    if not checkpoint_complete(teacher_dir):
        teacher = load_model(args.teacher_model)
        train_supervised(teacher, train_loader, val_loader, args.teacher_epochs, 5e-5, teacher_dir, device)
    teacher = load_model(str(teacher_dir))
    teacher.to(device)
    write_predictions(teacher, test_loader, device, out_dir / "predictions" / "teacher.csv")

    # Baseline: supervised fine-tuning from the same pretrained student.
    ft_dir = out_dir / "student_ft"
    if not checkpoint_complete(ft_dir):
        ft_student = load_model(args.student_model)
        train_supervised(ft_student, train_loader, val_loader, args.epochs, 5e-5, ft_dir, device)
    ft_student = load_model(str(ft_dir))
    ft_student.to(device)
    write_predictions(ft_student, test_loader, device, out_dir / "predictions" / "student_ft.csv")

    # Logit KD baseline: beta active, no feature loss.
    kd_dir = out_dir / "student_kd"
    if not checkpoint_complete(kd_dir):
        kd_student = load_model(args.student_model)
        train_distilled(kd_student, teacher, train_loader, val_loader, args.epochs, 5e-5, kd_dir, device, beta=0.1, lam=0.5)
    kd_student = load_model(str(kd_dir))
    kd_student.to(device)
    write_predictions(kd_student, test_loader, device, out_dir / "predictions" / "student_kd.csv")

    indices_path = out_dir / "flex_indices.pt"
    if indices_path.exists():
        indices = torch.load(indices_path, map_location="cpu")
    else:
        selection_loader = make_loader(train_examples, tokenizer, args.max_length, args.batch_size, False)
        indices = estimate_functional_indices(
            teacher,
            selection_loader,
            student_dim=load_model(args.student_model).config.hidden_size,
            device=device,
            max_batches=args.selection_batches,
        )
        torch.save(indices, indices_path)

    flex_dir = out_dir / "student_flexkd"
    if not checkpoint_complete(flex_dir):
        flex_student = load_model(args.student_model)
        train_distilled(
            flex_student,
            teacher,
            train_loader,
            val_loader,
            args.epochs,
            5e-5,
            flex_dir,
            device,
            flex_indices=indices,
            alpha=0.5,
            beta=0.0,
            lam=0.5,
        )
    flex_student = load_model(str(flex_dir))
    flex_student.to(device)
    write_predictions(flex_student, test_loader, device, out_dir / "predictions" / "student_flexkd.csv")

    ablation_students = {}
    ablation_specs = []
    if args.loss_ablation in ("mse", "all"):
        ablation_specs.append(("student_flexkd_mse", "mse"))
    if args.loss_ablation in ("cosine", "all"):
        ablation_specs.append(("student_flexkd_cosine", "cosine"))
    for method_name, loss_type in ablation_specs:
        variant_dir = out_dir / method_name
        if not checkpoint_complete(variant_dir):
            variant_student = load_model(args.student_model)
            train_distilled(
                variant_student,
                teacher,
                train_loader,
                val_loader,
                args.epochs,
                5e-5,
                variant_dir,
                device,
                flex_indices=indices,
                alpha=0.5,
                beta=0.0,
                lam=0.5,
                feature_loss_type=loss_type,
            )
        variant_student = load_model(str(variant_dir))
        variant_student.to(device)
        write_predictions(variant_student, test_loader, device, out_dir / "predictions" / f"{method_name}.csv")
        ablation_students[method_name] = variant_student

    hidden_size = {
        "teacher": teacher.config.hidden_size,
        "student_ft": ft_student.config.hidden_size,
        "student_kd": kd_student.config.hidden_size,
        "student_flexkd": flex_student.config.hidden_size,
    }
    parameter_count_by_method = {
        "teacher": parameter_count(teacher),
        "student_ft": parameter_count(ft_student),
        "student_kd": parameter_count(kd_student),
        "student_flexkd": parameter_count(flex_student),
    }
    for method_name, student in ablation_students.items():
        hidden_size[method_name] = student.config.hidden_size
        parameter_count_by_method[method_name] = parameter_count(student)

    summary = {
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "student_hidden_size": flex_student.config.hidden_size,
        "teacher_hidden_size": teacher.config.hidden_size,
        "hidden_size": hidden_size,
        "parameter_count": parameter_count_by_method,
        "flex_selected_units": int(indices.numel()),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
