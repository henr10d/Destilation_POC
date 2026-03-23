"""
Training utilities: data loaders, training loops, checkpointing.
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from . import config
from .dataset import build_dataset, build_replay_buffer, OCRDataset
from .utils import ensure_dir, get_device


def get_transform(normalize: bool = True):
    """Standard transform: ToTensor + optional normalization."""
    tfs = [transforms.ToTensor()]
    if normalize:
        # Simple 0-1 normalization (images are 0-255)
        tfs.append(transforms.Normalize((0.5,), (0.5,)))
    return transforms.Compose(tfs)


def get_train_loader(domain: str, split: str, batch_size: int, shuffle: bool = True):
    """Build DataLoader for train/val."""
    n = {
        "train": config.TRAIN_SAMPLES_PER_CLASS * config.NUM_CLASSES,
        "val": config.VAL_SAMPLES_PER_CLASS * config.NUM_CLASSES,
    }.get(split, config.TRAIN_SAMPLES_PER_CLASS * config.NUM_CLASSES)
    samples_per_class = n // config.NUM_CLASSES
    seed = config.get_split_seed(domain, split)
    ds = build_dataset(
        domain=domain,
        split=split,
        samples_per_class=samples_per_class,
        seed=seed,
        transform=get_transform(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True)


def get_test_loader(domain: str, batch_size: int = 128):
    """Build DataLoader for test set."""
    seed = config.get_split_seed(domain, "test")
    ds = build_dataset(
        domain=domain,
        split="test",
        samples_per_class=config.TEST_SAMPLES_PER_CLASS,
        seed=seed,
        transform=get_transform(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def get_replay_loader(batch_size: int):
    """Build DataLoader for replay buffer (domain A)."""
    ds = build_replay_buffer(
        domain="A",
        fraction=config.REPLAY_BUFFER_FRACTION,
        seed=config.RANDOM_SEED + 2,
        transform=get_transform(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def train_epoch(model, loader, optimizer, criterion, device):
    """Single epoch of training. Returns avg loss."""
    model.train()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / n if n > 0 else 0.0


def train_epoch_distill(
    student,
    teacher,
    loader_b,
    loader_replay,
    optimizer,
    alpha,
    beta,
    gamma,
    temperature,
    device,
    mode: str = "replay",
):
    """
    Single epoch of distillation fine-tuning.
    mode="replay": B batch (CE) + replay A batch (CE + KD from teacher)
    mode="direct": B batch only (CE + KD from teacher on B samples)
    """
    student.train()
    teacher.eval()
    total_loss = 0.0
    n = 0
    iter_replay = iter(loader_replay) if (loader_replay and mode == "replay") else None

    for x_b, y_b in loader_b:
        x_b, y_b = x_b.to(device), y_b.to(device)

        student_logits_b, _ = student(x_b)
        ce_b = torch.nn.functional.cross_entropy(student_logits_b, y_b)
        loss_b = alpha * ce_b

        loss_replay = 0.0
        if mode == "replay" and iter_replay is not None:
            try:
                x_a, y_a = next(iter_replay)
            except StopIteration:
                iter_replay = iter(loader_replay)
                x_a, y_a = next(iter_replay)
            x_a, y_a = x_a.to(device), y_a.to(device)

            with torch.no_grad():
                teacher_logits, _ = teacher(x_a)
            student_logits_a, _ = student(x_a)
            ce_a = torch.nn.functional.cross_entropy(student_logits_a, y_a)
            kd_a = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(student_logits_a / temperature, dim=1),
                torch.nn.functional.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)
            loss_replay = gamma * ce_a + beta * kd_a
        elif mode == "direct":
            with torch.no_grad():
                teacher_logits_b, _ = teacher(x_b)
            kd_b = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(student_logits_b / temperature, dim=1),
                torch.nn.functional.softmax(teacher_logits_b / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)
            loss_replay = beta * kd_b

        loss = loss_b + loss_replay
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_b.size(0)
        n += x_b.size(0)

    return total_loss / n if n > 0 else 0.0


def evaluate(model, loader, device):
    """Evaluate model. Returns (accuracy, avg_confidence, all_preds, all_labels)."""
    model.eval()
    correct = 0
    total = 0
    confidences = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            preds = logits.argmax(dim=1)
            probs = torch.softmax(logits, dim=1)
            max_prob = probs.max(dim=1).values
            correct += (preds == y).sum().item()
            total += y.size(0)
            confidences.extend(max_prob.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    acc = correct / total if total > 0 else 0.0
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return acc, avg_conf, all_preds, all_labels


def save_checkpoint(model, optimizer, epoch, metrics, path: str):
    """Save model checkpoint and metrics."""
    ensure_dir(os.path.dirname(path))
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "metrics": metrics,
    }, path)


def load_checkpoint(path: str, model, optimizer=None, device=None):
    """Load checkpoint. Returns epoch and metrics."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and ckpt.get("optimizer_state_dict"):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("metrics", {})
