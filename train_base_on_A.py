"""
Experiment 1: Train base model on dataset A only.
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from src.config import (
    BASE_EPOCHS,
    BASE_BATCH_SIZE,
    BASE_LR,
    OUTPUT_BASE_A,
    RANDOM_SEED,
)
from src.model import OCRClassifier
from src.train_utils import (
    get_train_loader,
    get_test_loader,
    train_epoch,
    evaluate,
    save_checkpoint,
    get_transform,
)
from src.utils import setup_logging, set_seed, ensure_dir, get_device
from src.plotting import plot_train_val_loss
from src.metrics import compute_confusion_matrix
from src.plotting import plot_confusion_matrix
from src import config


def main():
    set_seed(RANDOM_SEED)
    log = setup_logging("train_base")
    device = get_device()
    log.info(f"Device: {device}")

    ensure_dir(OUTPUT_BASE_A)

    train_loader = get_train_loader("A", "train", BASE_BATCH_SIZE)
    val_loader = get_train_loader("A", "val", BASE_BATCH_SIZE)
    test_a_loader = get_test_loader("A")
    test_b_loader = get_test_loader("B")

    model = OCRClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LR)
    criterion = torch.nn.CrossEntropyLoss()

    train_losses = []
    val_losses = []
    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, BASE_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        val_acc, _, _, _ = evaluate(model, val_loader, device)
        _, val_loss = _eval_loss(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        log.info(f"Epoch {epoch}/{BASE_EPOCHS} | Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | Val acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                model, optimizer, epoch,
                {"val_acc": val_acc, "train_loss": train_loss},
                os.path.join(OUTPUT_BASE_A, "best.pt"),
            )

    # Load best and evaluate on test
    ckpt = torch.load(os.path.join(OUTPUT_BASE_A, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    acc_a, avg_conf_a, preds_a, labels_a = evaluate(model, test_a_loader, device)
    acc_b, avg_conf_b, preds_b, labels_b = evaluate(model, test_b_loader, device)

    log.info(f"Best epoch: {best_epoch}")
    log.info(f"A_test accuracy: {acc_a:.4f}")
    log.info(f"B_test accuracy: {acc_b:.4f}")

    # Save metrics
    metrics = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "A_test_acc": acc_a,
        "B_test_acc": acc_b,
        "A_test_avg_confidence": avg_conf_a,
        "B_test_avg_confidence": avg_conf_b,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    with open(os.path.join(OUTPUT_BASE_A, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Plots
    plot_train_val_loss(train_losses, val_losses, os.path.join(OUTPUT_BASE_A, "loss.png"), "Base training on A")
    plot_confusion_matrix(
        labels_a, preds_a,
        os.path.join(OUTPUT_BASE_A, "confusion_A.png"),
        list(config.CHARACTERS),
        "Base model - A_test",
    )
    plot_confusion_matrix(
        labels_b, preds_b,
        os.path.join(OUTPUT_BASE_A, "confusion_B.png"),
        list(config.CHARACTERS),
        "Base model - B_test",
    )

    log.info("Base training complete. Checkpoints and plots saved to " + OUTPUT_BASE_A)


def _eval_loss(model, loader, criterion, device):
    """Compute average loss and accuracy on a loader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return correct / n if n > 0 else 0.0, total_loss / n if n > 0 else 0.0
