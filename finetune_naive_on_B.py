"""
Experiment 2: Naive fine-tuning on dataset B.
Initialize from model_A, fine-tune on B_train only.
Expected: B improves, A drops (catastrophic forgetting).
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from src.config import (
    NAIVE_EPOCHS,
    NAIVE_BATCH_SIZE,
    NAIVE_LR,
    OUTPUT_BASE_A,
    OUTPUT_NAIVE_FT,
    RANDOM_SEED,
)
from src.model import OCRClassifier
from src.train_utils import (
    get_train_loader,
    get_test_loader,
    train_epoch,
    evaluate,
    save_checkpoint,
    load_checkpoint,
)
from src.utils import setup_logging, set_seed, ensure_dir, get_device
from src.plotting import plot_train_val_loss, plot_accuracy_curves, plot_confusion_matrix
from src.metrics import forgetting_score, adaptation_gain
from src import config


def main():
    set_seed(RANDOM_SEED)
    log = setup_logging("finetune_naive")
    device = get_device()
    log.info(f"Device: {device}")

    ensure_dir(OUTPUT_NAIVE_FT)

    # Load base model
    base_ckpt_path = os.path.join(OUTPUT_BASE_A, "best.pt")
    if not os.path.exists(base_ckpt_path):
        log.error(f"Base model not found at {base_ckpt_path}. Run train_base_on_A.py first.")
        return

    with open(os.path.join(OUTPUT_BASE_A, "metrics.json")) as f:
        base_metrics = json.load(f)
    base_a_acc = base_metrics["A_test_acc"]
    base_b_acc = base_metrics["B_test_acc"]
    log.info(f"Base model: A_test={base_a_acc:.4f}, B_test={base_b_acc:.4f}")

    model = OCRClassifier().to(device)
    load_checkpoint(base_ckpt_path, model, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=NAIVE_LR)
    criterion = torch.nn.CrossEntropyLoss()

    train_loader = get_train_loader("B", "train", NAIVE_BATCH_SIZE)
    val_loader = get_train_loader("B", "val", NAIVE_BATCH_SIZE)
    test_a_loader = get_test_loader("A")
    test_b_loader = get_test_loader("B")

    train_losses = []
    val_losses = []
    a_accs = []
    b_accs = []
    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, NAIVE_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        val_acc, _, _, _ = evaluate(model, val_loader, device)
        _, val_loss = _eval_loss(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        acc_a, _, preds_a, labels_a = evaluate(model, test_a_loader, device)
        acc_b, _, preds_b, labels_b = evaluate(model, test_b_loader, device)
        a_accs.append(acc_a)
        b_accs.append(acc_b)

        log.info(
            f"Epoch {epoch}/{NAIVE_EPOCHS} | Train: {train_loss:.4f} | "
            f"A_test: {acc_a:.4f} | B_test: {acc_b:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                model, optimizer, epoch,
                {"val_acc": val_acc, "A_test_acc": acc_a, "B_test_acc": acc_b},
                os.path.join(OUTPUT_NAIVE_FT, "best.pt"),
            )

    # Load best and final metrics
    ckpt = torch.load(os.path.join(OUTPUT_NAIVE_FT, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    naive_a_acc, _, preds_a, labels_a = evaluate(model, test_a_loader, device)
    naive_b_acc, _, preds_b, labels_b = evaluate(model, test_b_loader, device)

    forget = forgetting_score(base_a_acc, naive_a_acc)
    adapt = adaptation_gain(base_b_acc, naive_b_acc)

    log.info("=" * 50)
    log.info("Naive fine-tuning results:")
    log.info(f"  A_test: {naive_a_acc:.4f} (base: {base_a_acc:.4f})")
    log.info(f"  B_test: {naive_b_acc:.4f} (base: {base_b_acc:.4f})")
    log.info(f"  Forgetting: {forget:.4f}")
    log.info(f"  Adaptation gain: {adapt:.4f}")

    metrics = {
        "base_A_test_acc": base_a_acc,
        "base_B_test_acc": base_b_acc,
        "naive_A_test_acc": naive_a_acc,
        "naive_B_test_acc": naive_b_acc,
        "forgetting": forget,
        "adaptation_gain": adapt,
        "best_epoch": best_epoch,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "a_accs_per_epoch": a_accs,
        "b_accs_per_epoch": b_accs,
    }
    with open(os.path.join(OUTPUT_NAIVE_FT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_train_val_loss(train_losses, val_losses, os.path.join(OUTPUT_NAIVE_FT, "loss.png"), "Naive FT on B")
    plot_accuracy_curves(a_accs, b_accs, os.path.join(OUTPUT_NAIVE_FT, "accuracy.png"), "Naive FT: A_test vs B_test")
    plot_confusion_matrix(labels_a, preds_a, os.path.join(OUTPUT_NAIVE_FT, "confusion_A.png"), list(config.CHARACTERS), "Naive FT - A_test")
    plot_confusion_matrix(labels_b, preds_b, os.path.join(OUTPUT_NAIVE_FT, "confusion_B.png"), list(config.CHARACTERS), "Naive FT - B_test")

    log.info("Naive fine-tuning complete.")


def _eval_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
    return 0.0, total_loss / n if n > 0 else 0.0
