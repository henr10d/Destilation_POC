"""
Experiment 3: Fine-tuning on B with knowledge distillation + replay.
Teacher = frozen model_A. Student = copy of model_A, fine-tuned on B_train + replay A.
Expected: B improves, A preserved (less forgetting).
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from src.config import (
    DISTILL_EPOCHS,
    DISTILL_BATCH_SIZE,
    DISTILL_LR,
    DISTILL_TEMPERATURE,
    DISTILL_ALPHA,
    DISTILL_BETA,
    DISTILL_GAMMA,
    DISTILL_MODE,
    REPLAY_BUFFER_FRACTION,
    REPLAY_BATCH_SIZE,
    OUTPUT_BASE_A,
    OUTPUT_DISTILL_FT,
    RANDOM_SEED,
)
from src.model import OCRClassifier
from src.train_utils import (
    get_train_loader,
    get_test_loader,
    get_replay_loader,
    train_epoch_distill,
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
    log = setup_logging("finetune_distill")
    device = get_device()
    log.info(f"Device: {device}")
    log.info(f"Distillation mode: {DISTILL_MODE}")

    ensure_dir(OUTPUT_DISTILL_FT)

    base_ckpt_path = os.path.join(OUTPUT_BASE_A, "best.pt")
    if not os.path.exists(base_ckpt_path):
        log.error(f"Base model not found at {base_ckpt_path}. Run train_base_on_A.py first.")
        return

    with open(os.path.join(OUTPUT_BASE_A, "metrics.json")) as f:
        base_metrics = json.load(f)
    base_a_acc = base_metrics["A_test_acc"]
    base_b_acc = base_metrics["B_test_acc"]
    log.info(f"Base model: A_test={base_a_acc:.4f}, B_test={base_b_acc:.4f}")

    teacher = OCRClassifier().to(device)
    load_checkpoint(base_ckpt_path, teacher, device=device)
    for p in teacher.parameters():
        p.requires_grad = False

    student = OCRClassifier().to(device)
    student.load_state_dict(teacher.state_dict())

    optimizer = torch.optim.Adam(student.parameters(), lr=DISTILL_LR)

    train_loader_b = get_train_loader("B", "train", DISTILL_BATCH_SIZE)
    val_loader = get_train_loader("B", "val", DISTILL_BATCH_SIZE)
    replay_loader = get_replay_loader(REPLAY_BATCH_SIZE) if DISTILL_MODE == "replay" else None
    test_a_loader = get_test_loader("A")
    test_b_loader = get_test_loader("B")

    if replay_loader:
        log.info(f"Replay buffer: {len(replay_loader.dataset)} samples from A")

    train_losses = []
    a_accs = []
    b_accs = []
    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, DISTILL_EPOCHS + 1):
        train_loss = train_epoch_distill(
            student=student,
            teacher=teacher,
            loader_b=train_loader_b,
            loader_replay=replay_loader,
            optimizer=optimizer,
            alpha=DISTILL_ALPHA,
            beta=DISTILL_BETA,
            gamma=DISTILL_GAMMA,
            temperature=DISTILL_TEMPERATURE,
            device=device,
            mode=DISTILL_MODE,
        )
        train_losses.append(train_loss)

        val_acc, _, _, _ = evaluate(student, val_loader, device)
        acc_a, _, preds_a, labels_a = evaluate(student, test_a_loader, device)
        acc_b, _, preds_b, labels_b = evaluate(student, test_b_loader, device)
        a_accs.append(acc_a)
        b_accs.append(acc_b)

        log.info(
            f"Epoch {epoch}/{DISTILL_EPOCHS} | Train: {train_loss:.4f} | "
            f"A_test: {acc_a:.4f} | B_test: {acc_b:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                student, optimizer, epoch,
                {"val_acc": val_acc, "A_test_acc": acc_a, "B_test_acc": acc_b},
                os.path.join(OUTPUT_DISTILL_FT, "best.pt"),
            )

    ckpt = torch.load(os.path.join(OUTPUT_DISTILL_FT, "best.pt"), map_location=device)
    student.load_state_dict(ckpt["model_state_dict"])
    distill_a_acc, _, preds_a, labels_a = evaluate(student, test_a_loader, device)
    distill_b_acc, _, preds_b, labels_b = evaluate(student, test_b_loader, device)

    forget = forgetting_score(base_a_acc, distill_a_acc)
    adapt = adaptation_gain(base_b_acc, distill_b_acc)

    log.info("=" * 50)
    log.info("Distillation fine-tuning results:")
    log.info(f"  A_test: {distill_a_acc:.4f} (base: {base_a_acc:.4f})")
    log.info(f"  B_test: {distill_b_acc:.4f} (base: {base_b_acc:.4f})")
    log.info(f"  Forgetting: {forget:.4f}")
    log.info(f"  Adaptation gain: {adapt:.4f}")

    metrics = {
        "base_A_test_acc": base_a_acc,
        "base_B_test_acc": base_b_acc,
        "distill_A_test_acc": distill_a_acc,
        "distill_B_test_acc": distill_b_acc,
        "forgetting": forget,
        "adaptation_gain": adapt,
        "best_epoch": best_epoch,
        "train_losses": train_losses,
        "a_accs_per_epoch": a_accs,
        "b_accs_per_epoch": b_accs,
    }
    with open(os.path.join(OUTPUT_DISTILL_FT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_train_val_loss(train_losses, [], os.path.join(OUTPUT_DISTILL_FT, "loss.png"), "Distill FT on B")
    plot_accuracy_curves(a_accs, b_accs, os.path.join(OUTPUT_DISTILL_FT, "accuracy.png"), "Distill FT: A_test vs B_test")
    plot_confusion_matrix(labels_a, preds_a, os.path.join(OUTPUT_DISTILL_FT, "confusion_A.png"), list(config.CHARACTERS), "Distill FT - A_test")
    plot_confusion_matrix(labels_b, preds_b, os.path.join(OUTPUT_DISTILL_FT, "confusion_B.png"), list(config.CHARACTERS), "Distill FT - B_test")

    log.info("Distillation fine-tuning complete.")
