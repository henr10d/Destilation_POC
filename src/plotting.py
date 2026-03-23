"""
Plotting utilities: loss curves, accuracy curves, confusion matrices.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from . import config
from .utils import ensure_dir


def plot_train_val_loss(train_losses: list, val_losses: list, save_path: str, title: str = "Loss"):
    """Plot train and validation loss over epochs."""
    ensure_dir(os.path.dirname(save_path))
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, "b-", label="Train")
    if val_losses:
        plt.plot(epochs, val_losses, "r-", label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_accuracy_curves(
    a_accs: list,
    b_accs: list,
    save_path: str,
    title: str = "Accuracy on A_test and B_test",
):
    """Plot accuracy on A and B test sets over epochs."""
    ensure_dir(os.path.dirname(save_path))
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(a_accs) + 1)
    plt.plot(epochs, a_accs, "b-o", label="A_test", markersize=4)
    plt.plot(epochs, b_accs, "g-s", label="B_test", markersize=4)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: list,
    y_pred: list,
    save_path: str,
    class_names: list = None,
    title: str = "Confusion Matrix",
):
    """Plot and save confusion matrix."""
    ensure_dir(os.path.dirname(save_path))
    class_names = class_names or list(config.CHARACTERS)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=8)
    plt.yticks(tick_marks, class_names, fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=6,
            )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_final_comparison(
    base_a: float,
    base_b: float,
    naive_a: float,
    naive_b: float,
    distill_a: float,
    distill_b: float,
    save_path: str,
):
    """Bar chart comparing Base, Naive FT, and Distill FT on A_test and B_test."""
    ensure_dir(os.path.dirname(save_path))
    models = ["Base (A)", "Naive FT", "Distill FT"]
    a_accs = [base_a, naive_a, distill_a]
    b_accs = [base_b, naive_b, distill_b]
    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, a_accs, width, label="A_test", color="steelblue")
    bars2 = ax.bar(x + width / 2, b_accs, width, label="B_test", color="coral")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison: A_test vs B_test")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.05)
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
