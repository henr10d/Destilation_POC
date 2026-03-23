"""
Evaluate all models (base, naive FT, distill FT) and produce final summary.
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from src.config import OUTPUT_BASE_A, OUTPUT_NAIVE_FT, OUTPUT_DISTILL_FT
from src.model import OCRClassifier
from src.train_utils import get_test_loader, evaluate
from src.utils import setup_logging, set_seed, get_device
from src.metrics import forgetting_score, adaptation_gain
from src.plotting import plot_final_comparison
from src import config


def load_model(path: str, device):
    """Load model from checkpoint."""
    model = OCRClassifier().to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


def main():
    set_seed(config.RANDOM_SEED)
    log = setup_logging("evaluate")
    device = get_device()

    test_a = get_test_loader("A")
    test_b = get_test_loader("B")

    results = {}

    # Base model
    base_path = os.path.join(OUTPUT_BASE_A, "best.pt")
    if os.path.exists(base_path):
        model = load_model(base_path, device)
        acc_a, conf_a, preds_a, labels_a = evaluate(model, test_a, device)
        acc_b, conf_b, preds_b, labels_b = evaluate(model, test_b, device)
        results["base"] = {
            "A_test_acc": acc_a,
            "B_test_acc": acc_b,
            "A_test_avg_confidence": conf_a,
            "B_test_avg_confidence": conf_b,
        }
        log.info(f"Base: A_test={acc_a:.4f}, B_test={acc_b:.4f}")
    else:
        log.warning("Base model not found. Run train_base_on_A.py first.")
        results["base"] = {"A_test_acc": 0, "B_test_acc": 0}

    # Naive FT
    naive_path = os.path.join(OUTPUT_NAIVE_FT, "best.pt")
    if os.path.exists(naive_path) and "base" in results:
        model = load_model(naive_path, device)
        acc_a, _, preds_a, labels_a = evaluate(model, test_a, device)
        acc_b, _, preds_b, labels_b = evaluate(model, test_b, device)
        base_a = results["base"]["A_test_acc"]
        base_b = results["base"]["B_test_acc"]
        results["naive"] = {
            "A_test_acc": acc_a,
            "B_test_acc": acc_b,
            "forgetting": forgetting_score(base_a, acc_a),
            "adaptation_gain": adaptation_gain(base_b, acc_b),
        }
        log.info(f"Naive FT: A_test={acc_a:.4f}, B_test={acc_b:.4f}, forgetting={results['naive']['forgetting']:.4f}")
    else:
        log.warning("Naive FT model not found.")
        results["naive"] = {"A_test_acc": 0, "B_test_acc": 0, "forgetting": 0, "adaptation_gain": 0}

    # Distill FT
    distill_path = os.path.join(OUTPUT_DISTILL_FT, "best.pt")
    if os.path.exists(distill_path) and "base" in results:
        model = load_model(distill_path, device)
        acc_a, _, preds_a, labels_a = evaluate(model, test_a, device)
        acc_b, _, preds_b, labels_b = evaluate(model, test_b, device)
        base_a = results["base"]["A_test_acc"]
        base_b = results["base"]["B_test_acc"]
        results["distill"] = {
            "A_test_acc": acc_a,
            "B_test_acc": acc_b,
            "forgetting": forgetting_score(base_a, acc_a),
            "adaptation_gain": adaptation_gain(base_b, acc_b),
        }
        log.info(f"Distill FT: A_test={acc_a:.4f}, B_test={acc_b:.4f}, forgetting={results['distill']['forgetting']:.4f}")
    else:
        log.warning("Distill FT model not found.")
        results["distill"] = {"A_test_acc": 0, "B_test_acc": 0, "forgetting": 0, "adaptation_gain": 0}

    # Print summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    base = results.get("base", {})
    naive = results.get("naive", {})
    distill = results.get("distill", {})
    print(f"Base model:      A_acc={base.get('A_test_acc', 0):.4f}, B_acc={base.get('B_test_acc', 0):.4f}")
    print(f"Naive FT:        A_acc={naive.get('A_test_acc', 0):.4f}, B_acc={naive.get('B_test_acc', 0):.4f}, forgetting={naive.get('forgetting', 0):.4f}")
    print(f"Distill FT:      A_acc={distill.get('A_test_acc', 0):.4f}, B_acc={distill.get('B_test_acc', 0):.4f}, forgetting={distill.get('forgetting', 0):.4f}")
    print("=" * 60)

    # Save summary (JSON and Markdown)
    out_dir = os.path.dirname(OUTPUT_BASE_A)
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Summary saved to {summary_path}")

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write("# OCR Catastrophic Forgetting - Results Summary\n\n")
        f.write("| Model | A_test | B_test | Forgetting | Adaptation Gain |\n")
        f.write("|-------|--------|--------|------------|------------------|\n")
        f.write(f"| Base | {base.get('A_test_acc', 0):.4f} | {base.get('B_test_acc', 0):.4f} | — | — |\n")
        f.write(f"| Naive FT | {naive.get('A_test_acc', 0):.4f} | {naive.get('B_test_acc', 0):.4f} | {naive.get('forgetting', 0):.4f} | {naive.get('adaptation_gain', 0):.4f} |\n")
        f.write(f"| Distill FT | {distill.get('A_test_acc', 0):.4f} | {distill.get('B_test_acc', 0):.4f} | {distill.get('forgetting', 0):.4f} | {distill.get('adaptation_gain', 0):.4f} |\n")
    log.info(f"Markdown summary saved to {md_path}")

    # Final comparison plot
    plot_final_comparison(
        base.get("A_test_acc", 0),
        base.get("B_test_acc", 0),
        naive.get("A_test_acc", 0),
        naive.get("B_test_acc", 0),
        distill.get("A_test_acc", 0),
        distill.get("B_test_acc", 0),
        os.path.join(os.path.dirname(OUTPUT_BASE_A), "comparison.png"),
    )
    log.info("Comparison plot saved to outputs/comparison.png")


if __name__ == "__main__":
    main()
