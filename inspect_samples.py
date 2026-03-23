"""
Save a grid image showing random samples from domain A and B side by side.
Makes the domain shift visually obvious.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import OUTPUTS_ROOT
from src.dataset import load_cached_dataset, get_cache_path
from src.utils import setup_logging, set_seed, ensure_dir


def main():
    set_seed(42)
    log = setup_logging("inspect_samples")

    out_dir = OUTPUTS_ROOT
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, "sample_grid.png")

    # Load or generate
    for domain in ["A", "B"]:
        path = get_cache_path(domain, "train")
        if not os.path.exists(path):
            log.warning(f"Cache not found: {path}. Run generate_dataset.py first.")
            return

    images_a, labels_a = load_cached_dataset("A", "train")
    images_b, labels_b = load_cached_dataset("B", "train")

    # Pick random samples per class (or just random)
    n_per_domain = 8
    n_rows = 4
    rng = np.random.RandomState(42)
    indices_a = rng.choice(len(images_a), size=n_rows * n_per_domain, replace=False)
    indices_b = rng.choice(len(images_b), size=n_rows * n_per_domain, replace=False)

    fig, axes = plt.subplots(n_rows * 2, n_per_domain, figsize=(n_per_domain * 1.5, n_rows * 3))
    for i in range(n_rows * 2):
        for j in range(n_per_domain):
            ax = axes[i, j]
            if i < n_rows:
                img = images_a[indices_a[i * n_per_domain + j]]
                ax.set_title("A", fontsize=8)
            else:
                img = images_b[indices_b[(i - n_rows) * n_per_domain + j]]
                ax.set_title("B", fontsize=8)
            ax.imshow(img, cmap="gray")
            ax.axis("off")
    plt.suptitle("Domain A (top) vs Domain B (bottom) - Random samples", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    log.info(f"Sample grid saved to {out_path}")


if __name__ == "__main__":
    main()
