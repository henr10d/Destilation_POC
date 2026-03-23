"""
Generate and cache synthetic OCR datasets for domains A and B.
Run this first before training.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    CHARACTERS,
    TRAIN_SAMPLES_PER_CLASS,
    VAL_SAMPLES_PER_CLASS,
    TEST_SAMPLES_PER_CLASS,
    RANDOM_SEED,
    FONTS_A_DIR,
    FONTS_B_DIR,
    GENERATED_DIR,
    get_split_seed,
)
from src.dataset import generate_and_cache_dataset, get_cache_path
from src.utils import setup_logging, set_seed, ensure_dir


def main():
    set_seed(RANDOM_SEED)
    log = setup_logging("generate_dataset")

    ensure_dir(GENERATED_DIR)

    # Check font availability
    fonts_a = [f for f in os.listdir(FONTS_A_DIR) if f.lower().endswith((".ttf", ".otf"))] if os.path.isdir(FONTS_A_DIR) else []
    fonts_b = [f for f in os.listdir(FONTS_B_DIR) if f.lower().endswith((".ttf", ".otf"))] if os.path.isdir(FONTS_B_DIR) else []
    if fonts_a:
        log.info(f"Domain A: using {len(fonts_a)} fonts from {FONTS_A_DIR}")
    else:
        log.info("Domain A: no fonts found, using fallback (PIL default + augmentation)")
    if fonts_b:
        log.info(f"Domain B: using {len(fonts_b)} fonts from {FONTS_B_DIR}")
    else:
        log.info("Domain B: no fonts found, using fallback (PIL default + augmentation)")

    splits = [
        ("train", TRAIN_SAMPLES_PER_CLASS),
        ("val", VAL_SAMPLES_PER_CLASS),
        ("test", TEST_SAMPLES_PER_CLASS),
    ]

    for domain in ["A", "B"]:
        for split, n_per_class in splits:
            seed = get_split_seed(domain, split)
            log.info(f"Generating {domain}_{split} ({n_per_class} samples/class, {len(CHARACTERS)} classes)...")
            generate_and_cache_dataset(domain, split, n_per_class, seed)
            path = get_cache_path(domain, split)
            log.info(f"  Cached to {path}")

    log.info("Dataset generation complete.")


if __name__ == "__main__":
    main()
