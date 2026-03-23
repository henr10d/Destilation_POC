"""
PyTorch Dataset classes for OCR character images.
Designed to be swappable: synthetic data now, real OCR crops later.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset

from . import config
from . import synth_data
from .utils import ensure_dir


def _get_seed(domain: str, split: str) -> int:
    return config.get_split_seed(domain, split)


def get_cache_path(domain: str, split: str) -> str:
    """Path to cached numpy arrays for a domain/split."""
    return os.path.join(
        config.GENERATED_DIR,
        f"{domain}_{split}.npz",
    )


def get_metadata_path(domain: str, split: str) -> str:
    """Path to metadata JSON for a domain/split."""
    return os.path.join(
        config.GENERATED_DIR,
        f"{domain}_{split}_meta.json",
    )


def generate_and_cache_dataset(domain: str, split: str, samples_per_class: int, seed: int = None):
    """
    Generate dataset and cache to disk.
    Returns path to cached .npz file.
    """
    ensure_dir(config.GENERATED_DIR)
    cache_path = get_cache_path(domain, split)
    meta_path = get_metadata_path(domain, split)

    if os.path.exists(cache_path):
        return cache_path

    actual_seed = seed if seed is not None else _get_seed(domain, split)
    images, labels, metadata = synth_data.generate_dataset_split(
        domain=domain,
        split=split,
        samples_per_class=samples_per_class,
        seed=actual_seed,
    )
    np.savez_compressed(cache_path, images=images, labels=labels)
    # Save simplified metadata (JSON-serializable)
    meta_serializable = [
        {k: v for k, v in m.items() if isinstance(v, (str, int, float, bool))}
        for m in metadata
    ]
    with open(meta_path, "w") as f:
        json.dump(meta_serializable, f, indent=0)

    return cache_path


def load_cached_dataset(domain: str, split: str) -> tuple:
    """Load cached dataset from disk. Returns (images, labels)."""
    cache_path = get_cache_path(domain, split)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cache not found: {cache_path}. Run generate_dataset.py first.")
    data = np.load(cache_path)
    return data["images"], data["labels"]


class OCRDataset(Dataset):
    """
    Simple (image, label) dataset for OCR character classification.
    Expects grayscale images of shape (H, W).
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        """
        Args:
            images: (N, H, W) uint8
            labels: (N,) int64
            transform: optional callable (e.g., ToTensor, Normalize)
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def build_dataset(domain: str, split: str, samples_per_class: int, seed: int = None, transform=None) -> OCRDataset:
    """
    Build or load dataset for a domain/split.
    Generates and caches if not present.
    """
    cache_path = get_cache_path(domain, split)
    actual_seed = seed if seed is not None else _get_seed(domain, split)
    if not os.path.exists(cache_path):
        generate_and_cache_dataset(domain, split, samples_per_class, actual_seed)

    images, labels = load_cached_dataset(domain, split)
    return OCRDataset(images, labels, transform=transform)


def build_replay_buffer(domain: str, fraction: float, seed: int, transform=None) -> OCRDataset:
    """
    Build a replay buffer from domain A train set.
    Uses a subset of configurable size.
    """
    cache_path = get_cache_path(domain, "train")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cache not found: {cache_path}. Run generate_dataset.py first.")

    images, labels = load_cached_dataset(domain, "train")
    n = len(images)
    n_replay = max(1, int(n * fraction))
    rng = np.random.RandomState(seed)
    indices = rng.choice(n, size=min(n_replay, n), replace=False)
    images = images[indices]
    labels = labels[indices]
    return OCRDataset(images, labels, transform=transform)
