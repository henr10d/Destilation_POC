"""
Utility functions for the OCR POC project.
"""

import os
import random
import logging
import numpy as np
import torch

from . import config


def get_device():
    """Get torch device (cuda if available, else cpu)."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logging(name: str = "ocr_poc", level=logging.INFO):
    """Configure logging for the project."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(name)


def set_seed(seed: int = None):
    """Set random seeds for reproducibility."""
    seed = seed or config.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def ensure_dir(path: str):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def char_to_idx(c: str) -> int:
    """Convert character to class index."""
    return config.CHARACTERS.index(c)


def idx_to_char(idx: int) -> str:
    """Convert class index to character."""
    return config.CHARACTERS[idx]
