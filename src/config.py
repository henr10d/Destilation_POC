"""
Central configuration for the OCR catastrophic forgetting POC.
All paths and hyperparameters are hardcoded here for simplicity.
"""

import os

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
FONTS_A_DIR = os.path.join(DATA_ROOT, "fonts_a")
FONTS_B_DIR = os.path.join(DATA_ROOT, "fonts_b")
GENERATED_DIR = os.path.join(DATA_ROOT, "generated")
OUTPUTS_ROOT = os.path.join(PROJECT_ROOT, "outputs")

# Output subdirs for each experiment
OUTPUT_BASE_A = os.path.join(OUTPUTS_ROOT, "base_A")
OUTPUT_NAIVE_FT = os.path.join(OUTPUTS_ROOT, "naive_ft_B")
OUTPUT_DISTILL_FT = os.path.join(OUTPUTS_ROOT, "distill_ft_B")

# -----------------------------------------------------------------------------
# Character classes (36: digits + uppercase Latin)
# -----------------------------------------------------------------------------
CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUM_CLASSES = len(CHARACTERS)

# -----------------------------------------------------------------------------
# Dataset generation
# -----------------------------------------------------------------------------
IMAGE_SIZE = 48
TRAIN_SAMPLES_PER_CLASS = 200
VAL_SAMPLES_PER_CLASS = 50
TEST_SAMPLES_PER_CLASS = 100
RANDOM_SEED = 42


def get_split_seed(domain: str, split: str) -> int:
    """Consistent seed per domain/split for reproducible dataset generation."""
    base = RANDOM_SEED
    if domain == "B":
        base += 100
    if split == "val":
        base += 1
    elif split == "test":
        base += 2
    return base

# Augmentation ranges (used in fallback mode when no fonts found)
# Domain A: very clean - model learns A-specific features (bigger gap when FT on B)
A_FONT_SIZE_RANGE = (30, 38)
A_BLUR_RANGE = (0, 0.2)
A_NOISE_STD = 0.005
A_ROTATION_RANGE = (-3, 3)
A_CONTRAST_RANGE = (0.98, 1.02)

# Domain B: clearly different style but still learnable
# Bigger domain gap = more forgetting when naive FT, distillation preserves via replay
B_FONT_SIZE_RANGE = (26, 42)
B_BLUR_RANGE = (0.3, 1.2)
B_NOISE_STD = 0.04
B_ROTATION_RANGE = (-18, 18)
B_CONTRAST_RANGE = (0.75, 1.25)
B_SLANT_DEGREES = 12
B_EROSION_DILATION = 0

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
MODEL_CHANNELS = [32, 64, 128, 256]
MODEL_FC_HIDDEN = 256

# -----------------------------------------------------------------------------
# Training - Base on A
# -----------------------------------------------------------------------------
BASE_EPOCHS = 15
BASE_BATCH_SIZE = 64
BASE_LR = 1e-3

# -----------------------------------------------------------------------------
# Fine-tuning - Naive (tuned for dramatic forgetting)
# -----------------------------------------------------------------------------
NAIVE_EPOCHS = 40
NAIVE_BATCH_SIZE = 64
NAIVE_LR = 1e-3  # Aggressive LR = full adaptation to B, severe forgetting of A

# -----------------------------------------------------------------------------
# Fine-tuning - Distillation (tuned for strong A preservation)
# -----------------------------------------------------------------------------
DISTILL_EPOCHS = 40
DISTILL_BATCH_SIZE = 64
DISTILL_LR = 3e-4  # Gentler than naive
DISTILL_TEMPERATURE = 4.0
# alpha: CE on B, beta: KD on replay A, gamma: CE on replay A
DISTILL_ALPHA = 0.4  # CE on B
DISTILL_BETA = 0.35  # KD on replay A - stronger preservation
DISTILL_GAMMA = 0.25  # CE on replay A - stronger preservation
REPLAY_BUFFER_FRACTION = 0.2  # 20% of A_train - more replay = better preservation
REPLAY_BATCH_SIZE = 48  # larger A batches per step

# Distillation mode: "replay" (default) or "direct"
# replay = B batch + replay A batch with CE+KD on A
# direct = only B batch with CE + KD from teacher on B
DISTILL_MODE = "replay"

# -----------------------------------------------------------------------------
# Device - use src.utils.get_device()
# -----------------------------------------------------------------------------
