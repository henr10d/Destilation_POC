"""
Synthetic OCR-like character image generation.
Supports two modes:
1. Font mode: render glyphs using TrueType fonts from configurable folders
2. Fallback mode: use PIL default font + different augmentation pipelines for domain shift
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

from . import config


def _get_fonts_from_dir(font_dir: str):
    """Collect .ttf and .otf font paths from a directory."""
    if not os.path.isdir(font_dir):
        return []
    fonts = []
    for f in os.listdir(font_dir):
        if f.lower().endswith((".ttf", ".otf")):
            fonts.append(os.path.join(font_dir, f))
    return fonts


def _load_font(path: str, size: int):
    """Load a font at given size. Returns None on failure."""
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return None


def _render_char_default(char: str, size: int) -> Image.Image:
    """Render character using PIL default font (fallback when no TTF available)."""
    img = Image.new("L", (size * 2, size * 2), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    # Default font is tiny; we draw at multiple scales for visibility
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w == 0:
        w, h = 8, 8
    x = (size * 2 - w) // 2
    y = (size * 2 - h) // 2
    draw.text((x, y), char, fill=0, font=font)
    return img


def _apply_augmentation_domain_a(img: np.ndarray) -> np.ndarray:
    """Lighter augmentation for domain A (fallback mode)."""
    img = Image.fromarray(img)
    # Slight blur
    blur = random.uniform(*config.A_BLUR_RANGE)
    if blur > 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    # Noise
    arr = np.array(img, dtype=np.float32)
    noise = np.random.randn(*arr.shape) * config.A_NOISE_STD * 255
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    # Contrast
    img = Image.fromarray(arr)
    enh = ImageEnhance.Contrast(img)
    img = enh.enhance(random.uniform(*config.A_CONTRAST_RANGE))
    return np.array(img)


def _apply_augmentation_domain_b(img: np.ndarray) -> np.ndarray:
    """Stronger, different augmentation for domain B (fallback mode)."""
    img = Image.fromarray(img)
    # Stronger blur
    blur = random.uniform(*config.B_BLUR_RANGE)
    if blur > 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    # More noise
    arr = np.array(img, dtype=np.float32)
    noise = np.random.randn(*arr.shape) * config.B_NOISE_STD * 255
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    # Contrast
    img = Image.fromarray(arr)
    enh = ImageEnhance.Contrast(img)
    img = enh.enhance(random.uniform(*config.B_CONTRAST_RANGE))
    # Erosion/dilation simulation via threshold + morph-like ops
    arr = np.array(img)
    thresh = 128
    binary = (arr < thresh).astype(np.uint8) * 255
    if config.B_EROSION_DILATION > 0:
        from PIL import ImageFilter as IF
        # Simulate with min/max filter
        pil_bin = Image.fromarray(binary)
        pil_bin = pil_bin.filter(IF.MinFilter(config.B_EROSION_DILATION * 2 + 1))
        pil_bin = pil_bin.filter(IF.MaxFilter(config.B_EROSION_DILATION * 2 + 1))
        binary = np.array(pil_bin)
    # Blend back
    arr = np.where(arr < thresh, binary, arr)
    return arr.astype(np.uint8)


def _render_with_font(char: str, font_path: str, font_size: int, canvas_size: int) -> np.ndarray:
    """Render a single character centered on a grayscale canvas using a TTF font."""
    font = _load_font(font_path, font_size)
    if font is None:
        return None
    img = Image.new("L", (canvas_size * 2, canvas_size * 2), 255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), char, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (canvas_size * 2 - w) // 2
    y = (canvas_size * 2 - h) // 2
    draw.text((x, y), char, fill=0, font=font)
    # Crop to canvas and resize
    img = img.crop((0, 0, canvas_size * 2, canvas_size * 2))
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    img = img.resize((canvas_size, canvas_size), resample)
    return np.array(img)


def _render_fallback(char: str, domain: str, canvas_size: int) -> np.ndarray:
    """Render using default font + domain-specific augmentation."""
    if domain == "A":
        font_size = random.randint(*config.A_FONT_SIZE_RANGE)
    else:
        font_size = random.randint(*config.B_FONT_SIZE_RANGE)
    img = _render_char_default(char, font_size)
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    img = img.resize((canvas_size, canvas_size), resample)
    arr = np.array(img)
    if domain == "A":
        arr = _apply_augmentation_domain_a(arr)
    else:
        arr = _apply_augmentation_domain_b(arr)
    return arr


def generate_sample(
    char: str,
    domain: str,
    fonts: list,
    canvas_size: int,
    use_fonts: bool,
    rotation: float = 0,
    offset_x: float = 0,
    offset_y: float = 0,
) -> np.ndarray:
    """
    Generate a single character image.
    Returns grayscale numpy array of shape (canvas_size, canvas_size).
    """
    if use_fonts and fonts:
        font_path = random.choice(fonts)
        if domain == "A":
            font_size = random.randint(*config.A_FONT_SIZE_RANGE)
        else:
            font_size = random.randint(*config.B_FONT_SIZE_RANGE)
        arr = _render_with_font(char, font_path, font_size, canvas_size)
        if arr is None:
            arr = _render_fallback(char, domain, canvas_size)
    else:
        arr = _render_fallback(char, domain, canvas_size)

    # Apply common augmentations
    img = Image.fromarray(arr)
    # Rotation
    if rotation != 0:
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        try:
            img = img.rotate(rotation, resample=resample, fill=255)
        except TypeError:
            img = img.rotate(rotation, resample=resample, fillcolor=255)
    # Offset via random crop/pad
    if offset_x != 0 or offset_y != 0:
        arr = np.array(img)
        h, w = arr.shape
        pad_x = max(0, int(abs(offset_x)))
        pad_y = max(0, int(abs(offset_y)))
        if pad_x > 0 or pad_y > 0:
            padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=255)
            sx = pad_x + int(offset_x)
            sy = pad_y + int(offset_y)
            sx = max(0, min(sx, padded.shape[1] - canvas_size))
            sy = max(0, min(sy, padded.shape[0] - canvas_size))
            arr = padded[sy : sy + canvas_size, sx : sx + canvas_size]
        img = Image.fromarray(arr)
    else:
        arr = np.array(img)

    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    if arr.shape[0] != canvas_size or arr.shape[1] != canvas_size:
        img = Image.fromarray(arr)
        img = img.resize((canvas_size, canvas_size), resample)
        arr = np.array(img)

    return arr


def generate_dataset_split(
    domain: str,
    split: str,
    samples_per_class: int,
    seed: int,
) -> tuple:
    """
    Generate a dataset split (train/val/test) for a domain.
    Returns (images, labels, metadata_list)
    - images: np.ndarray (N, H, W) uint8
    - labels: np.ndarray (N,) int32
    - metadata: list of dicts with domain, split, char, font_info, etc.
    """
    fonts_a = _get_fonts_from_dir(config.FONTS_A_DIR)
    fonts_b = _get_fonts_from_dir(config.FONTS_B_DIR)
    use_fonts = (domain == "A" and fonts_a) or (domain == "B" and fonts_b)
    fonts = fonts_a if domain == "A" else fonts_b

    rng = random.Random(seed)
    images = []
    labels = []
    metadata = []

    for cls_idx, char in enumerate(config.CHARACTERS):
        for i in range(samples_per_class):
            rot_range = config.A_ROTATION_RANGE if domain == "A" else config.B_ROTATION_RANGE
            rotation = rng.uniform(rot_range[0], rot_range[1])
            offset_x = rng.uniform(-2, 2)
            offset_y = rng.uniform(-2, 2)
            arr = generate_sample(
                char=char,
                domain=domain,
                fonts=fonts,
                canvas_size=config.IMAGE_SIZE,
                use_fonts=use_fonts,
                rotation=rotation,
                offset_x=offset_x,
                offset_y=offset_y,
            )
            images.append(arr)
            labels.append(cls_idx)
            metadata.append({
                "domain": domain,
                "split": split,
                "char": char,
                "class_idx": cls_idx,
                "use_fonts": use_fonts,
            })

    images = np.stack(images, axis=0)
    labels = np.array(labels, dtype=np.int64)
    return images, labels, metadata
