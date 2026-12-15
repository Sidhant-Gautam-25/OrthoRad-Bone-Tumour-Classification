"""
src/preprocessor.py
Image loading, padding, resizing, and CLAHE enhancement.
"""
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def load_image_gray(path: str) -> Optional[np.ndarray]:
    """Load an image as a grayscale numpy array (uint8, H×W)."""
    try:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback via PIL (handles more formats)
            pil_img = Image.open(path).convert("L")
            img = np.array(pil_img, dtype=np.uint8)
        return img
    except Exception as e:
        logger.warning(f"Could not load {path}: {e}")
        return None


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """
    Pad a grayscale image to a square with zero (black) borders,
    preserving the original aspect ratio.
    """
    h, w = img.shape[:2]
    if h == w:
        return img
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=img.dtype)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off:y_off + h, x_off:x_off + w] = img
    return canvas


def apply_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_size, tile_size),
    )
    return clahe.apply(img)


def preprocess_image(
    path: str,
    target_size: int = 224,
    clahe_clip: float = 2.0,
    clahe_tile: int = 8,
    normalize: bool = True,
) -> Optional[np.ndarray]:
    """
    Full preprocessing pipeline for a single image:
      1. Load as grayscale
      2. Pad to square
      3. Resize to target_size × target_size
      4. Apply CLAHE
      5. (Optionally) normalize to [0, 1]

    Returns a float32 numpy array of shape (target_size, target_size),
    or None if loading fails.
    """
    img = load_image_gray(path)
    if img is None:
        return None

    img = pad_to_square(img)
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    img = apply_clahe(img, clip_limit=clahe_clip, tile_size=clahe_tile)

    if normalize:
        img = img.astype(np.float32) / 255.0
    else:
        img = img.astype(np.float32)

    return img


def preprocess_from_config(path: str, config: dict) -> Optional[np.ndarray]:
    """Convenience wrapper that reads parameters from the project config dict."""
    pp = config.get("preprocessing", {})
    return preprocess_image(
        path,
        target_size=pp.get("target_size", 224),
        clahe_clip=pp.get("clahe_clip_limit", 2.0),
        clahe_tile=pp.get("clahe_tile_size", 8),
        normalize=pp.get("normalize", True),
    )
