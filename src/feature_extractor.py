"""
src/feature_extractor.py
Extracts hand-crafted image features: HOG, GLCM, LBP, Intensity Stats, FFT, Gabor.
"""
import logging
from typing import Dict, Optional

import numpy as np
from scipy import ndimage
from skimage import feature as sk_feature
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import gabor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual feature groups
# ---------------------------------------------------------------------------

def extract_hog(
    img: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple = (8, 8),
    cells_per_block: tuple = (2, 2),
) -> np.ndarray:
    """HOG (Histogram of Oriented Gradients) — captures shape and edges."""
    img_uint8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    hog_feats = sk_feature.hog(
        img_uint8,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return hog_feats.astype(np.float32)


def extract_glcm(
    img: np.ndarray,
    distances: list = None,
    angles: list = None,
) -> np.ndarray:
    """GLCM (Gray-Level Co-occurrence Matrix) — texture: contrast, correlation, energy, homogeneity."""
    if distances is None:
        distances = [1, 2, 3]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # Convert to uint8 [0–255] and quantize to 64 levels for GLCM
    img_uint8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    img_q = (img_uint8 // 4).astype(np.uint8)  # 256 -> 64 levels

    glcm = graycomatrix(img_q, distances=distances, angles=angles, levels=64, symmetric=True, normed=True)
    props = ["contrast", "correlation", "energy", "homogeneity"]
    feats = []
    for prop in props:
        feats.extend(graycoprops(glcm, prop).flatten().tolist())
    return np.array(feats, dtype=np.float32)


def extract_lbp(
    img: np.ndarray,
    radius: int = 3,
    n_points: int = 24,
    n_bins: int = 26,
) -> np.ndarray:
    """LBP (Local Binary Patterns) — local texture descriptor."""
    img_uint8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    lbp = local_binary_pattern(img_uint8, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float32)


def extract_intensity_stats(img: np.ndarray) -> np.ndarray:
    """Pixel intensity statistics — mean, std, skewness, kurtosis, percentiles."""
    from scipy.stats import skew, kurtosis
    flat = img.ravel().astype(np.float64)
    feats = [
        float(np.mean(flat)),
        float(np.std(flat)),
        float(skew(flat)),
        float(kurtosis(flat)),
        float(np.percentile(flat, 5)),
        float(np.percentile(flat, 25)),
        float(np.percentile(flat, 50)),
        float(np.percentile(flat, 75)),
        float(np.percentile(flat, 95)),
        float(np.max(flat) - np.min(flat)),  # range
    ]
    return np.array(feats, dtype=np.float32)


def extract_fft_bands(img: np.ndarray, n_bands: int = 5) -> np.ndarray:
    """FFT frequency-band energy — captures frequency content."""
    img_f = img.astype(np.float64) if img.max() <= 1.0 else img.astype(np.float64) / 255.0
    fft = np.fft.fft2(img_f)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    feats = []
    band_width = min(cy, cx) // n_bands
    for i in range(n_bands):
        r_inner = i * band_width
        r_outer = (i + 1) * band_width
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        mask = (dist >= r_inner) & (dist < r_outer)
        feats.append(float(magnitude[mask].mean()))
    return np.array(feats, dtype=np.float32)


def extract_gabor(
    img: np.ndarray,
    frequencies: list = None,
    thetas_deg: list = None,
) -> np.ndarray:
    """Gabor filter bank — multi-scale, multi-orientation texture."""
    if frequencies is None:
        frequencies = [0.1, 0.2, 0.4]
    if thetas_deg is None:
        thetas_deg = [0, 45, 90, 135]

    img_f = img.astype(np.float64) if img.max() <= 1.0 else img.astype(np.float64) / 255.0
    feats = []
    for freq in frequencies:
        for theta_deg in thetas_deg:
            theta = np.deg2rad(theta_deg)
            real, _ = gabor(img_f, frequency=freq, theta=theta)
            feats.append(float(np.mean(np.abs(real))))
            feats.append(float(np.std(real)))
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Combined feature vector
# ---------------------------------------------------------------------------

def extract_all_features(
    img: np.ndarray,
    config: dict = None,
) -> np.ndarray:
    """
    Extract all feature groups and concatenate into a single 1-D vector.
    Config keys under 'features' control which groups are enabled.
    """
    cfg = config.get("features", {}) if config else {}

    parts = []

    if cfg.get("hog", {}).get("enabled", True):
        hog_cfg = cfg.get("hog", {})
        parts.append(extract_hog(
            img,
            orientations=hog_cfg.get("orientations", 9),
            pixels_per_cell=tuple(hog_cfg.get("pixels_per_cell", [8, 8])),
            cells_per_block=tuple(hog_cfg.get("cells_per_block", [2, 2])),
        ))

    if cfg.get("glcm", {}).get("enabled", True):
        glcm_cfg = cfg.get("glcm", {})
        parts.append(extract_glcm(
            img,
            distances=glcm_cfg.get("distances", [1, 2, 3]),
            angles=[a for a in glcm_cfg.get("angles", [0, 0.785, 1.571, 2.356])],
        ))

    if cfg.get("lbp", {}).get("enabled", True):
        lbp_cfg = cfg.get("lbp", {})
        parts.append(extract_lbp(
            img,
            radius=lbp_cfg.get("radius", 3),
            n_points=lbp_cfg.get("n_points", 24),
        ))

    if cfg.get("intensity_stats", {}).get("enabled", True):
        parts.append(extract_intensity_stats(img))

    if cfg.get("fft_bands", {}).get("enabled", True):
        fft_cfg = cfg.get("fft_bands", {})
        parts.append(extract_fft_bands(img, n_bands=fft_cfg.get("n_bands", 5)))

    if cfg.get("gabor", {}).get("enabled", True):
        gabor_cfg = cfg.get("gabor", {})
        parts.append(extract_gabor(
            img,
            frequencies=gabor_cfg.get("frequencies", [0.1, 0.2, 0.4]),
            thetas_deg=gabor_cfg.get("thetas", [0, 45, 90, 135]),
        ))

    return np.concatenate(parts).astype(np.float32)


def extract_features_batch(
    image_paths: list,
    config: dict,
    preprocessor_fn=None,
    verbose: bool = True,
) -> tuple:
    """
    Extract features for a list of image paths.
    Returns (feature_matrix, valid_indices) where valid_indices tracks
    which paths succeeded (some images may fail preprocessing).
    """
    from tqdm import tqdm
    from src.preprocessor import preprocess_from_config

    if preprocessor_fn is None:
        preprocessor_fn = lambda p: preprocess_from_config(p, config)

    features = []
    valid_indices = []

    iterator = tqdm(enumerate(image_paths), total=len(image_paths), desc="Extracting features") if verbose else enumerate(image_paths)
    for i, path in iterator:
        img = preprocessor_fn(path)
        if img is None:
            continue
        try:
            feat = extract_all_features(img, config)
            features.append(feat)
            valid_indices.append(i)
        except Exception as e:
            logger.warning(f"Feature extraction failed for {path}: {e}")

    if not features:
        raise RuntimeError("No features could be extracted. Check image paths and config.")

    return np.vstack(features), valid_indices
