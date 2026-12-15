"""
app/predictor.py
Loads the trained model and runs inference on a single uploaded image.
"""
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import yaml

logger = logging.getLogger(__name__)

_MODEL_CACHE = {}


def load_artifacts(
    model_path: str = "models/ensemble_model.joblib",
    encoder_path: str = "models/label_encoder.joblib",
    config_path: str = "config.yaml",
) -> Tuple[Optional[object], Optional[object], Optional[dict]]:
    """Load model, label encoder, and config. Cached after first load."""
    global _MODEL_CACHE

    if "model" not in _MODEL_CACHE:
        try:
            _MODEL_CACHE["model"] = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Could not load model: {e}")
            _MODEL_CACHE["model"] = None

    if "encoder" not in _MODEL_CACHE:
        try:
            _MODEL_CACHE["encoder"] = joblib.load(encoder_path)
        except Exception as e:
            logger.error(f"Could not load label encoder: {e}")
            _MODEL_CACHE["encoder"] = None

    if "config" not in _MODEL_CACHE:
        try:
            with open(config_path) as f:
                _MODEL_CACHE["config"] = yaml.safe_load(f)
        except Exception:
            _MODEL_CACHE["config"] = {}

    return _MODEL_CACHE.get("model"), _MODEL_CACHE.get("encoder"), _MODEL_CACHE.get("config")


def predict_image(
    image_bytes: bytes,
    model_path: str = "models/ensemble_model.joblib",
    encoder_path: str = "models/label_encoder.joblib",
    config_path: str = "config.yaml",
) -> Optional[Dict]:
    """
    Run the full preprocessing + feature extraction + prediction pipeline
    on raw image bytes from a file upload.

    Returns a dict with:
      predicted_class, confidence_normal, confidence_benign, confidence_malignant,
      processing_time_ms, model_used
    Or None if prediction fails.
    """
    model, encoder, config = load_artifacts(model_path, encoder_path, config_path)
    if model is None or encoder is None:
        return None

    start = time.perf_counter()

    # Decode bytes to numpy array
    try:
        import cv2
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback via PIL
            from PIL import Image
            import io
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("L")
            img_gray = np.array(pil_img, dtype=np.uint8)
        else:
            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    except Exception as e:
        logger.error(f"Image decode failed: {e}")
        return None

    # Preprocess
    try:
        from src.preprocessor import pad_to_square, apply_clahe
        pp = config.get("preprocessing", {})
        target = pp.get("target_size", 224)
        clip = pp.get("clahe_clip_limit", 2.0)
        tile = pp.get("clahe_tile_size", 8)

        img = pad_to_square(img_gray)
        img = cv2.resize(img, (target, target), interpolation=cv2.INTER_AREA)
        img = apply_clahe(img, clip_limit=clip, tile_size=tile)
        img = img.astype(np.float32) / 255.0
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return None

    # Feature extraction
    try:
        from src.feature_extractor import extract_all_features
        features = extract_all_features(img, config).reshape(1, -1)
    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        return None

    # Prediction
    try:
        proba = model.predict_proba(features)[0]
        pred_idx = int(np.argmax(proba))
        pred_class = encoder.inverse_transform([pred_idx])[0]

        # Map class names to confidence scores
        classes = list(encoder.classes_)
        confidences = {cls: float(proba[i]) for i, cls in enumerate(classes)}

        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "predicted_class": pred_class,
            "confidence_normal": confidences.get("normal", 0.0),
            "confidence_benign": confidences.get("benign", 0.0),
            "confidence_malignant": confidences.get("malignant", 0.0),
            "all_confidences": confidences,
            "processing_time_ms": round(elapsed_ms, 1),
            "model_used": type(model).__name__,
        }
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return None


def artifacts_available(
    model_path: str = "models/ensemble_model.joblib",
    encoder_path: str = "models/label_encoder.joblib",
) -> bool:
    """Check if required model artifacts exist on disk."""
    return Path(model_path).exists() and Path(encoder_path).exists()
