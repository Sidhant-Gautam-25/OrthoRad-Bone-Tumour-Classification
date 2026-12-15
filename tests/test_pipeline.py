"""
tests/test_pipeline.py
Unit tests for the core pipeline components.
"""
import numpy as np
import pytest


# ── Preprocessor tests ────────────────────────────────────────────────────

def test_pad_to_square_already_square():
    from src.preprocessor import pad_to_square
    img = np.ones((100, 100), dtype=np.uint8)
    out = pad_to_square(img)
    assert out.shape == (100, 100)


def test_pad_to_square_portrait():
    from src.preprocessor import pad_to_square
    img = np.ones((200, 100), dtype=np.uint8)
    out = pad_to_square(img)
    assert out.shape == (200, 200)


def test_pad_to_square_landscape():
    from src.preprocessor import pad_to_square
    img = np.ones((100, 300), dtype=np.uint8)
    out = pad_to_square(img)
    assert out.shape == (300, 300)


def test_apply_clahe_range():
    from src.preprocessor import apply_clahe
    img = (np.random.rand(64, 64) * 255).astype(np.uint8)
    out = apply_clahe(img)
    assert out.dtype == np.uint8
    assert out.min() >= 0
    assert out.max() <= 255


# ── Feature extractor tests ───────────────────────────────────────────────

def _make_img(size=224, normalized=True):
    """Create a synthetic grayscale image."""
    img = np.random.rand(size, size).astype(np.float32)
    if not normalized:
        img = (img * 255).astype(np.uint8)
    return img


def test_hog_output_shape():
    from src.feature_extractor import extract_hog
    img = _make_img()
    feats = extract_hog(img)
    assert feats.ndim == 1
    assert len(feats) > 0


def test_glcm_output():
    from src.feature_extractor import extract_glcm
    img = _make_img()
    feats = extract_glcm(img)
    assert feats.ndim == 1
    assert len(feats) > 0
    assert not np.any(np.isnan(feats))


def test_lbp_sums_to_one():
    from src.feature_extractor import extract_lbp
    img = _make_img()
    feats = extract_lbp(img)
    assert abs(feats.sum() - 1.0) < 0.01  # normalized histogram


def test_intensity_stats_count():
    from src.feature_extractor import extract_intensity_stats
    img = _make_img()
    feats = extract_intensity_stats(img)
    assert len(feats) == 10


def test_fft_bands_count():
    from src.feature_extractor import extract_fft_bands
    img = _make_img()
    feats = extract_fft_bands(img, n_bands=5)
    assert len(feats) == 5


def test_gabor_count():
    from src.feature_extractor import extract_gabor
    img = _make_img()
    feats = extract_gabor(img, frequencies=[0.1, 0.2], thetas_deg=[0, 90])
    # 2 frequencies × 2 angles × 2 (mean + std) = 8
    assert len(feats) == 8


def test_extract_all_features_no_nan():
    from src.feature_extractor import extract_all_features
    img = _make_img()
    feats = extract_all_features(img)
    assert feats.ndim == 1
    assert not np.any(np.isnan(feats))
    assert not np.any(np.isinf(feats))


# ── Data loader tests ─────────────────────────────────────────────────────

def test_split_manifest_proportions(tmp_path):
    """Splitting should produce ~80% train and ~20% test."""
    import pandas as pd
    from src.data_loader import split_manifest

    n = 200
    df = pd.DataFrame({
        "image_path": [str(tmp_path / f"img_{i}.jpg") for i in range(n)],
        "label": (["normal"] * 80 + ["benign"] * 80 + ["malignant"] * 40),
        "label_id": ([0] * 80 + [1] * 80 + [2] * 40),
    })
    result = split_manifest(df, test_size=0.2, seed=42)
    train = result[result["split"] == "train"]
    test = result[result["split"] == "test"]
    assert abs(len(train) / n - 0.8) < 0.05
    assert abs(len(test) / n - 0.2) < 0.05


# ── Patient DB tests ──────────────────────────────────────────────────────

def test_patient_crud(tmp_path):
    """Create, retrieve, update, and delete a patient."""
    from app.patient_db import PatientDatabase
    db = PatientDatabase(db_path=str(tmp_path / "test.db"))

    pid = db.create_patient({"full_name": "Test Patient", "age": 35, "sex": "Male"})
    assert pid is not None

    p = db.get_patient(pid)
    assert p["full_name"] == "Test Patient"
    assert p["age"] == 35

    db.update_patient(pid, {"age": 36})
    p2 = db.get_patient(pid)
    assert p2["age"] == 36

    ok = db.delete_patient(pid)
    assert ok
    assert db.get_patient(pid) is None


def test_scan_save_and_retrieve(tmp_path):
    """Save a scan and retrieve it for the patient."""
    from app.patient_db import PatientDatabase
    db = PatientDatabase(db_path=str(tmp_path / "test_scan.db"))

    pid = db.create_patient({"full_name": "Scan Tester"})
    scan_data = {
        "predicted_class": "benign",
        "confidence_normal": 0.1,
        "confidence_benign": 0.7,
        "confidence_malignant": 0.2,
        "model_used": "VotingClassifier",
        "processing_time_ms": 250.0,
        "doctor_notes": "Follow-up in 3 months",
        "raw_scores": {"normal": 0.1, "benign": 0.7, "malignant": 0.2},
    }
    rid = db.save_scan(pid, scan_data)
    assert rid is not None

    scans = db.get_scans_for_patient(pid)
    assert len(scans) == 1
    assert scans[0]["predicted_class"] == "benign"
    assert scans[0]["doctor_notes"] == "Follow-up in 3 months"
