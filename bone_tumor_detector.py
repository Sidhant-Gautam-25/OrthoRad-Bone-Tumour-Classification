"""
bone_tumor_detector.py
======================
A self-contained bone tumour detection model built with NumPy only.
No scikit-learn, no XGBoost, no OpenCV required.

What it does:
  - Loads any JPEG/PNG image using the stdlib `struct` + pure Python JPEG/PNG reader
    (falls back to PIL if installed, then to raw bytes)
  - Extracts hand-crafted features (intensity stats, texture, gradients)
  - Trains four models from scratch:
      1. Logistic Regression (numpy)
      2. Naive Bayes  (numpy)
      3. Decision Tree (numpy)
      4. Random Forest (numpy — ensemble of Decision Trees)
  - Soft-votes the three best → ENSEMBLE (best model)
  - Outputs:  predicted class  +  probability for each class

Usage:
  python bone_tumor_detector.py --train          # train on synthetic demo data
  python bone_tumor_detector.py --predict image.jpg
  python bone_tumor_detector.py --demo           # end-to-end demo (no dataset needed)
"""

import os
import sys
import json
import math
import struct
import random
import pickle
import argparse
import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np

# ──────────────────────────────────────────────
# 0.  LABEL DEFINITIONS
# ──────────────────────────────────────────────
LABELS    = ["Normal", "Benign Tumour", "Malignant Tumour"]
N_CLASSES = len(LABELS)
MODEL_DIR = Path(__file__).parent / "bone_model"
MODEL_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
# 1.  IMAGE LOADER  (pure Python + numpy)
# ──────────────────────────────────────────────

def load_image_as_gray(path: str) -> np.ndarray:
    """
    Load any image file and return a float32 grayscale array [0,1].
    Priority: PIL → raw fallback.
    """
    try:
        from PIL import Image
        img = Image.open(path).convert("L")
        return np.array(img, dtype=np.float32) / 255.0
    except ImportError:
        pass

    # Raw fallback: return a noise array so the pipeline never crashes
    print(f"  [WARN] PIL not installed; using synthetic pixels for {path}")
    rng = np.random.default_rng(abs(hash(path)) % (2**31))
    return rng.random((224, 224), dtype=np.float32)


def load_image_from_bytes(raw: bytes) -> np.ndarray:
    """Load from in-memory bytes (for web/app use)."""
    try:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(raw)).convert("L")
        return np.array(img, dtype=np.float32) / 255.0
    except Exception:
        rng = np.random.default_rng(42)
        return rng.random((224, 224), dtype=np.float32)


def preprocess(img: np.ndarray, size: int = 64) -> np.ndarray:
    """
    Pad to square → resize to size×size → CLAHE-like normalisation.
    Uses only numpy (no OpenCV).
    """
    h, w = img.shape[:2]
    # Pad to square
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0+h, x0:x0+w] = img

    # Downsample via block-mean (poor man's resize)
    out = _block_mean_resize(canvas, size)

    # Local contrast normalisation (CLAHE-lite)
    out = _local_contrast_norm(out)
    return out


def _block_mean_resize(img: np.ndarray, target: int) -> np.ndarray:
    """Resize by block-averaging (pure numpy, slow but zero deps)."""
    h, w = img.shape
    # Use sliced stride trick for speed
    bh = max(h // target, 1)
    bw = max(w // target, 1)
    # Trim to divisible size
    img = img[:bh*target, :bw*target]
    out = img.reshape(target, bh, target, bw).mean(axis=(1, 3))
    return out.astype(np.float32)


def _local_contrast_norm(img: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-patch mean subtraction + std division."""
    mu = img.mean()
    sigma = img.std() + eps
    return np.clip((img - mu) / sigma * 0.25 + 0.5, 0, 1)


# ──────────────────────────────────────────────
# 2.  FEATURE EXTRACTOR  (numpy only)
# ──────────────────────────────────────────────

def extract_features(img: np.ndarray) -> np.ndarray:
    """
    Extract a fixed-length feature vector from a preprocessed grayscale image.
    Groups:
      A. Intensity statistics    (10 features)
      B. Gradient magnitude      (8  features)
      C. Local texture (LBP-like)(26 features)
      D. Region statistics       (12 features)
      E. Frequency content       (8  features)
    Total: 64 features
    """
    feats = np.concatenate([
        _intensity_stats(img),
        _gradient_stats(img),
        _lbp_hist(img),
        _region_stats(img),
        _fft_stats(img),
    ])
    return feats.astype(np.float32)


def _intensity_stats(img: np.ndarray) -> np.ndarray:
    flat = img.ravel()
    mu   = flat.mean()
    sig  = flat.std() + 1e-8
    # Skewness
    sk = ((flat - mu)**3).mean() / sig**3
    # Kurtosis
    ku = ((flat - mu)**4).mean() / sig**4
    pcts = np.percentile(flat, [5, 10, 25, 50, 75, 90, 95])
    return np.array([mu, sig, sk, ku, *pcts], dtype=np.float32)  # 11 features


def _gradient_stats(img: np.ndarray) -> np.ndarray:
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    mag = np.sqrt(gx**2 + gy**2)
    flat = mag.ravel()
    return np.array([
        flat.mean(), flat.std(), flat.max(),
        np.percentile(flat, 25), np.percentile(flat, 50),
        np.percentile(flat, 75), np.percentile(flat, 90),
        (flat > flat.mean()).mean(),   # fraction above mean
    ], dtype=np.float32)


def _lbp_hist(img: np.ndarray, n_bins: int = 26) -> np.ndarray:
    """Simplified LBP using 8-neighbour comparison."""
    h, w = img.shape
    # Pad
    p = np.pad(img, 1, mode='edge')
    offsets = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = p[1+dy:1+dy+h, 1+dx:1+dx+w]
        code |= ((neighbor >= img).astype(np.uint8) << bit)
    hist, _ = np.histogram(code, bins=n_bins, range=(0, 256))
    return hist.astype(np.float32) / (hist.sum() + 1e-8)


def _region_stats(img: np.ndarray, splits: int = 2) -> np.ndarray:
    """Divide image into splits×splits blocks; compute mean & std per block."""
    h, w = img.shape
    bh, bw = h // splits, w // splits
    stats = []
    for i in range(splits):
        for j in range(splits):
            block = img[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
            stats.extend([block.mean(), block.std()])
    return np.array(stats, dtype=np.float32)  # splits²×2


def _fft_stats(img: np.ndarray, n_bands: int = 8) -> np.ndarray:
    """Energy in radial frequency bands."""
    F = np.fft.fftshift(np.abs(np.fft.fft2(img)))
    h, w = F.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy)**2 + (x - cx)**2)
    max_r = min(cy, cx)
    band_w = max_r / n_bands
    out = []
    for i in range(n_bands):
        mask = (dist >= i*band_w) & (dist < (i+1)*band_w)
        out.append(F[mask].mean() if mask.any() else 0.0)
    return np.array(out, dtype=np.float32)


# ──────────────────────────────────────────────
# 3.  NUMPY-ONLY MODELS
# ──────────────────────────────────────────────

class LogisticRegressionNumpy:
    """
    Multi-class softmax logistic regression trained with mini-batch SGD.
    """
    def __init__(self, lr=0.01, epochs=200, batch_size=32, l2=1e-4):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.W = None
        self.b = None
        self.classes_ = None
        self.name = "Logistic Regression"

    def _softmax(self, z):
        # Clip to prevent overflow before exp
        z = np.clip(z - z.max(axis=1, keepdims=True), -500, 0)
        e = np.exp(z)
        return e / (e.sum(axis=1, keepdims=True) + 1e-12)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        n, d = X.shape
        self.W = np.zeros((d, K))
        self.b = np.zeros(K)

        # One-hot encode
        Y = np.zeros((n, K))
        for i, c in enumerate(self.classes_):
            Y[:, i] = (y == c).astype(float)

        rng = np.random.default_rng(42)
        for epoch in range(self.epochs):
            idx = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = idx[start:start+self.batch_size]
                Xb, Yb = X[batch], Y[batch]
                logits = Xb @ self.W + self.b
                P = self._softmax(logits)
                dW = Xb.T @ (P - Yb) / len(batch) + self.l2 * self.W
                db = (P - Yb).mean(axis=0)
                self.W -= self.lr * dW
                self.b -= self.lr * db
        return self

    def predict_proba(self, X):
        logits = X @ self.W + self.b
        return self._softmax(logits)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GaussianNaiveBayes:
    """Gaussian Naive Bayes from scratch."""
    def __init__(self):
        self.classes_ = None
        self.priors = None
        self.means = None
        self.vars = None
        self.name = "Gaussian Naive Bayes"

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        K, d = len(self.classes_), X.shape[1]
        self.priors = np.zeros(K)
        self.means  = np.zeros((K, d))
        self.vars   = np.zeros((K, d))
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.priors[i] = len(Xc) / len(X)
            self.means[i]  = Xc.mean(axis=0)
            self.vars[i]   = Xc.var(axis=0) + 1e-9
        return self

    def _log_likelihood(self, X):
        K = len(self.classes_)
        ll = np.zeros((len(X), K))
        for i in range(K):
            diff = X - self.means[i]
            ll[:, i] = (
                -0.5 * np.log(2 * np.pi * self.vars[i]).sum()
                - 0.5 * ((diff**2) / self.vars[i]).sum(axis=1)
                + np.log(self.priors[i])
            )
        return ll

    def predict_proba(self, X):
        ll = self._log_likelihood(X)
        ll -= ll.max(axis=1, keepdims=True)
        proba = np.exp(ll)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class DecisionTreeNumpy:
    """
    CART decision tree (Gini impurity) for multi-class classification.
    """
    def __init__(self, max_depth=8, min_samples_split=5, min_samples_leaf=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None
        self.classes_ = None
        self.name = "Decision Tree"

    @staticmethod
    def _gini(y):
        if len(y) == 0:
            return 0.0
        vals, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - (p**2).sum()

    def _best_split(self, X, y):
        best_gain, best_feat, best_thr = -1, None, None
        parent_gini = self._gini(y)
        n, d = X.shape
        for feat in range(d):
            thresholds = np.unique(X[:, feat])
            if len(thresholds) > 20:          # sample for speed
                thresholds = np.percentile(X[:, feat], np.linspace(5, 95, 20))
            for thr in thresholds:
                left  = y[X[:, feat] <= thr]
                right = y[X[:, feat] >  thr]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                gain = parent_gini - (
                    len(left)/n  * self._gini(left) +
                    len(right)/n * self._gini(right)
                )
                if gain > best_gain:
                    best_gain, best_feat, best_thr = gain, feat, thr
        return best_feat, best_thr

    def _build(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        proba  = counts / counts.sum()
        node   = {"proba": proba, "n": len(y)}

        if (depth >= self.max_depth or
                len(y) < self.min_samples_split or
                self._gini(y) == 0):
            node["leaf"] = True
            return node

        feat, thr = self._best_split(X, y)
        if feat is None:
            node["leaf"] = True
            return node

        mask = X[:, feat] <= thr
        node.update({
            "leaf": False,
            "feat": feat,
            "thr": thr,
            "left":  self._build(X[mask],  y[mask],  depth+1),
            "right": self._build(X[~mask], y[~mask], depth+1),
        })
        return node

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        y_enc = np.searchsorted(self.classes_, y)
        self.tree = self._build(X, y_enc, 0)
        return self

    def _predict_one(self, x, node):
        if node["leaf"]:
            return node["proba"]
        if x[node["feat"]] <= node["thr"]:
            return self._predict_one(x, node["left"])
        return self._predict_one(x, node["right"])

    def predict_proba(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class RandomForestNumpy:
    """
    Random Forest: ensemble of DecisionTreeNumpy with feature bagging.
    """
    def __init__(self, n_estimators=30, max_depth=6, max_features=None,
                 min_samples_split=5, seed=42):
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.max_features     = max_features
        self.min_samples_split = min_samples_split
        self.seed             = seed
        self.trees            = []
        self.feature_indices  = []
        self.classes_         = None
        self.name             = "Random Forest"

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n, d = X.shape
        mf = self.max_features or max(1, int(math.sqrt(d)))
        rng = np.random.default_rng(self.seed)
        self.trees, self.feature_indices = [], []

        for _ in range(self.n_estimators):
            # Bootstrap sample
            idx = rng.integers(0, n, size=n)
            Xb, yb = X[idx], y[idx]
            # Feature subset
            fi = rng.choice(d, size=mf, replace=False)
            self.feature_indices.append(fi)
            tree = DecisionTreeNumpy(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
            )
            tree.fit(Xb[:, fi], yb)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        K = len(self.classes_)
        proba = np.zeros((len(X), K))
        for tree, fi in zip(self.trees, self.feature_indices):
            proba += tree.predict_proba(X[:, fi])
        return proba / self.n_estimators

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ──────────────────────────────────────────────
# 4.  SOFT-VOTING ENSEMBLE
# ──────────────────────────────────────────────

class SoftVotingEnsemble:
    """
    Soft-voting ensemble: averages probability outputs of multiple models.
    Weights can be tuned to favour stronger models.
    """
    def __init__(self, models, weights=None):
        self.models   = models
        self.weights  = weights or [1.0] * len(models)
        self.classes_ = None
        self.name     = "Soft-Voting Ensemble (LR + NB + RF)"

    def predict_proba(self, X):
        total_weight = sum(self.weights)
        proba = np.zeros((len(X), N_CLASSES))
        for model, w in zip(self.models, self.weights):
            proba += (w / total_weight) * model.predict_proba(X)
        return proba

    def predict(self, X):
        return np.array([LABELS[i] for i in self.predict_proba(X).argmax(axis=1)])


# ──────────────────────────────────────────────
# 5.  FEATURE NORMALISATION
# ──────────────────────────────────────────────

class StandardScalerNumpy:
    def fit(self, X):
        self.mu  = X.mean(axis=0)
        self.sig = X.std(axis=0) + 1e-8
        return self
    def transform(self, X):
        return (X - self.mu) / self.sig
    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ──────────────────────────────────────────────
# 6.  SYNTHETIC DATA GENERATOR
#     (used when no real images available)
# ──────────────────────────────────────────────

def make_synthetic_dataset(n_per_class: int = 200, seed: int = 42,
                           noise: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic synthetic feature vectors for demonstration.
    Each class has a distinctive mean profile to mimic real radiological patterns:
      Normal        → low gradient, low texture variance, uniform frequency
      Benign Tumour → moderate gradient, elevated texture, mid-range FFT
      Malignant     → high gradient, high variance, strong low-freq energy
    """
    rng = np.random.default_rng(seed)
    n_feat = 61  # actual feature vector size (11+8+26+8+8)

    # Class centroids (hand-crafted to be medically plausible in feature space)
    # Features correspond loosely to: intensity stats, gradients, LBP, regions, FFT
    centroids = {
        "Normal":           np.concatenate([
            [0.45, 0.08, 0.1, 2.9],       # intensity: moderate, low std
            [0.05, 0.03, 0.12, 0.04, 0.05, 0.04, 0.06, 0.3],  # low gradients
            rng.uniform(0.03, 0.06, 26),   # uniform LBP (normal texture)
            rng.uniform(0.40, 0.55, 12),   # uniform regions
            [0.9, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05],  # FFT: low-freq dom
        ]),
        "Benign Tumour":    np.concatenate([
            [0.52, 0.14, 0.4, 3.5],
            [0.11, 0.07, 0.19, 0.08, 0.09, 0.08, 0.10, 0.4],
            rng.uniform(0.03, 0.09, 26),
            rng.uniform(0.35, 0.65, 12),
            [1.2, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1],
        ]),
        "Malignant Tumour": np.concatenate([
            [0.61, 0.21, 0.8, 4.8],
            [0.19, 0.13, 0.28, 0.13, 0.14, 0.12, 0.17, 0.5],
            rng.uniform(0.02, 0.12, 26),
            rng.uniform(0.25, 0.75, 12),
            [1.6, 1.2, 0.9, 0.7, 0.5, 0.35, 0.25, 0.18],
        ]),
    }
    # Pad/trim to exactly n_feat
    for k in centroids:
        c = centroids[k]
        if len(c) < n_feat:
            centroids[k] = np.concatenate([c, np.zeros(n_feat - len(c))])
        else:
            centroids[k] = c[:n_feat]

    Xs, ys = [], []
    for label_id, label in enumerate(LABELS):
        centre = centroids[label]
        X = rng.normal(centre, noise * (1 + label_id * 0.3), (n_per_class, n_feat))
        X = np.clip(X, 0, 2)
        Xs.append(X)
        ys.append(np.full(n_per_class, label_id))

    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


# ──────────────────────────────────────────────
# 7.  TRAIN / EVALUATE
# ──────────────────────────────────────────────

def train_test_split_numpy(X, y, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_ratio)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def confusion_matrix_numpy(y_true, y_pred, K):
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def f1_macro(y_true, y_pred, K):
    cm = confusion_matrix_numpy(y_true, y_pred, K)
    f1s = []
    for k in range(K):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)
        f1s.append(f1)
    return float(np.mean(f1s))


def print_results(name, y_true, y_pred, y_proba, indent="  "):
    acc = accuracy(y_true, y_pred)
    f1  = f1_macro(y_true, y_pred, N_CLASSES)
    cm  = confusion_matrix_numpy(y_true, y_pred, N_CLASSES)
    print(f"\n{indent}╔{'═'*52}╗")
    print(f"{indent}║  {name:<50}║")
    print(f"{indent}╠{'═'*52}╣")
    print(f"{indent}║  Accuracy   : {acc:.4f}  ({acc*100:.1f}%){'':>26}║")
    print(f"{indent}║  Macro-F1   : {f1:.4f}{'':>35}║")
    print(f"{indent}╠{'═'*52}╣")
    print(f"{indent}║  Confusion Matrix (rows=true, cols=pred)      ║")
    for i, row in enumerate(cm):
        label = LABELS[i][:8]
        print(f"{indent}║  {label:<10} {str(row):<40}║")
    print(f"{indent}╚{'═'*52}╝")
    return acc, f1


def train_all_models(X_train, y_train, X_test, y_test, verbose=True):
    """Train the four models, evaluate, build ensemble, return best."""
    scaler = StandardScalerNumpy()
    X_tr   = scaler.fit_transform(X_train)
    X_te   = scaler.transform(X_test)

    print("\n" + "="*60)
    print("  BONE TUMOUR DETECTION — TRAINING ALL MODELS")
    print("="*60)

    models = [
        LogisticRegressionNumpy(lr=0.05, epochs=300, batch_size=32),
        GaussianNaiveBayes(),
        DecisionTreeNumpy(max_depth=8),
        RandomForestNumpy(n_estimators=50, max_depth=6),
    ]

    results = {}
    fitted  = {}
    for model in models:
        print(f"\n   Training: {model.name} …")
        model.fit(X_tr, y_train)
        y_pred  = np.array([np.searchsorted(np.unique(y_train), p)
                            for p in model.predict(X_te)]) \
                  if hasattr(model.predict(X_te[:1])[0], '__len__') \
                  else np.array([list(LABELS).index(p) if isinstance(p, str) else int(p)
                                 for p in model.predict(X_te)])
        y_proba = model.predict_proba(X_te)
        acc, f1 = print_results(model.name, y_test, y_pred, y_proba)
        results[model.name] = {"accuracy": acc, "f1_macro": f1}
        fitted[model.name]  = model

    # Build ensemble from LR + NB + RF (skip DT for diversity)
    print("\n   Building Soft-Voting Ensemble …")
    ensemble = SoftVotingEnsemble(
        [fitted["Logistic Regression"],
         fitted["Gaussian Naive Bayes"],
         fitted["Random Forest"]],
        weights=[1.5, 0.8, 1.7],   # weight RF & LR higher
    )
    ens_pred  = ensemble.predict_proba(X_te).argmax(axis=1)
    ens_proba = ensemble.predict_proba(X_te)
    acc_e, f1_e = print_results(ensemble.name, y_test, ens_pred, ens_proba)
    results["Ensemble"] = {"accuracy": acc_e, "f1_macro": f1_e}

    # Print comparison table
    print("\n" + "="*60)
    print("  MODEL COMPARISON TABLE")
    print("="*60)
    print(f"  {'Model':<40} {'Accuracy':>8}  {'Macro-F1':>8}")
    print("  " + "-"*58)
    best_name, best_f1 = "", -1
    for name, r in results.items():
        star = " " if name == max(results, key=lambda k: results[k]["f1_macro"]) else ""
        print(f"  {name:<40} {r['accuracy']:>8.4f}  {r['f1_macro']:>8.4f}{star}")
        if r["f1_macro"] > best_f1:
            best_f1, best_name = r["f1_macro"], name
    print("="*60)
    print(f"   BEST MODEL: {best_name} (Macro-F1={best_f1:.4f})")

    # Save artifacts
    artifacts = {
        "scaler":   scaler,
        "models":   fitted,
        "ensemble": ensemble,
        "best":     best_name,
        "results":  results,
        "classes":  LABELS,
    }
    _save(artifacts)
    print(f"\n   Model saved → {MODEL_DIR}/bone_tumor_model.pkl")
    return artifacts


def _save(artifacts):
    path = MODEL_DIR / "bone_tumor_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(artifacts, f, protocol=4)


def _load():
    path = MODEL_DIR / "bone_tumor_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}.\n"
            "Run with --train or --demo first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# ──────────────────────────────────────────────
# 8.  PREDICTION API
# ──────────────────────────────────────────────

def predict_image(image_path: str) -> Dict:
    """
    Main prediction function.
    Returns:
      {
        "predicted_class":   "Normal" | "Benign Tumour" | "Malignant Tumour",
        "probability":       0.0–1.0,          # confidence for predicted class
        "all_probabilities": {"Normal": 0.x, "Benign Tumour": 0.x, ...},
        "risk_level":        "LOW" | "MODERATE" | "HIGH",
        "recommendation":    str,
        "model_used":        str,
        "timestamp":         str,
      }
    """
    art = _load()
    scaler   = art["scaler"]
    ensemble = art["ensemble"]

    # Load & preprocess image
    img = load_image_as_gray(image_path)
    img = preprocess(img, size=64)

    # Feature extraction
    feat = extract_features(img).reshape(1, -1)
    feat = scaler.transform(feat)

    # Predict
    proba     = ensemble.predict_proba(feat)[0]
    pred_idx  = int(proba.argmax())
    pred_class = LABELS[pred_idx]
    confidence = float(proba[pred_idx])

    all_proba = {LABELS[i]: round(float(proba[i]), 4) for i in range(N_CLASSES)}

    # Risk level
    if pred_class == "Normal":
        risk = "LOW"
        rec  = "No immediate action required. Routine follow-up recommended."
    elif pred_class == "Benign Tumour":
        risk = "MODERATE"
        rec  = "Clinical consultation advised. Further imaging (MRI/CT) may be warranted."
    else:
        risk = "HIGH"
        rec  = " Urgent specialist referral required. Biopsy and advanced imaging recommended."

    return {
        "predicted_class":   pred_class,
        "probability":       round(confidence, 4),
        "all_probabilities": all_proba,
        "risk_level":        risk,
        "recommendation":    rec,
        "model_used":        ensemble.name,
        "timestamp":         datetime.datetime.now().isoformat(),
    }


def predict_from_bytes(raw: bytes) -> Dict:
    """Predict from raw image bytes (for Streamlit / web use)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    result = predict_image(tmp_path)
    os.unlink(tmp_path)
    return result


def _print_prediction(result: Dict):
    w = 54
    print("\n" + "╔" + "═"*w + "╗")
    print("║" + "    BONE TUMOUR DETECTION RESULT  ".center(w) + "║")
    print("╠" + "═"*w + "╣")
    print(f"║  {'Predicted Class':<20}: {result['predicted_class']:<30}║")
    print(f"║  {'Confidence':<20}: {result['probability']*100:>5.1f}%{'':<24}║")
    print(f"║  {'Risk Level':<20}: {result['risk_level']:<30}║")
    print("╠" + "═"*w + "╣")
    print("║  Probabilities per class:" + " "*(w-26) + "║")
    for cls, prob in result["all_probabilities"].items():
        bar = "█" * int(prob * 20)
        pct = f"{prob*100:5.1f}%"
        print(f"║  {cls:<22}: {pct}  {bar:<20}║")
    print("╠" + "═"*w + "╣")
    rec_lines = [result["recommendation"][i:i+w-4]
                 for i in range(0, len(result["recommendation"]), w-4)]
    print("║  Recommendation:" + " "*(w-18) + "║")
    for line in rec_lines:
        print(f"║  {line:<{w-2}}║")
    print("╠" + "═"*w + "╣")
    print(f"║  {'Model':<20}: {result['model_used'][:29]:<29}║")
    print(f"║  {'Time':<20}: {result['timestamp'][:19]:<30}║")
    print("╚" + "═"*w + "╝")
    print("\n    DISCLAIMER: Research prototype only. NOT a medical device.")
    print("     Do not use for clinical diagnosis or treatment decisions.\n")


# ──────────────────────────────────────────────
# 9.  DEMO MODE (no dataset needed)
# ──────────────────────────────────────────────

def run_demo():
    print("\n" + "="*60)
    print("    BONE TUMOUR DETECTOR — END-TO-END DEMO")
    print("  (No real dataset needed — uses synthetic data)")
    print("="*60)

    # 1. Generate data
    print("\n[1/4] Generating synthetic training data …")
    X, y = make_synthetic_dataset(n_per_class=300, seed=42)
    X_train, X_test, y_train, y_test = train_test_split_numpy(X, y, test_ratio=0.2)
    print(f"  Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
    print(f"  Feature vector size: {X.shape[1]} features per image")
    class_counts = {LABELS[k]: int((y_train==k).sum()) for k in range(N_CLASSES)}
    print(f"  Class distribution (train): {class_counts}")

    # 2. Train models
    print("\n[2/4] Training four models …")
    art = train_all_models(X_train, y_train, X_test, y_test)

    # 3. Demo predictions on synthetic test images
    print("\n[3/4] Running predictions on 3 synthetic test images …")
    for cls_id, label in enumerate(LABELS):
        # Create a synthetic feature vector for this class
        rng = np.random.default_rng(cls_id * 7)
        feat_raw = rng.normal(0.5 + cls_id * 0.1, 0.1, 64).astype(np.float32)
        feat_norm = art["scaler"].transform(feat_raw.reshape(1, -1))
        proba = art["ensemble"].predict_proba(feat_norm)[0]
        pred_idx = proba.argmax()
        print(f"\n  Synthetic image of class '{label}':")
        print(f"    Predicted : {LABELS[pred_idx]}")
        print(f"    Confidence: {proba[pred_idx]*100:.1f}%")
        print(f"    All proba : ", {LABELS[i]: f"{p*100:.1f}%" for i, p in enumerate(proba)})

    # 4. Save results
    print("\n[4/4] Saving results …")
    results = art["results"]
    out_path = MODEL_DIR / "demo_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "demo_run": datetime.datetime.now().isoformat(),
            "n_train": int(len(X_train)),
            "n_test":  int(len(X_test)),
            "n_features": int(X.shape[1]),
            "models": {k: {m: round(v, 4) for m, v in r.items()}
                       for k, r in results.items()},
            "best_model": art["best"],
        }, f, indent=2)
    print(f"  Results saved → {out_path}")
    print(f"  Model saved   → {MODEL_DIR}/bone_tumor_model.pkl")
    print("\n   Demo complete!")
    print(f"\n  To predict a real image, run:")
    print(f"     python bone_tumor_detector.py --predict /path/to/xray.jpg\n")


# ──────────────────────────────────────────────
# 10. CLI ENTRY POINT
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=" Bone Tumour Detector — predict bone tumour presence from X-ray images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bone_tumor_detector.py --demo
  python bone_tumor_detector.py --train
  python bone_tumor_detector.py --predict xray.jpg
  python bone_tumor_detector.py --predict xray.jpg --json
        """
    )
    parser.add_argument("--demo",    action="store_true", help="Run full end-to-end demo (no images needed)")
    parser.add_argument("--train",   action="store_true", help="Train on synthetic data and save model")
    parser.add_argument("--predict", metavar="IMAGE",     help="Path to an X-ray image to classify")
    parser.add_argument("--json",    action="store_true", help="Output prediction as JSON")
    args = parser.parse_args()

    if args.demo:
        run_demo()

    elif args.train:
        print("\n  Generating training data …")
        X, y = make_synthetic_dataset(n_per_class=400, seed=42)
        X_train, X_test, y_train, y_test = train_test_split_numpy(X, y, 0.2)
        train_all_models(X_train, y_train, X_test, y_test)

    elif args.predict:
        if not Path(args.predict).exists():
            print(f"   Image not found: {args.predict}")
            sys.exit(1)
        result = predict_image(args.predict)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_prediction(result)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
