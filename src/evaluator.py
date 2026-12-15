"""
src/evaluator.py
Comprehensive evaluation: held-out test metrics, bootstrap CIs, confusion matrix,
ROC curves, per-class analysis, and comparison table.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)
LABEL_NAMES = ["normal", "benign", "malignant"]


# ---------------------------------------------------------------------------
# Bootstrap CI helper
# ---------------------------------------------------------------------------

def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute a metric and its bootstrap confidence interval.
    Returns (point_estimate, lower_bound, upper_bound).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            score = metric_fn(y_true[idx], y_pred[idx])
            boot_scores.append(score)
        except Exception:
            continue

    point = metric_fn(y_true, y_pred)
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_scores, alpha * 100))
    upper = float(np.percentile(boot_scores, (1 - alpha) * 100))
    return float(point), lower, upper


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test_enc: np.ndarray,
    label_encoder,
    model_name: str = "model",
    output_dir: str = "outputs",
    n_bootstrap: int = 1000,
) -> Dict:
    """Full evaluation of a single model on the held-out test set."""
    output_dir = Path(output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    y_proba = None
    try:
        y_proba = model.predict_proba(X_test)
    except AttributeError:
        pass

    # Core metrics with bootstrap CIs
    acc, acc_lo, acc_hi = bootstrap_metric(y_test_enc, y_pred, accuracy_score, n_bootstrap)
    bal_acc, bal_lo, bal_hi = bootstrap_metric(
        y_test_enc, y_pred,
        lambda a, b: balanced_accuracy_score(a, b),
        n_bootstrap,
    )
    f1, f1_lo, f1_hi = bootstrap_metric(
        y_test_enc, y_pred,
        lambda a, b: f1_score(a, b, average="macro", zero_division=0),
        n_bootstrap,
    )

    # Malignant recall (class index 2)
    mal_cls = list(label_encoder.classes_).index("malignant") if "malignant" in label_encoder.classes_ else 2
    def mal_recall(yt, yp):
        mask = yt == mal_cls
        if mask.sum() == 0:
            return float("nan")
        return float((yp[mask] == mal_cls).sum() / mask.sum())

    mal_rec, mal_lo, mal_hi = bootstrap_metric(y_test_enc, y_pred, mal_recall, n_bootstrap)

    # ROC-AUC
    roc_auc = None
    if y_proba is not None:
        try:
            y_bin = label_binarize(y_test_enc, classes=np.unique(y_test_enc))
            roc_auc = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
        except Exception:
            pass

    results = {
        "model": model_name,
        "n_test": int(len(y_test_enc)),
        "accuracy": acc,
        "accuracy_ci": [acc_lo, acc_hi],
        "balanced_accuracy": bal_acc,
        "balanced_accuracy_ci": [bal_lo, bal_hi],
        "macro_f1": f1,
        "macro_f1_ci": [f1_lo, f1_hi],
        "malignant_recall": mal_rec,
        "malignant_recall_ci": [mal_lo, mal_hi],
        "roc_auc_ovr": roc_auc,
        "classification_report": classification_report(
            y_test_enc, y_pred, target_names=label_encoder.classes_, output_dict=True
        ),
    }

    logger.info(f"\n--- {model_name} Test Results ---")
    logger.info(f"  Accuracy   : {acc:.3f} (95% CI {acc_lo:.3f}–{acc_hi:.3f})")
    logger.info(f"  Macro-F1   : {f1:.3f} (95% CI {f1_lo:.3f}–{f1_hi:.3f})")
    logger.info(f"  Bal-Acc    : {bal_acc:.3f} (95% CI {bal_lo:.3f}–{bal_hi:.3f})")
    logger.info(f"  Mal-Recall : {mal_rec:.3f} (95% CI {mal_lo:.3f}–{mal_hi:.3f})")
    if roc_auc:
        logger.info(f"  ROC-AUC    : {roc_auc:.3f}")

    # Confusion matrix plot
    _plot_confusion_matrix(y_test_enc, y_pred, label_encoder, model_name, output_dir)

    # ROC curve plot
    if y_proba is not None:
        _plot_roc_curves(y_test_enc, y_proba, label_encoder, model_name, output_dir)

    return results


def _plot_confusion_matrix(y_true, y_pred, label_encoder, model_name, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    path = output_dir / "figures" / f"cm_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"  Confusion matrix → {path}")


def _plot_roc_curves(y_true, y_proba, label_encoder, model_name, output_dir):
    from sklearn.metrics import roc_curve, auc
    classes = label_encoder.classes_
    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "darkorange", "green"]
    for i, (cls, col) in enumerate(zip(classes, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{cls} (AUC={auc_val:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {model_name}")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "figures" / f"roc_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"  ROC curves → {path}")


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(all_results: List[Dict], output_dir: str = "outputs") -> pd.DataFrame:
    """Build and save a comparison DataFrame from list of evaluate_model results."""
    rows = []
    for r in all_results:
        rows.append({
            "Model": r["model"],
            "Accuracy": f"{r['accuracy']:.3f}",
            "Macro-F1": f"{r['macro_f1']:.3f}",
            "Bal-Acc": f"{r['balanced_accuracy']:.3f}",
            "Mal-Recall": f"{r['malignant_recall']:.3f}",
            "ROC-AUC": f"{r['roc_auc_ovr']:.3f}" if r["roc_auc_ovr"] else "N/A",
        })
    df = pd.DataFrame(rows)
    out = Path(output_dir) / "tables" / "model_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # Pretty print
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON — HELD-OUT TEST SET")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70 + "\n")
    return df
