
"""
Leave-One-Centre-Out evaluation for the Bone Tumour ML project.

For each fold:
- Train on the original training samples from two centres.
- Keep validation samples from those two centres separate.
- Test only on the held-out centre's original test samples.

All outputs are saved separately under outputs/leave_one_centre_out/.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from src.model_trainer import build_pipeline, get_base_models


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("outputs/leave_one_centre_out")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path("outputs")

FOLDS = [
    {"train_centres": [1, 2], "held_out": 3},
    {"train_centres": [1, 3], "held_out": 2},
    {"train_centres": [2, 3], "held_out": 1},
]


# ---------------------------------------------------------
# Load configuration and saved data
# ---------------------------------------------------------

logger.info("Loading configuration and saved feature arrays...")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

manifest = pd.read_csv(DATA_DIR / "manifest.csv")
dataset = pd.read_csv("data/BTXRD/dataset.csv")

manifest["image_id"] = manifest["image_path"].apply(
    lambda p: str(p).replace("\\", "/").split("/")[-1]
)

manifest = manifest.merge(
    dataset[["image_id", "center"]],
    on="image_id",
    how="left",
    validate="one_to_one",
)

if manifest["center"].isna().any():
    raise ValueError("Some images have no matching centre.")

# Preserve the original manifest order.
X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy", allow_pickle=True)

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy", allow_pickle=True)

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy", allow_pickle=True)

# Check feature/label dimensions.
for split, X, y in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test),
]:
    expected = int((manifest["split"] == split).sum())

    if len(X) != expected or len(y) != expected:
        raise ValueError(
            f"{split}: array/manifest mismatch. "
            f"Expected {expected}, X={len(X)}, y={len(y)}"
        )

    if not np.isfinite(X).all():
        raise ValueError(f"{split}: non-finite feature values found.")

logger.info("All feature arrays passed alignment checks.")


# ---------------------------------------------------------
# Build centre-specific data masks
# ---------------------------------------------------------

train_mask = manifest["split"].eq("train").to_numpy()
val_mask = manifest["split"].eq("validation").to_numpy()
test_mask = manifest["split"].eq("test").to_numpy()

train_centres = manifest.loc[train_mask, "center"].to_numpy()
val_centres = manifest.loc[val_mask, "center"].to_numpy()
test_centres = manifest.loc[test_mask, "center"].to_numpy()


# ---------------------------------------------------------
# Run each leave-one-centre-out fold
# ---------------------------------------------------------

all_results = {}

for fold in FOLDS:
    included = fold["train_centres"]
    held_out = fold["held_out"]

    fold_name = f"held_out_centre_{held_out}"
    fold_dir = OUTPUT_DIR / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)

    logger.info("\n" + "=" * 65)
    logger.info("Held-out centre: %s", held_out)
    logger.info("Training centres: %s", included)
    logger.info("=" * 65)

    # Training samples from included centres only.
    tr_mask = np.isin(train_centres, included)

    # Validation samples from included centres only.
    va_mask = np.isin(val_centres, included)

    # Test samples from the held-out centre only.
    te_mask = test_centres == held_out

    X_tr = X_train[tr_mask]
    y_tr = y_train[tr_mask]

    X_va = X_val[va_mask]
    y_va = y_val[va_mask]

    X_te = X_test[te_mask]
    y_te = y_test[te_mask]

    logger.info(
        "Samples: train=%d, validation=%d, test=%d",
        len(X_tr), len(X_va), len(X_te)
    )

    if len(X_tr) == 0 or len(X_va) == 0 or len(X_te) == 0:
        raise ValueError(f"{fold_name}: one or more splits are empty.")

    # A separate encoder is fitted only on training labels.
    encoder = LabelEncoder()
    y_tr_enc = encoder.fit_transform(y_tr)

    # Confirm all three classes are represented in training.
    expected_classes = {"benign", "malignant", "normal"}
    if set(encoder.classes_) != expected_classes:
        raise ValueError(
            f"{fold_name}: missing training class. "
            f"Found {list(encoder.classes_)}"
        )

    y_va_enc = encoder.transform(y_va)
    y_te_enc = encoder.transform(y_te)

    # Use the exact baseline Random Forest configuration.
    clf = get_base_models(config)["random_forest"]

    pipeline = build_pipeline(
        clf,
        n_features=config.get("feature_selection", {}).get(
            "n_features", 50
        ),
        use_smote_tomek=True,
        seed=config.get("project", {}).get("seed", 42),
    )

    logger.info("Fitting Random Forest...")
    pipeline.fit(X_tr, y_tr_enc)

    # Validation is evaluated separately, never used for fitting.
    y_val_pred = pipeline.predict(X_va)

    validation_metrics = {
        "accuracy": float(accuracy_score(y_va_enc, y_val_pred)),
        "macro_f1": float(f1_score(
            y_va_enc, y_val_pred, average="macro", zero_division=0
        )),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_va_enc, y_val_pred)
        ),
    }

    # Final evaluation on held-out centre.
    logger.info("Evaluating held-out centre %s...", held_out)

    y_pred = pipeline.predict(X_te)

    malignant_index = int(
        np.where(encoder.classes_ == "malignant")[0][0]
    )

    labels = list(range(len(encoder.classes_)))

    metrics = {
        "held_out_centre": int(held_out),
        "training_centres": included,
        "n_train": int(len(X_tr)),
        "n_validation": int(len(X_va)),
        "n_test": int(len(X_te)),
        "classes": list(encoder.classes_),
        "validation_metrics": validation_metrics,
        "test_accuracy": float(accuracy_score(y_te_enc, y_pred)),
        "test_macro_f1": float(
            f1_score(y_te_enc, y_pred, average="macro", zero_division=0)
        ),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_te_enc, y_pred)
        ),
        "test_malignant_recall": float(
            recall_score(
                y_te_enc,
                y_pred,
                labels=[malignant_index],
                average="macro",
                zero_division=0,
            )
        ),
        "test_classification_report": classification_report(
            y_te_enc,
            y_pred,
            labels=labels,
            target_names=list(encoder.classes_),
            output_dict=True,
            zero_division=0,
        ),
        "test_confusion_matrix": confusion_matrix(
            y_te_enc, y_pred, labels=labels
        ).tolist(),
    }

    # Save each fold separately.
    with (fold_dir / "metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4, allow_nan=False)

    # Save a standalone confusion matrix CSV.
    cm = pd.DataFrame(
        metrics["test_confusion_matrix"],
        index=encoder.classes_,
        columns=encoder.classes_,
    )
    cm.to_csv(fold_dir / "confusion_matrix.csv")

    all_results[fold_name] = metrics

    logger.info(
        "Centre %d results: accuracy=%.3f, macro-F1=%.3f, "
        "balanced accuracy=%.3f, malignant recall=%.3f",
        held_out,
        metrics["test_accuracy"],
        metrics["test_macro_f1"],
        metrics["test_balanced_accuracy"],
        metrics["test_malignant_recall"],
    )


# ---------------------------------------------------------
# Save combined results
# ---------------------------------------------------------

with (OUTPUT_DIR / "all_results.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(all_results, f, indent=4, allow_nan=False)

summary = pd.DataFrame([
    {
        "held_out_centre": result["held_out_centre"],
        "training_centres": "+".join(
            str(c) for c in result["training_centres"]
        ),
        "n_train": result["n_train"],
        "n_validation": result["n_validation"],
        "n_test": result["n_test"],
        "accuracy": result["test_accuracy"],
        "macro_f1": result["test_macro_f1"],
        "balanced_accuracy": result["test_balanced_accuracy"],
        "malignant_recall": result["test_malignant_recall"],
    }
    for result in all_results.values()
])

summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

logger.info("\n" + "=" * 65)
logger.info("LEAVE-ONE-CENTRE-OUT SUMMARY")
logger.info("\n%s", summary.to_string(index=False))
logger.info("Results saved to: %s", OUTPUT_DIR)
