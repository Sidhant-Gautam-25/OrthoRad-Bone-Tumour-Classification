
"""
Centre-wise evaluation of the saved Random Forest model.

Uses the existing held-out test set.
Does not retrain the model or modify the original data.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# --------------------------------------------------
# 1. Load saved model, label encoder and test data
# --------------------------------------------------

print("\nLoading saved model and test data...")

model = joblib.load("models/random_forest.joblib")
label_encoder = joblib.load("models/label_encoder.joblib")

X_test = np.load("outputs/X_test.npy")
y_test = np.load("outputs/y_test.npy", allow_pickle=True)

print("Test feature shape:", X_test.shape)
print("Test label shape:", y_test.shape)
print("Class order:", list(label_encoder.classes_))

# --------------------------------------------------
# 2. Load manifest and identify test images by centre
# --------------------------------------------------

manifest = pd.read_csv("outputs/manifest.csv")
dataset = pd.read_csv("data/BTXRD/dataset.csv")

manifest["image_id"] = manifest["image_path"].apply(
    lambda path: Path(path).name
)

merged = manifest.merge(
    dataset[["image_id", "center"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

test_manifest = merged[
    merged["split"] == "test"
].copy()

# The saved test arrays must follow the same row order
if len(test_manifest) != len(X_test):
    raise ValueError(
        f"Mismatch: manifest has {len(test_manifest)} test rows, "
        f"but X_test has {len(X_test)} rows."
    )

if len(y_test) != len(X_test):
    raise ValueError("X_test and y_test have different lengths.")

if test_manifest["center"].isna().any():
    raise ValueError("Some test images have no matching centre.")

# --------------------------------------------------
# 3. Generate predictions using the saved model
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# Convert labels and predictions into readable class names

# Actual test labels are already strings
y_true_names = np.asarray(y_test, dtype=str)

# Model predictions are integer encoded
y_pred_names = label_encoder.inverse_transform(
    np.asarray(y_pred, dtype=int)
)

test_manifest["actual"] = y_true_names
test_manifest["predicted"] = y_pred_names

# --------------------------------------------------
# 4. Evaluate each centre separately
# --------------------------------------------------

results = {}

output_dir = Path("outputs/centre_wise_evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

for centre in sorted(test_manifest["center"].unique()):

    centre_data = test_manifest[
        test_manifest["center"] == centre
    ]

    actual = centre_data["actual"].to_numpy()
    predicted = centre_data["predicted"].to_numpy()

    print("\n" + "=" * 55)
    print(f"CENTRE {centre} EVALUATION")
    print("=" * 55)

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual, predicted,
        labels=label_encoder.classes_,
        average="macro",
        zero_division=0
    )
    balanced_acc = balanced_accuracy_score(actual, predicted)

    print("Test images:", len(centre_data))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print("\nClassification Report:")
    report = classification_report(
        actual,
        predicted,
        labels=label_encoder.classes_,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    print(classification_report(
        actual,
        predicted,
        labels=label_encoder.classes_,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    cm = confusion_matrix(
        actual,
        predicted,
        labels=label_encoder.classes_
    )

    print("Confusion Matrix:")
    print(cm)

    results[str(centre)] = {
        "test_samples": int(len(centre_data)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

json_path = output_dir / "centre_wise_metrics.json"

with open(json_path, "w") as file:
    json.dump(results, file, indent=4)

test_manifest[
    ["image_id", "center", "actual", "predicted"]
].to_csv(
    output_dir / "centre_wise_predictions.csv",
    index=False
)

summary = pd.DataFrame([
    {
        "Centre": centre,
        "Test Samples": values["test_samples"],
        "Accuracy": values["accuracy"],
        "Macro-F1": values["macro_f1"],
        "Balanced Accuracy": values["balanced_accuracy"],
    }
    for centre, values in results.items()
])

summary.to_csv(
    output_dir / "centre_wise_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("CENTRE-WISE EVALUATION SUMMARY")
print("=" * 55)
print(summary.to_string(index=False))

print("\nResults saved in:", output_dir)
print("Evaluation completed successfully.")
