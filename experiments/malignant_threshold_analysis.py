import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
DATA_DIR = Path("outputs")
RESULT_DIR = DATA_DIR / "cached_model_training"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def main():
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy", allow_pickle=True)

    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    classes = list(encoder.classes_)

    malignant_index = classes.index("malignant")
    malignant_id = encoder.transform(["malignant"])[0]

    y_true_binary = (y_val == "malignant").astype(int)

    all_results = {}

    for name in ["logistic_regression", "random_forest", "xgboost", "svm"]:
        model_path = MODEL_DIR / f"{name}.joblib"

        if not model_path.exists():
            logger.warning("Skipping %s: model not found", name)
            continue

        logger.info("Analysing %s", name)

        model = joblib.load(model_path)
        probabilities = model.predict_proba(X_val)
        malignant_probs = probabilities[:, malignant_index]

        rows = []

        for threshold in THRESHOLDS:
            # Predict malignant above threshold.
            # Otherwise choose the most likely non-malignant class.
            predictions = np.argmax(probabilities, axis=1)
            non_malignant_indices = [
                i for i in range(len(classes))
                if i != malignant_index
            ]

            below_threshold = malignant_probs < threshold
            predictions[~below_threshold] = malignant_index
            predictions[below_threshold] = np.argmax(
                probabilities[below_threshold][:, non_malignant_indices],
                axis=1,
            )
            predictions[below_threshold] = np.array(
                non_malignant_indices
            )[predictions[below_threshold]]

            y_pred_binary = (predictions == malignant_id).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_true_binary, y_pred_binary, labels=[0, 1]
            ).ravel()

            rows.append({
                "threshold": threshold,
                "recall": recall_score(
                    y_true_binary, y_pred_binary, zero_division=0
                ),
                "precision": precision_score(
                    y_true_binary, y_pred_binary, zero_division=0
                ),
                "f1": f1_score(
                    y_true_binary, y_pred_binary, zero_division=0
                ),
                "specificity": tn / (tn + fp) if tn + fp else 0,
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
            })

        df = pd.DataFrame(rows)
        all_results[name] = df.to_dict(orient="records")

        print(f"\n{'=' * 65}")
        print(f"{name.upper()} — VALIDATION THRESHOLD ANALYSIS")
        print(f"{'=' * 65}")
        print(df.round(3).to_string(index=False))

    output_path = RESULT_DIR / "malignant_thresholds_validation.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info("Saved validation threshold results to %s", output_path)


if __name__ == "__main__":
    main()
