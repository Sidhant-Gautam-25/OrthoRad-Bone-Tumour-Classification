import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
DATA_DIR = Path("outputs")
RESULT_DIR = DATA_DIR / "cached_model_training"

THRESHOLDS = {
    "logistic_regression": 0.55,
    "random_forest": 0.30,
    "xgboost": 0.30,
    "svm": 0.10,
}

BOOTSTRAP_ITERATIONS = 2000
SEED = 42


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "f1": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def bootstrap_intervals(y_true, y_pred, iterations=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)

    metrics = {
        "precision": [],
        "recall": [],
        "f1": [],
        "specificity": [],
    }

    for _ in range(iterations):
        indices = rng.integers(0, n, size=n)
        yt = y_true[indices]
        yp = y_pred[indices]

        # Skip resamples containing no positive or no negative cases.
        if len(np.unique(yt)) < 2:
            continue

        result = calculate_metrics(yt, yp)

        for key in metrics:
            metrics[key].append(result[key])

    intervals = {}
    for key, values in metrics.items():
        intervals[key] = [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]

    return intervals


def main():
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy", allow_pickle=True)

    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    classes = list(encoder.classes_)

    malignant_index = classes.index("malignant")
    y_true = (y_test == "malignant").astype(int)

    results = {
        "evaluation_set": "held-out test set",
        "thresholds_selected_on": "validation set",
        "test_samples": int(len(y_test)),
        "malignant_support": int(y_true.sum()),
        "models": {},
    }

    for name, threshold in THRESHOLDS.items():
        logger.info("Evaluating %s at threshold %.2f", name, threshold)

        model_path = MODEL_DIR / f"{name}.joblib"
        if not model_path.exists():
            logger.warning("Model not found: %s", model_path)
            continue

        model = joblib.load(model_path)
        probabilities = model.predict_proba(X_test)
        malignant_probs = probabilities[:, malignant_index]

        predictions = np.argmax(probabilities, axis=1)
        non_malignant_indices = [
            i for i in range(len(classes)) if i != malignant_index
        ]

        below_threshold = malignant_probs < threshold
        predictions[~below_threshold] = malignant_index

        if below_threshold.any():
            best_non_malignant = np.argmax(
                probabilities[below_threshold][:, non_malignant_indices],
                axis=1,
            )
            predictions[below_threshold] = np.array(
                non_malignant_indices
            )[best_non_malignant]

        y_pred = (predictions == malignant_index).astype(int)

        model_result = {
            "threshold": threshold,
            "metrics": calculate_metrics(y_true, y_pred),
            "confidence_intervals_95": bootstrap_intervals(
                y_true, y_pred,
                BOOTSTRAP_ITERATIONS,
                SEED,
            ),
            "multiclass_confusion_matrix": confusion_matrix(
                encoder.transform(y_test),
                predictions,
                labels=[0, 1, 2],
            ).tolist(),
        }

        results["models"][name] = model_result

        logger.info("Results: %s", model_result["metrics"])
        logger.info(
            "95%% confidence intervals: %s",
            model_result["confidence_intervals_95"],
        )

    output_path = RESULT_DIR / "selected_threshold_test_results.json"
    with open(output_path, "w") as file:
        json.dump(results, file, indent=2)

    logger.info("Saved final test results to %s", output_path)


if __name__ == "__main__":
    main()
