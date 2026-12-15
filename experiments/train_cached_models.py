import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from src.model_trainer import get_base_models, build_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

ROOT = Path(".")
OUTPUT_DIR = ROOT / "outputs" / "cached_model_training"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_array(name):
    path = OUTPUT_DIR.parent / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.load(path, allow_pickle=True)


def evaluate(model, X, y, encoder, split_name):
    y_true = encoder.transform(y)
    y_pred = model.predict(X)
    probabilities = model.predict_proba(X)

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=list(encoder.classes_),
            output_dict=True,
            zero_division=0,
        ),
    }

    try:
        result["roc_auc_ovr"] = float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=[0, 1, 2],
            )
        )
    except ValueError as exc:
        result["roc_auc_ovr"] = None
        result["roc_auc_error"] = str(exc)

    logger.info(
        "%s | Accuracy: %.4f | Macro-F1: %.4f | "
        "Balanced accuracy: %.4f",
        split_name,
        result["accuracy"],
        result["macro_f1"],
        result["balanced_accuracy"],
    )

    logger.info(
        "%s classification report:\n%s",
        split_name,
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=list(encoder.classes_),
            zero_division=0,
        ),
    )

    return result


def main():
    start = time.time()

    logger.info("Loading cached feature arrays...")
    X_train = load_array("X_train")
    X_val = load_array("X_val")
    X_test = load_array("X_test")

    y_train = load_array("y_train")
    y_val = load_array("y_val")
    y_test = load_array("y_test")

    encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")

    logger.info("Class order: %s", list(encoder.classes_))
    logger.info(
        "Shapes: train=%s, val=%s, test=%s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )

    for name, X in [
        ("X_train", X_train),
        ("X_val", X_val),
        ("X_test", X_test),
    ]:
        if not np.isfinite(X).all():
            raise ValueError(f"{name} contains non-finite values")

    with open("config.yaml") as file:
        config = yaml.safe_load(file)

    models = get_base_models(config)

    results = {
        "class_order": list(encoder.classes_),
        "feature_count": int(X_train.shape[1]),
        "models": {},
    }

    for name in ["xgboost", "svm"]:
        logger.info("=" * 60)
        logger.info("Training %s", name)
        logger.info("=" * 60)

        model = build_pipeline(
            clf=models[name],
            n_features=config.get(
                "feature_selection", {}
            ).get("n_features", 50),
            use_smote_tomek=True,
            seed=config.get("project", {}).get("seed", 42),
        )

        y_train_encoded = encoder.transform(y_train)

        model_start = time.time()
        model.fit(X_train, y_train_encoded)
        training_seconds = time.time() - model_start

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)

        logger.info(
            "%s training completed in %.2f seconds",
            name,
            training_seconds,
        )
        logger.info("Saved model: %s", model_path)

        model_results = {
            "training_seconds": training_seconds,
            "validation": evaluate(
                model, X_val, y_val, encoder, f"{name} validation"
            ),
            "test": evaluate(
                model, X_test, y_test, encoder, f"{name} test"
            ),
        }

        results["models"][name] = model_results

        with open(OUTPUT_DIR / f"{name}_results.json", "w") as file:
            json.dump(model_results, file, indent=2)

    results["total_seconds"] = time.time() - start

    with open(OUTPUT_DIR / "summary.json", "w") as file:
        json.dump(results, file, indent=2)

    logger.info("=" * 60)
    logger.info("CACHED MODEL TRAINING COMPLETED")
    logger.info("Results saved in %s", OUTPUT_DIR)
    logger.info("Total time: %.2f seconds", results["total_seconds"])


if __name__ == "__main__":
    main()
