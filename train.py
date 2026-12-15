"""
train.py — Main training entry point.

Usage:
    python train.py --data-root data/BTXRD --config config.yaml
    python train.py --data-root data/BTXRD --models logistic_regression random_forest
"""
import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

from src.data_loader import load_config, validate_and_build_manifest, split_manifest
from src.feature_extractor import extract_features_batch
from src.model_trainer import ModelTrainer
from src.utils import set_seed, setup_logging, Timer

logger = logging.getLogger(__name__)

def analyze_validation_thresholds(
    model,
    X_val,
    y_val,
    label_encoder,
    model_name,
    output_dir="outputs",
):
    """Analyze malignant probability thresholds on validation data only."""
    import json
    from sklearn.metrics import precision_score, recall_score

    classes = list(label_encoder.classes_)
    malignant_index = classes.index("malignant")

    y_val_enc = label_encoder.transform(y_val)
    probabilities = model.predict_proba(X_val)
    malignant_probs = probabilities[:, malignant_index]

    actual_malignant = (y_val_enc == malignant_index)

    thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]

    results = []

    for threshold in thresholds:
        predicted_malignant = malignant_probs >= threshold

        precision = precision_score(
            actual_malignant,
            predicted_malignant,
            zero_division=0,
        )
        recall = recall_score(
            actual_malignant,
            predicted_malignant,
            zero_division=0,
        )

        tp = int(np.sum(predicted_malignant & actual_malignant))
        fp = int(np.sum(predicted_malignant & ~actual_malignant))
        fn = int(np.sum(~predicted_malignant & actual_malignant))

        results.append({
            "threshold": threshold,
            "precision": float(precision),
            "recall": float(recall),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        })

        logger.info(
            f"  Threshold {threshold:.2f}: "
            f"Recall={recall:.3f}, "
            f"Precision={precision:.3f}, "
            f"TP={tp}, FP={fp}, FN={fn}"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results_path = output_path / f"{model_name}_validation_thresholds.json"

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, allow_nan=False)

    logger.info(f"Validation threshold results saved to: {results_path}")

    return results



def parse_args():
    parser = argparse.ArgumentParser(description="Bone Tumour ML — Training Script")
    parser.add_argument("--data-root", default="data/BTXRD", help="Path to BTXRD data folder")
    parser.add_argument("--config", default="config.yaml", help="Config YAML path")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "logistic_regression", "random_forest", "xgboost", "svm"],
        help="Which models to train (default: all)",
    )
    parser.add_argument("--output-dir", default="models", help="Where to save trained models")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-cv", action="store_true", help="Skip cross-validation (faster)")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level, log_file="outputs/logs/train.log")
    config = load_config(args.config)
    set_seed(config["project"]["seed"])

    logger.info("=" * 60)
    logger.info("  BONE TUMOUR ML — TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"  Data root : {args.data_root}")
    logger.info(f"  Config    : {args.config}")
    logger.info(f"  Models    : {args.models}")
    logger.info(f"  Output    : {args.output_dir}")

    # ── Phase 1: Load & split dataset ─────────────────────────────────────
    logger.info("\n[Phase 1/4] Loading and splitting dataset …")
    with Timer() as t:
        manifest = validate_and_build_manifest(args.data_root, config)
        manifest = split_manifest(
            manifest,
            test_size=config["training"]["test_size"],
            seed=config["project"]["seed"],
        )
    logger.info(f"  Done in {t}")

    train_df = manifest[manifest["split"] == "train"].copy()
    test_df = manifest[manifest["split"] == "test"].copy()

    # Split the original training partition into training and validation sets.
    train_df, val_df = train_test_split(
        train_df,
        test_size=0.125,
        stratify=train_df["label_id"],
        random_state=config["project"]["seed"],
    )

    logger.info(
        f"  Train: {len(train_df)} | "
        f"Validation: {len(val_df)} | "
        f"Test: {len(test_df)}"
    )
    # Record the three-way split in the manifest
    manifest = manifest.copy()
    manifest.loc[val_df.index, "split"] = "validation"

    Path("outputs").mkdir(parents=True, exist_ok=True)
    manifest.to_csv("outputs/manifest.csv", index=False)
    # ── Phase 2: Feature extraction ───────────────────────────────────────
    logger.info("\n[Phase 2/4] Extracting image features …")

    with Timer() as t:
        X_train_raw, train_valid = extract_features_batch(
            train_df["image_path"].tolist(), config
        )
        X_val_raw, val_valid = extract_features_batch(
            val_df["image_path"].tolist(), config
        )
        X_test_raw, test_valid = extract_features_batch(
            test_df["image_path"].tolist(), config
        )

    logger.info(f"  Done in {t}")
    logger.info(
        f"  X_train: {X_train_raw.shape} | "
        f"X_val: {X_val_raw.shape} | "
        f"X_test: {X_test_raw.shape}"
    )

    # Align labels with valid feature indices
    y_train = train_df["label"].iloc[train_valid].values
    y_val = val_df["label"].iloc[val_valid].values
    y_test = test_df["label"].iloc[test_valid].values
    # Save raw features (optional, for fast re-training)
    np.save("outputs/X_train.npy", X_train_raw)
    np.save("outputs/X_val.npy", X_val_raw)
    np.save("outputs/X_test.npy", X_test_raw)

    np.save("outputs/y_train.npy", y_train)
    np.save("outputs/y_val.npy", y_val)
    np.save("outputs/y_test.npy", y_test)
    logger.info("  Raw features saved to outputs/")

    # ── Phase 3: Train models ─────────────────────────────────────────────
    logger.info("\n[Phase 3/4] Training models …")
    model_names = None if "all" in args.models else args.models

    trainer = ModelTrainer(config, output_dir=args.output_dir)
    with Timer() as t:
        fitted_pipelines = trainer.fit(
            X_train_raw, y_train,
            model_names=model_names,
            skip_cv=args.no_cv,
        )
    logger.info(f"  Training complete in {t}")
        # Analyze malignant probability thresholds on validation data
    logger.info("\n[Validation] Analyzing malignant probability thresholds ...")

    for name, pipeline in fitted_pipelines.items():
        analyze_validation_thresholds(
            pipeline,
            X_val_raw,
            y_val,
            trainer.label_encoder,
            model_name=name,
            output_dir=args.output_dir,
        )

    # ── Phase 4: Evaluate on test set ─────────────────────────────────────
    logger.info("\n[Phase 4/4] Evaluating on held-out test set …")
    from src.evaluator import evaluate_model, build_comparison_table

    label_encoder = trainer.label_encoder
    y_test_enc = label_encoder.transform(y_test)

    all_results = []
    for name, pipeline in fitted_pipelines.items():
        result = evaluate_model(
            pipeline, X_test_raw, y_test_enc, label_encoder,
            model_name=name, output_dir="outputs"
        )
        all_results.append(result)

    comparison = build_comparison_table(all_results)

    # Identify & announce best model
    best_name = trainer.get_best_model_name()
    logger.info(f"\n{'='*60}")
    logger.info(f"   Selected model: {best_name}")
    logger.info(f"{'='*60}\n")

    print("\n Training complete!")
    print(f"   Models saved in: {args.output_dir}/")
    print(f"   Results in     : outputs/")
    print(f"   Best model     : {best_name}")
    print("\nTo start the patient app:")
    print("   streamlit run app/app.py")


if __name__ == "__main__":
    main()
