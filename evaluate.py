"""
evaluate.py — Standalone evaluation script.
Can evaluate any saved model against the held-out test set.

Usage:
    python evaluate.py --model models/ensemble_model.joblib
    python evaluate.py --all-models --models-dir models/
"""
import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np

from src.data_loader import load_config
from src.evaluator import evaluate_model, build_comparison_table
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved bone tumour model(s)")
    parser.add_argument("--model", help="Path to a single .joblib model file")
    parser.add_argument("--all-models", action="store_true", help="Evaluate all models in --models-dir")
    parser.add_argument("--models-dir", default="models", help="Directory of saved models")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--use-cached-features", action="store_true",
                        help="Load features from outputs/X_test.npy (faster)")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging("INFO")
    config = load_config(args.config)

    label_encoder = joblib.load(Path(args.models_dir) / "label_encoder.joblib")

    # Load features
    if args.use_cached_features or Path("outputs/X_test.npy").exists():
        logger.info("Loading cached test features …")
        X_test = np.load("outputs/X_test.npy")
        y_test_labels = np.load("outputs/y_test.npy", allow_pickle=True)
        y_test_enc = label_encoder.transform(y_test_labels)
    else:
        logger.error(
            "No cached features found. Run train.py first, or specify --data-root "
            "and re-extract features."
        )
        return

    # Collect models to evaluate
    model_paths = []
    if args.model:
        model_paths = [Path(args.model)]
    elif args.all_models:
        model_paths = sorted(Path(args.models_dir).glob("*.joblib"))
        model_paths = [p for p in model_paths if "label_encoder" not in p.name]

    if not model_paths:
        logger.error("No models specified. Use --model or --all-models.")
        return

    all_results = []
    for mpath in model_paths:
        logger.info(f"Evaluating: {mpath.stem}")
        model = joblib.load(mpath)
        result = evaluate_model(
            model, X_test, y_test_enc, label_encoder,
            model_name=mpath.stem, output_dir=args.output_dir
        )
        all_results.append(result)

    if len(all_results) > 1:
        build_comparison_table(all_results, output_dir=args.output_dir)

    # Save held-out test metrics as JSON
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, allow_nan=False)

    logger.info(f"Test metrics saved to: {metrics_path}")

    print(f"\nEvaluation complete. Results saved to {output_dir}/")

if __name__ == "__main__":
    main()