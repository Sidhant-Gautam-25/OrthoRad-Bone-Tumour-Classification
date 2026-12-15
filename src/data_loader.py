"""
src/data_loader.py
Loads and validates the BTXRD dataset.
"""
import os
import argparse
import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import yaml
from PIL import Image

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load project configuration from YAML."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_metadata(data_root: str, config: dict) -> pd.DataFrame:
    """
    Load and validate CSV metadata.
    Generate three-class labels from BTXRD annotations.
    """
    csv_path = Path(data_root) / config["data"]["metadata_file"]

    if not csv_path.exists():
        xlsx_path = csv_path.with_suffix(".xlsx")

        if xlsx_path.exists():
            logger.info(f"CSV not found; converting {xlsx_path} to CSV")
            df = pd.read_excel(xlsx_path, sheet_name=0)
            df.to_csv(csv_path, index=False)
        else:
            raise FileNotFoundError(
                f"Neither {csv_path} nor {xlsx_path} found."
            )

    df = pd.read_csv(csv_path)

    label_col = config["data"]["label_column"]

    if label_col not in df.columns:
        required = {"tumor", "benign", "malignant"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Missing label column '{label_col}' "
                f"and required annotation columns: {required}"
            )

        flags = df[
            ["tumor", "benign", "malignant"]
        ].apply(pd.to_numeric, errors="coerce")

        if flags.isna().any().any():
            raise ValueError("Invalid or missing tumour annotations.")

        normal = (
            (flags["tumor"] == 0) &
            (flags["benign"] == 0) &
            (flags["malignant"] == 0)
        )

        benign = (
            (flags["tumor"] == 1) &
            (flags["benign"] == 1) &
            (flags["malignant"] == 0)
        )

        malignant = (
            (flags["tumor"] == 1) &
            (flags["benign"] == 0) &
            (flags["malignant"] == 1)
        )

        valid = normal | benign | malignant

        if not valid.all():
            raise ValueError("Invalid tumour label combinations found.")

        df[label_col] = np.select(
            [normal, benign, malignant],
            ["normal", "benign", "malignant"],
            default="invalid"
        )

    logger.info(
        f"Loaded metadata: {len(df)} rows, {df.shape[1]} columns"
    )

    logger.info(
        f"Label distribution:\n{df[label_col].value_counts()}"
    )

    return df


def validate_and_build_manifest(
    data_root: str,
    config: dict,
    df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Walk the images directory, verify each image is readable and meets the
    minimum size requirement, and return a manifest DataFrame with columns:
      image_path, label, label_id, split
    """
    if df is None:
        df = load_metadata(data_root, config)

    images_dir = Path(data_root) / config["data"]["images_dir"]
    label_col = config["data"]["label_column"]
    id_col = config["data"]["image_id_column"]
    min_size = config["data"]["min_image_size"]
    valid_exts = set(config["data"]["valid_extensions"])

    # Normalise label names
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()
    label_map = {"normal": 0, "benign": 1, "malignant": 2}

    records = []
    rejected = 0
    for _, row in df.iterrows():
        img_id = str(row[id_col])
        label_str = row[label_col]
        if label_str not in label_map:
            rejected += 1
            continue

        # Find the image file (try common extensions)
        found = None
        for ext in valid_exts:
            candidate = images_dir / f"{img_id}{ext}"
            if candidate.exists():
                found = candidate
                break
        # If not found by ID, try the raw value as a filename
        if found is None:
            for ext in valid_exts:
                candidate = images_dir / img_id
                if candidate.exists():
                    found = candidate
                    break

        if found is None:
            rejected += 1
            continue

        # Validate image
        try:
            with Image.open(found) as img:
                w, h = img.size
                if w < min_size or h < min_size:
                    rejected += 1
                    continue
        except Exception:
            rejected += 1
            continue

        records.append({
            "image_path": str(found),
            "label": label_str,
            "label_id": label_map[label_str],
        })

    manifest = pd.DataFrame(records)
    logger.info(
        f"Manifest built: {len(manifest)} valid, {rejected} rejected"
    )
    if len(manifest) == 0:
        raise RuntimeError(
            "No valid images found. Check that images are in the correct folder "
            "and that the label column name matches config."
        )
    return manifest


def split_manifest(
    manifest: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Add a 'split' column ('train' / 'test') to the manifest.
    Uses stratified splitting to preserve class balance.
    Near-duplicate detection not implemented here (add grouping upstream if needed).
    """
    from sklearn.model_selection import train_test_split

    train_idx, test_idx = train_test_split(
        manifest.index,
        test_size=test_size,
        stratify=manifest["label_id"],
        random_state=seed,
    )
    manifest = manifest.copy()
    manifest["split"] = "train"
    manifest.loc[test_idx, "split"] = "test"

    for split in ["train", "test"]:
        sub = manifest[manifest["split"] == split]
        logger.info(
            f"  {split}: {len(sub)} images | "
            + " | ".join(
                f"{k}: {v}" for k, v in sub["label"].value_counts().items()
            )
        )
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/BTXRD")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_metadata(args.data_root, cfg)
    print(f"\n{'='*50}")
    print(f"Records in CSV : {len(df)}")
    print(f"Columns        : {list(df.columns)}")
    print(f"\nLabel distribution:")
    lc = cfg["data"]["label_column"]
    if lc in df.columns:
        print(df[lc].value_counts().to_string())
    print(f"{'='*50}\n")

    if args.verify:
        manifest = validate_and_build_manifest(args.data_root, cfg, df)
        manifest = split_manifest(manifest, seed=cfg["project"]["seed"])
        print(manifest.head())
        print(f"\nManifest shape: {manifest.shape}")
