"""
src/model_trainer.py
Trains four models (LR, RF, XGBoost, SVM) + a soft-voting ensemble.
Handles feature selection, class-imbalance resampling, and CV evaluation.
"""
import json
import logging
import os
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def get_base_models(config: dict) -> Dict[str, object]:
    """Return dict of instantiated (unfitted) sklearn-compatible classifiers."""
    seed = config.get("project", {}).get("seed", 42)
    mc = config.get("models", {})

    lr_c = mc.get("logistic_regression", {})
    rf_c = mc.get("random_forest", {})
    xgb_c = mc.get("xgboost", {})
    svm_c = mc.get("svm", {})

    models = {
        "logistic_regression": LogisticRegression(
            C=lr_c.get("C", 1.0),
            max_iter=lr_c.get("max_iter", 1000),
            solver=lr_c.get("solver", "lbfgs"),
            multi_class=lr_c.get("multi_class", "multinomial"),
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=rf_c.get("n_estimators", 200),
            max_features=rf_c.get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=xgb_c.get("n_estimators", 300),
            learning_rate=xgb_c.get("learning_rate", 0.05),
            max_depth=xgb_c.get("max_depth", 6),
            subsample=xgb_c.get("subsample", 0.8),
            colsample_bytree=xgb_c.get("colsample_bytree", 0.8),
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        ),
        "svm": SVC(
            C=svm_c.get("C", 10.0),
            kernel=svm_c.get("kernel", "rbf"),
            gamma=svm_c.get("gamma", "scale"),
            probability=True,
            random_state=seed,
        ),
    }
    return models


def build_pipeline(
    clf,
    n_features: int = 50,
    use_smote_tomek: bool = True,
    seed: int = 42,
) -> ImbPipeline:
    """
    Wrap a classifier in a full pipeline:
      StandardScaler → (SMOTE-Tomek) → SelectFromModel (RF) → Classifier
    """
    # Feature selector uses a quick RF to rank features
    selector = SelectFromModel(
        RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=2),
        max_features=n_features,
        threshold=-np.inf,
    )

    steps = [
        ("scaler", StandardScaler()),
        ("selector", selector),
    ]

    if use_smote_tomek:
        steps.append(("resampler", SMOTETomek(random_state=seed)))

    steps.append(("clf", clf))

    return ImbPipeline(steps)


# ---------------------------------------------------------------------------
# Cross-validation helper
# ---------------------------------------------------------------------------

def cv_evaluate(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """Run stratified k-fold CV and return mean ± std for key metrics."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc_ovr": "roc_auc_ovr",
    }
    try:
        cv_res = cross_validate(
            pipeline, X, y,
            cv=skf,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        results = {}
        for key in scoring:
            vals = cv_res[f"test_{key}"]
            results[f"cv_{key}_mean"] = float(np.nanmean(vals))
            results[f"cv_{key}_std"] = float(np.nanstd(vals))
        return results
    except Exception as e:
        logger.warning(f"CV evaluation failed: {e}")
        return {}


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

class ModelTrainer:
    """
    Orchestrates training all models, CV evaluation, building the ensemble,
    and saving everything to disk.
    """

    def __init__(self, config: dict, output_dir: str = "models"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = config.get("project", {}).get("seed", 42)
        self.cv_folds = config.get("training", {}).get("cv_folds", 5)
        self.n_features = config.get("feature_selection", {}).get("n_features", 50)
        self.label_encoder = LabelEncoder()
        self.results: Dict[str, dict] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_names: Optional[List[str]] = None,
        skip_cv: bool = False,
    ) -> Dict[str, object]:
        """
        Train all (or selected) models.
        Returns dict of fitted pipeline objects.
        """
        # Encode labels
        y_enc = self.label_encoder.fit_transform(y_train)
        joblib.dump(self.label_encoder, self.output_dir / "label_encoder.joblib")
        logger.info(f"Classes: {self.label_encoder.classes_}")

        base_models = get_base_models(self.config)
        if model_names:
            base_models = {k: v for k, v in base_models.items() if k in model_names}

        fitted_pipelines: Dict[str, object] = {}

        for name, clf in base_models.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"  Training: {name}")
            logger.info(f"{'='*50}")

            pipeline = build_pipeline(
                clf,
                n_features=self.n_features,
                use_smote_tomek=True,
                seed=self.seed,
            )

            # CV evaluation (before final fit)
            if skip_cv:
                logger.info("  Cross-validation skipped.")
                cv_res = {}
            else:
                logger.info(f"  Running {self.cv_folds}-fold cross-validation …")
                cv_res = cv_evaluate(
                    pipeline, X_train, y_enc, self.cv_folds, self.seed
                )
            self.results[name] = cv_res
            if cv_res:
                logger.info(
                    f"  CV macro-F1: {cv_res.get('cv_f1_macro_mean', 0):.3f} "
                    f"± {cv_res.get('cv_f1_macro_std', 0):.3f}"
                )

            # Final fit on all training data
            logger.info(f"  Fitting on full training set …")
            pipeline.fit(X_train, y_enc)
            fitted_pipelines[name] = pipeline

            # Save individual model
            model_path = self.output_dir / f"{name}.joblib"
            joblib.dump(pipeline, model_path)
            logger.info(f"  Saved → {model_path}")

        # Build ensemble from best 3 (SVM, RF, XGB)
        ensemble_names = ["svm", "random_forest", "xgboost"]
        ensemble_candidates = {
            k: v for k, v in fitted_pipelines.items() if k in ensemble_names
        }
        if len(ensemble_candidates) >= 2:
            fitted_pipelines["ensemble"] = self._build_ensemble(
                X_train, y_enc, fitted_pipelines, ensemble_names
            )

        # Save results summary
        self._save_results()
        return fitted_pipelines

    def _build_ensemble(
        self,
        X_train: np.ndarray,
        y_enc: np.ndarray,
        fitted_pipelines: Dict[str, object],
        ensemble_names: List[str],
    ) -> object:
        """Build and save a soft-voting ensemble from the specified base models."""
        logger.info(f"\n{'='*50}")
        logger.info("  Building Soft-Voting Ensemble")
        logger.info(f"{'='*50}")

        # The individual pipelines already include scaling + feature selection.
        # The VotingClassifier wraps these complete pipelines.
        estimators = [
            (name, fitted_pipelines[name])
            for name in ensemble_names
            if name in fitted_pipelines
        ]
        ensemble = VotingClassifier(estimators=estimators, voting="soft")
        ensemble.fit(X_train, y_enc)

        # CV evaluation of ensemble
        cv_res = cv_evaluate(ensemble, X_train, y_enc, self.cv_folds, self.seed)
        self.results["ensemble"] = cv_res
        if cv_res:
            logger.info(
                f"  Ensemble CV macro-F1: {cv_res.get('cv_f1_macro_mean', 0):.3f} "
                f"± {cv_res.get('cv_f1_macro_std', 0):.3f}"
            )

        ensemble_path = self.output_dir / "ensemble_model.joblib"
        joblib.dump(ensemble, ensemble_path)
        logger.info(f"  Ensemble saved → {ensemble_path}")
        return ensemble

    def _save_results(self):
        """Save CV results to JSON."""
        out_path = Path("outputs") / "metrics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"CV results saved → {out_path}")

    def get_best_model_name(self) -> str:
        """Return the name of the model with highest CV macro-F1."""
        if not self.results:
            return "ensemble"
        return max(
            self.results,
            key=lambda k: self.results[k].get("cv_f1_macro_mean", 0.0),
        )
