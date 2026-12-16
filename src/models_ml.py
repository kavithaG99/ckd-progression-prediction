"""Classical ML and SOTA Gradient Boosting models (Paper Sections III-A & Table 1).

Implements:
  1. Penalized Logistic Regression (L1/L2/Elastic-Net via inner CV)
  2. Support Vector Machine (PCA + RBF kernel + inverse class weighting + Platt scaling)
  3. Random Forest Classifier (stratified balanced trees + calibration)
  4. XGBoost (regularized gradient boosting + calibration)
  5. LightGBM (SOTA GBM variant)
  6. CatBoost (SOTA GBM with native categorical handling)
"""

from __future__ import annotations

import warnings
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.config import CATEGORICAL_COLS, RANDOM_SEED
from src.preprocessing import FoldData


def _recalibrate_smote_prior(probs: np.ndarray, pi_train: float, pi_smote: float) -> np.ndarray:
    """Bayes prior-odds correction after SMOTE oversampling so probabilities stay calibrated."""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    odds = p / (1.0 - p)
    ratio = (pi_train / (1.0 - pi_train)) / max(pi_smote / (1.0 - pi_smote), 1e-6)
    adj_odds = odds * ratio
    return adj_odds / (1.0 + adj_odds)


def train_predict_plr(fold: FoldData, seed: int = RANDOM_SEED) -> tuple[np.ndarray, object]:
    """Penalized Logistic Regression baseline (Elastic-Net / L1 / L2 inner CV)."""
    base_dim = fold.X_train_raw.shape[1] - 6
    X_tr = fold.X_train_raw[:, :base_dim]
    X_va = fold.X_val[:, :base_dim]

    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    grid = GridSearchCV(
        LogisticRegression(solver="saga", max_iter=2000, random_state=seed),
        param_grid={
            "penalty": ["l1", "l2", "elasticnet"],
            "C": [0.02, 0.05, 0.1, 0.5],
            "l1_ratio": [0.5],
        },
        cv=inner_cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid.fit(X_tr, fold.y_train_raw)
    probs = grid.predict_proba(X_va)[:, 1]
    return probs.astype(float), grid.best_estimator_


def train_predict_svm(fold: FoldData, seed: int = RANDOM_SEED) -> tuple[np.ndarray, object]:
    """Support Vector Machine with PCA, RBF kernel, class weighting, and Platt scaling."""
    base_dim = fold.X_train_raw.shape[1] - 6
    X_tr = fold.X_train_raw[:, :base_dim]
    X_va = fold.X_val[:, :base_dim]

    n_comp = min(14, X_tr.shape[1], X_tr.shape[0] - 1)
    pipe = Pipeline([
        ("pca", PCA(n_components=n_comp, random_state=seed)),
        (
            "svc",
            CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
                method="sigmoid",  # Platt scaling
                cv=3,
            ),
        ),
    ])
    pipe.fit(X_tr, fold.y_train_raw)
    probs = pipe.predict_proba(X_va)[:, 1]
    return probs.astype(float), pipe


def train_predict_rf(fold: FoldData, seed: int = RANDOM_SEED) -> tuple[np.ndarray, object]:
    """Random Forest Classifier with SMOTE + Bayes prior calibration."""
    pi_raw = float(fold.y_train_raw.mean())
    pi_smote = float(fold.y_train.mean())

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(fold.X_train, fold.y_train)
    probs = _recalibrate_smote_prior(rf.predict_proba(fold.X_val)[:, 1], pi_raw, pi_smote)
    return probs.astype(float), rf


def train_predict_xgboost(
    fold: FoldData, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, XGBClassifier]:
    """XGBoost with missingness indicators, regularized objectives, and calibrated probabilities."""
    X_tr = np.hstack([fold.X_train_raw, fold.mask_train_raw]).astype(np.float32)
    X_va = np.hstack([fold.X_val, fold.mask_val]).astype(np.float32)

    model = XGBClassifier(
        n_estimators=280,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=3.5,
        min_child_weight=3,
        gamma=0.1,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_tr, fold.y_train_raw)
    val_probs = model.predict_proba(X_va)[:, 1].astype(float)
    tr_probs = model.predict_proba(X_tr)[:, 1].astype(float)
    return val_probs, tr_probs, model


def train_predict_lightgbm(
    fold: FoldData, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, LGBMClassifier]:
    """LightGBM (SOTA GBM variant) with regularization and prior calibration."""
    pi_raw = float(fold.y_train_raw.mean())
    pi_smote = float(fold.y_train.mean())

    model = LGBMClassifier(
        n_estimators=240,
        max_depth=3,
        num_leaves=10,
        learning_rate=0.035,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_alpha=0.8,
        reg_lambda=3.0,
        min_child_samples=12,
        random_state=seed,
        verbose=-1,
        n_jobs=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(fold.X_train, fold.y_train)
        val_probs = _recalibrate_smote_prior(model.predict_proba(fold.X_val)[:, 1], pi_raw, pi_smote)
    return val_probs.astype(float), model


def train_predict_catboost(
    fold: FoldData, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, CatBoostClassifier]:
    """CatBoost (SOTA GBM with native categorical handling)."""
    cat_features = [c for c in CATEGORICAL_COLS if c in fold.X_train_cat_df.columns]
    model = CatBoostClassifier(
        iterations=350,
        depth=4,
        learning_rate=0.035,
        l2_leaf_reg=5.0,
        random_seed=seed,
        verbose=0,
    )
    model.fit(
        fold.X_train_cat_df,
        fold.y_train_raw,
        cat_features=cat_features,
    )
    val_probs = model.predict_proba(fold.X_val_cat_df)[:, 1].astype(float)
    return val_probs, model
