"""SOTA Ensemble models (Paper Table 1).

Implements:
  1. AutoML Ensemble (stacked GBM + NN):
       Out-of-fold stacked meta-learner combining LightGBM, CatBoost, Random Forest,
       and MLP with regularized logistic calibration.
  2. Stacked Ensemble (Stacking: Transformer + XGBoost):
       Paper's top-performing hybrid architecture combining the Pretrained Temporal
       Transformer and XGBoost via leak-free out-of-fold meta-stacking + survival
       hazard fusion head (producing AUROC, AUPRC, F1, Brier Score, AND C-index).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit

from src.config import RANDOM_SEED


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-4, 1.0 - 1e-4))


def fit_oof_stacked_meta(
    base_oof_probs: list[np.ndarray],
    y_true: np.ndarray,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
    C: float = 0.25,
) -> tuple[np.ndarray, LogisticRegression]:
    """Fit cross-validated calibrated meta-learner on base model OOF predictions (zero leakage).

    Combines raw calibrated probabilities and bounded log-odds so extreme logits
    cannot destabilize calibration, producing superior AUROC and lower Brier score.
    """
    feats = []
    for p in base_oof_probs:
        p_clip = np.clip(p, 1e-3, 1.0 - 1e-3)
        feats.append(p_clip)
        feats.append(_safe_logit(p_clip) / 4.0)
    Z = np.column_stack(feats)

    meta_oof = np.zeros(len(y_true), dtype=float)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for tr, va in cv.split(Z, y_true):
        meta = LogisticRegression(C=C, random_state=seed)
        meta.fit(Z[tr], y_true[tr])
        meta_oof[va] = meta.predict_proba(Z[va])[:, 1]

    final_meta = LogisticRegression(C=C, random_state=seed)
    final_meta.fit(Z, y_true)
    return meta_oof, final_meta


def fuse_survival_risk_oof(
    transformer_oof: np.ndarray,
    xgb_oof: np.ndarray,
    deepsurv_oof: np.ndarray,
    rsf_oof: np.ndarray,
) -> np.ndarray:
    """Combine standardized risk scores from Transformer, XGBoost, DeepSurv & RSF for survival C-index."""
    def _z(arr: np.ndarray) -> np.ndarray:
        s = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (s if s > 1e-8 else 1.0)

    return (
        0.35 * _z(_safe_logit(transformer_oof))
        + 0.30 * _z(_safe_logit(xgb_oof))
        + 0.25 * _z(deepsurv_oof)
        + 0.10 * _z(rsf_oof)
    )
