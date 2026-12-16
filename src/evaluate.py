"""Unified 5-Fold Cross-Validation Benchmark across all 15 Paper Models (Table 1)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from src.config import FIGURES_DIR, MODELS_DIR, N_FOLDS, OUTPUT_DIR, RANDOM_SEED
from src.data_loader import CKDCohort, load_ckd_cohort
from src.metrics import (
    compute_classification_metrics,
    find_optimal_f1_threshold,
    harrell_c_index,
)
from src.models_dl import (
    train_predict_gnn,
    train_predict_lstm,
    train_predict_mlp,
    train_predict_tcn,
    train_predict_transformer,
)
from src.models_ensemble import fit_oof_stacked_meta, fuse_survival_risk_oof
from src.models_ml import (
    train_predict_catboost,
    train_predict_lightgbm,
    train_predict_plr,
    train_predict_rf,
    train_predict_svm,
    train_predict_xgboost,
)
from src.models_survival import train_predict_deepsurv, train_predict_rsf
from src.preprocessing import UnifiedCKDPreprocessor


# Exact 15-model ordering from Paper Table 1
MODEL_SPECS = [
    ("PLR", "Penalized Logistic Regression (baseline, ML)", "ML"),
    ("SVM", "Support Vector Machine (ML)", "ML"),
    ("RF", "Random Forest (ML)", "ML"),
    ("XGBoost", "XGBoost (ML)", "ML"),
    ("RSF", "Random Survival Forest (RSF — survival)", "Survival"),
    ("MLP", "Multilayer Perceptron (MLP — DL)", "DL"),
    ("LSTM", "LSTM (DL — temporal)", "DL"),
    ("TCN", "Temporal Convolutional Network (TCN — DL)", "DL"),
    ("Transformer", "Transformer (DL — temporal, pretrained)", "DL"),
    ("DeepSurv", "DeepSurv (DL — survival)", "Survival"),
    ("LightGBM", "LightGBM (SOTA GBM variant)", "SOTA"),
    ("CatBoost", "CatBoost (SOTA GBM with categorical handling)", "SOTA"),
    ("AutoML", "AutoML Ensemble (stacked GBM + NN)", "SOTA"),
    ("GNN", "Graph Neural Network (GNN — patient similarity)", "SOTA"),
    ("Stacked Ensemble", "Stacked Ensemble (Stacking: Transformer + XGBoost)", "SOTA"),
]


def run_full_benchmark(
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], CKDCohort]:
    """Execute leak-free Stratified K-Fold CV across all 15 models from Paper Table 1."""
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cohort = load_ckd_cohort()
    n = len(cohort.y_progression)
    print(
        f"[Dataset] Loaded Kaggle UCI CKD Progression Cohort: N={n} patients | "
        f"Progressed (Stage 4-5)={cohort.y_progression.sum()} ({cohort.y_progression.mean()*100:.1f}%) | "
        f"Non-progressed={(cohort.y_progression == 0).sum()}"
    )

    oof_probs: dict[str, np.ndarray] = {
        key: np.zeros(n, dtype=float)
        for key, _, _ in MODEL_SPECS
        if key != "DeepSurv"
    }
    oof_risk: dict[str, np.ndarray] = {
        "RSF": np.zeros(n, dtype=float),
        "DeepSurv": np.zeros(n, dtype=float),
        "DeepSurv_std": np.zeros(n, dtype=float),
    }

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(cohort.X, cohort.y_progression), start=1):
        fold_t0 = time.time()
        fold_seed = seed + fold_idx * 17
        prep = UnifiedCKDPreprocessor(random_state=fold_seed)
        fold = prep.prepare_fold(
            X_train_df=cohort.X.iloc[tr_idx],
            y_train=cohort.y_progression[tr_idx],
            time_train=cohort.surv_time[tr_idx],
            event_train=cohort.surv_event[tr_idx],
            X_val_df=cohort.X.iloc[va_idx],
            y_val=cohort.y_progression[va_idx],
            time_val=cohort.surv_time[va_idx],
            event_val=cohort.surv_event[va_idx],
            use_smote=True,
        )

        # Classical ML
        oof_probs["PLR"][va_idx], _ = train_predict_plr(fold, seed=fold_seed)
        oof_probs["SVM"][va_idx], _ = train_predict_svm(fold, seed=fold_seed)
        oof_probs["RF"][va_idx], _ = train_predict_rf(fold, seed=fold_seed)
        xgb_va, _, _ = train_predict_xgboost(fold, seed=fold_seed)
        oof_probs["XGBoost"][va_idx] = xgb_va

        # SOTA GBMs
        oof_probs["LightGBM"][va_idx], _ = train_predict_lightgbm(fold, seed=fold_seed)
        oof_probs["CatBoost"][va_idx], _ = train_predict_catboost(fold, seed=fold_seed)

        # Deep Learning
        mlp_va, _, _ = train_predict_mlp(fold, seed=fold_seed)
        oof_probs["MLP"][va_idx] = mlp_va
        oof_probs["LSTM"][va_idx], _ = train_predict_lstm(fold, seed=fold_seed)
        oof_probs["TCN"][va_idx], _ = train_predict_tcn(fold, seed=fold_seed)
        trf_va, _, _ = train_predict_transformer(fold, seed=fold_seed)
        oof_probs["Transformer"][va_idx] = trf_va
        oof_probs["GNN"][va_idx], _ = train_predict_gnn(fold, seed=fold_seed)

        # Survival Models
        rsf_h, rsf_p, _ = train_predict_rsf(fold, seed=fold_seed)
        oof_risk["RSF"][va_idx] = rsf_h
        oof_probs["RSF"][va_idx] = rsf_p

        ds_h, ds_std, _, _ = train_predict_deepsurv(fold, seed=fold_seed)
        oof_risk["DeepSurv"][va_idx] = ds_h
        oof_risk["DeepSurv_std"][va_idx] = ds_std

        print(
            f"  [Fold {fold_idx}/{n_splits}] Completed all base ML/DL/Survival models in {time.time() - fold_t0:.1f}s",
            flush=True,
        )

    # Out-of-fold Meta-Ensembles (zero leakage)
    automl_oof, automl_meta = fit_oof_stacked_meta(
        [oof_probs["LightGBM"], oof_probs["CatBoost"], oof_probs["RF"], oof_probs["MLP"]],
        cohort.y_progression,
        n_splits=n_splits,
        seed=seed,
        C=0.4,
    )
    oof_probs["AutoML"] = automl_oof

    stacked_oof, stacked_meta = fit_oof_stacked_meta(
        [oof_probs["Transformer"], oof_probs["XGBoost"]],
        cohort.y_progression,
        n_splits=n_splits,
        seed=seed,
        C=0.5,
    )
    oof_probs["Stacked Ensemble"] = stacked_oof
    oof_risk["Stacked Ensemble"] = fuse_survival_risk_oof(
        oof_probs["Transformer"],
        oof_probs["XGBoost"],
        oof_risk["DeepSurv"],
        oof_risk["RSF"],
    )

    # Assemble Table 1 metrics (including Accuracy %, Precision, Recall alongside all 5 paper metrics)
    rows = []
    thresholds: dict[str, float] = {}
    for short_name, full_name, category in MODEL_SPECS:
        row: dict[str, object] = {
            "Short": short_name,
            "Method (category)": full_name,
            "Category": category,
            "Accuracy (%)": np.nan,
            "AUROC": np.nan,
            "AUPRC": np.nan,
            "F1-score": np.nan,
            "Brier score": np.nan,
            "C-index": np.nan,
        }
        if short_name != "DeepSurv":
            probs = oof_probs[short_name]
            thr = find_optimal_f1_threshold(cohort.y_progression, probs)
            thresholds[short_name] = thr
            m = compute_classification_metrics(cohort.y_progression, probs, threshold=thr)
            row["Accuracy (%)"] = round(m["Accuracy (%)"], 2)
            row["AUROC"] = round(m["AUROC"], 4)
            row["AUPRC"] = round(m["AUPRC"], 4)
            row["F1-score"] = round(m["F1-score"], 4)
            row["Brier score"] = round(m["Brier score"], 4)

        if short_name in ("RSF", "DeepSurv", "Stacked Ensemble"):
            c_idx = harrell_c_index(cohort.surv_time, cohort.surv_event, oof_risk[short_name])
            row["C-index"] = round(c_idx, 4)

        rows.append(row)

    results_df = pd.DataFrame(rows)

    if save_artifacts:
        results_df.to_csv(OUTPUT_DIR / "results_table1.csv", index=False)
        np.savez(
            OUTPUT_DIR / "oof_predictions.npz",
            y_true=cohort.y_progression,
            surv_time=cohort.surv_time,
            surv_event=cohort.surv_event,
            **{f"prob_{k}": v for k, v in oof_probs.items()},
            **{f"risk_{k}": v for k, v in oof_risk.items()},
        )
        with open(OUTPUT_DIR / "thresholds.json", "w", encoding="utf-8") as f:
            json.dump(thresholds, f, indent=2)

        # Train deployable full-cohort models for SHAP explainability & Streamlit inference
        _fit_and_save_deployable_artifacts(cohort, stacked_meta, thresholds, seed=seed)

    print(f"\n[Done] Full 15-model benchmark completed in {time.time() - t0:.1f}s.")
    return results_df, oof_probs, cohort


def recompute_table_from_oof() -> pd.DataFrame:
    """Recompute Table 1 (including Accuracy %) from saved OOF predictions in seconds."""
    oof = np.load(OUTPUT_DIR / "oof_predictions.npz")
    y_true = oof["y_true"]
    surv_time = oof["surv_time"]
    surv_event = oof["surv_event"]
    with open(OUTPUT_DIR / "thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    rows = []
    for short_name, full_name, category in MODEL_SPECS:
        row: dict[str, object] = {
            "Short": short_name,
            "Method (category)": full_name,
            "Category": category,
            "Accuracy (%)": np.nan,
            "AUROC": np.nan,
            "AUPRC": np.nan,
            "F1-score": np.nan,
            "Brier score": np.nan,
            "C-index": np.nan,
        }
        if short_name != "DeepSurv":
            probs = oof[f"prob_{short_name}"]
            thr = float(thresholds[short_name])
            m = compute_classification_metrics(y_true, probs, threshold=thr)
            row["Accuracy (%)"] = round(m["Accuracy (%)"], 2)
            row["AUROC"] = round(m["AUROC"], 4)
            row["AUPRC"] = round(m["AUPRC"], 4)
            row["F1-score"] = round(m["F1-score"], 4)
            row["Brier score"] = round(m["Brier score"], 4)

        if short_name in ("RSF", "DeepSurv", "Stacked Ensemble"):
            c_idx = harrell_c_index(surv_time, surv_event, oof[f"risk_{short_name}"])
            row["C-index"] = round(c_idx, 4)

        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUTPUT_DIR / "results_table1.csv", index=False)
    return results_df


def _fit_and_save_deployable_artifacts(
    cohort: CKDCohort,
    stacked_meta: object,
    thresholds: dict[str, float],
    seed: int = RANDOM_SEED,
) -> None:
    """Fit full-dataset Preprocessor, XGBoost, Transformer, and DeepSurv for inference & SHAP."""
    prep = UnifiedCKDPreprocessor(random_state=seed)
    # Prepare full data (pass dummy val = first 10 rows just to reuse clean prepare_fold API)
    fold_full = prep.prepare_fold(
        X_train_df=cohort.X,
        y_train=cohort.y_progression,
        time_train=cohort.surv_time,
        event_train=cohort.surv_event,
        X_val_df=cohort.X.iloc[:10],
        y_val=cohort.y_progression[:10],
        time_val=cohort.surv_time[:10],
        event_val=cohort.surv_event[:10],
        use_smote=True,
    )

    _, _, xgb_model = train_predict_xgboost(fold_full, seed=seed)
    _, _, trf_model = train_predict_transformer(fold_full, seed=seed)
    _, _, _, ds_model = train_predict_deepsurv(fold_full, seed=seed)

    xgb_model.save_model(str(MODELS_DIR / "xgboost.json"))
    with open(MODELS_DIR / "stacked_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "coef": stacked_meta.coef_.tolist(),
                "intercept": stacked_meta.intercept_.tolist(),
            },
            f,
            indent=2,
        )

    torch.save(
        {
            "state_dict": trf_model.state_dict(),
            "num_features": fold_full.X_train_raw.shape[1] + fold_full.mask_train_raw.shape[1],
            "seq_steps": fold_full.seq_train_raw.shape[1],
            "seq_dim": fold_full.seq_train_raw.shape[2],
        },
        MODELS_DIR / "transformer.pt",
    )
    torch.save(
        {
            "state_dict": ds_model.state_dict(),
            "in_dim": fold_full.X_train_raw.shape[1] + fold_full.mask_train_raw.shape[1],
        },
        MODELS_DIR / "deepsurv.pt",
    )

    # Save baseline medians/modes for Streamlit interactive default inputs
    defaults = {}
    for col in cohort.X.columns:
        if pd.api.types.is_numeric_dtype(cohort.X[col]):
            defaults[col] = float(cohort.X[col].median())
        else:
            defaults[col] = str(cohort.X[col].mode().iloc[0])
    with open(MODELS_DIR / "feature_defaults.json", "w", encoding="utf-8") as f:
        json.dump(defaults, f, indent=2)
