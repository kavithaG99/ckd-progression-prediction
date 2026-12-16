"""Unified, leak-free preprocessing pipeline matching Paper Section IV-B.

Implements:
  1. Missingness indicator mask vectors (for DL & tree models)
  2. Mode imputation + One-Hot Encoding for categorical features
  3. MICE (Multiple Imputation by Chained Equations) for numeric features
  4. IQR outlier detection and Winsorization (fit strictly on training fold)
  5. Z-score standardization (fit strictly on training fold)
  6. Clinical domain interaction features (anemia/electrolyte/comorbidity indices)
  7. SMOTE oversampling strictly inside training folds (zero data leakage)
  8. Structured temporal panel sequence tensor builder (for LSTM, TCN, Transformer)
  9. Patient-similarity k-NN graph builder (for GNN)
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

from src.config import CATEGORICAL_COLS, CLINICAL_PANELS, NUMERIC_COLS, RANDOM_SEED


@dataclass
class FoldData:
    """Transformed training and validation tensors for a single CV fold."""

    X_train: np.ndarray              # Standard scaled + OHE tabular matrix (SMOTE applied if enabled)
    y_train: np.ndarray
    X_train_raw: np.ndarray          # Pre-SMOTE training tabular matrix (for survival & GNN transductive graph)
    y_train_raw: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    mask_train: np.ndarray           # Missingness mask (SMOTE-aligned)
    mask_train_raw: np.ndarray       # Missingness mask (pre-SMOTE)
    mask_val: np.ndarray
    seq_train: np.ndarray            # (N_train, T, D_panel) temporal biomarker sequences
    seq_train_raw: np.ndarray        # (N_train_raw, T, D_panel)
    seq_val: np.ndarray              # (N_val, T, D_panel)
    X_train_cat_df: pd.DataFrame     # Pre-OHE dataframe with clean categoricals for CatBoost
    X_val_cat_df: pd.DataFrame
    feature_names: list[str]
    num_dim: int
    time_train_raw: np.ndarray
    event_train_raw: np.ndarray
    time_val: np.ndarray
    event_val: np.ndarray


class UnifiedCKDPreprocessor:
    """Fit-on-train, transform-on-val preprocessing pipeline (Paper Section IV-B)."""

    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.num_cols = list(NUMERIC_COLS)
        self.cat_cols = list(CATEGORICAL_COLS)
        self.cat_modes_: dict[str, str] = {}
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.mice_ = IterativeImputer(
            random_state=random_state,
            max_iter=20,
            initial_strategy="median",
        )
        self.iqr_bounds_: dict[int, tuple[float, float]] = {}
        self.scaler_ = StandardScaler()
        self.eng_scaler_ = StandardScaler()
        self.feature_names_: list[str] = []
        self.panel_col_indices_: list[list[int]] = []
        self.panel_max_dim_: int = 0

    def _compute_missing_mask(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.num_cols + self.cat_cols].isna().astype(np.float32).to_numpy()

    def _engineer_clinical_features(
        self,
        num_imputed: np.ndarray,
        cat_filled_df: pd.DataFrame,
        missing_mask: np.ndarray,
    ) -> tuple[np.ndarray, list[str]]:
        """Create domain-informed clinical summary features described in Section III-A.

        Captures comorbidity burden, anemia severity index, electrolyte imbalance,
        and lab missingness rate without leaking target variables.
        """
        idx = {c: i for i, c in enumerate(self.num_cols)}
        hemo = num_imputed[:, idx["hemo"]]
        pcv = num_imputed[:, idx["pcv"]]
        rc = num_imputed[:, idx["rc"]]
        al = num_imputed[:, idx["al"]]
        sg = num_imputed[:, idx["sg"]]
        sod = num_imputed[:, idx["sod"]]
        pot = num_imputed[:, idx["pot"]]
        bp = num_imputed[:, idx["bp"]]
        age = num_imputed[:, idx["age"]]
        bgr = num_imputed[:, idx["bgr"]]

        # Clinical composite indicators
        anemia_index = (14.0 - hemo) / 4.0 + (42.0 - pcv) / 10.0 + (4.8 - rc)
        albumin_sg_ratio = al / np.clip(sg - 1.0, 0.004, 0.03)
        electrolyte_ratio = pot / np.clip(sod, 110.0, 160.0)
        cardio_metabolic = (bp / 80.0) * (age / 50.0) + (bgr / 150.0)

        comorb_count = (
            (cat_filled_df["htn"] == "yes").astype(float)
            + (cat_filled_df["dm"] == "yes").astype(float)
            + (cat_filled_df["cad"] == "yes").astype(float)
            + (cat_filled_df["pe"] == "yes").astype(float)
            + (cat_filled_df["ane"] == "yes").astype(float)
            + (cat_filled_df["appet"] == "poor").astype(float)
        ).to_numpy(dtype=float)

        missing_rate = missing_mask.mean(axis=1)

        eng = np.column_stack([
            anemia_index,
            albumin_sg_ratio,
            electrolyte_ratio,
            cardio_metabolic,
            comorb_count,
            missing_rate,
        ])
        eng_names = [
            "anemia_severity_idx",
            "albumin_sg_ratio",
            "electrolyte_k_na_ratio",
            "cardiometabolic_load",
            "comorbidity_burden",
            "lab_missing_rate",
        ]
        return eng, eng_names

    def fit(self, X_df: pd.DataFrame) -> "UnifiedCKDPreprocessor":
        X = X_df.copy()
        mask = self._compute_missing_mask(X)

        # 1. Categorical mode imputation + OHE
        X_cat = X[self.cat_cols].copy()
        for col in self.cat_cols:
            mode_series = X_cat[col].mode(dropna=True)
            mode_val = str(mode_series.iloc[0]) if len(mode_series) > 0 else "unknown"
            self.cat_modes_[col] = mode_val
            X_cat[col] = X_cat[col].fillna(mode_val).astype(str)
        self.ohe_.fit(X_cat)

        # 2. MICE imputation on continuous variables
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            num_imp = self.mice_.fit_transform(X[self.num_cols].to_numpy(dtype=float))

        # 3. IQR Winsorization bounds (1.5 * IQR)
        for j in range(num_imp.shape[1]):
            q1, q3 = np.percentile(num_imp[:, j], [25, 75])
            iqr = max(q3 - q1, 1e-6)
            self.iqr_bounds_[j] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        num_win = self._apply_winsorize(num_imp)

        # 4. Z-score standardization
        self.scaler_.fit(num_win)

        # 5. Clinical engineered features scaler
        eng, eng_names = self._engineer_clinical_features(num_win, X_cat, mask)
        self.eng_scaler_.fit(eng)

        ohe_names = list(self.ohe_.get_feature_names_out(self.cat_cols))
        self.feature_names_ = list(self.num_cols) + ohe_names + eng_names

        # Precompute clinical panel index map for sequential models (LSTM, TCN, Transformer)
        self.panel_col_indices_ = []
        for panel_vars in CLINICAL_PANELS:
            idxs = []
            for var in panel_vars:
                if var in self.num_cols:
                    idxs.append(self.feature_names_.index(var))
                else:
                    for k, fname in enumerate(self.feature_names_):
                        if fname.startswith(f"{var}_"):
                            idxs.append(k)
            self.panel_col_indices_.append(idxs)
        # Append final panel for composite engineered progression indices
        eng_start = len(self.num_cols) + len(ohe_names)
        self.panel_col_indices_.append(list(range(eng_start, len(self.feature_names_))))
        self.panel_max_dim_ = max(len(p) for p in self.panel_col_indices_)
        return self

    def _apply_winsorize(self, num_arr: np.ndarray) -> np.ndarray:
        out = num_arr.copy()
        for j, (lo, hi) in self.iqr_bounds_.items():
            out[:, j] = np.clip(out[:, j], lo, hi)
        return out

    def transform(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Return (scaled_feature_matrix, missingness_mask, catboost_df)."""
        X = X_df.copy()
        mask = self._compute_missing_mask(X)

        X_cat = X[self.cat_cols].copy()
        for col in self.cat_cols:
            X_cat[col] = X_cat[col].fillna(self.cat_modes_[col]).astype(str)
        cat_ohe = self.ohe_.transform(X_cat)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            num_imp = self.mice_.transform(X[self.num_cols].to_numpy(dtype=float))
        num_win = self._apply_winsorize(num_imp)
        num_scaled = self.scaler_.transform(num_win)

        eng, eng_names = self._engineer_clinical_features(num_win, X_cat, mask)
        eng_scaled = self.eng_scaler_.transform(eng)

        X_mat = np.hstack([num_scaled, cat_ohe, eng_scaled]).astype(np.float32)

        # Clean DataFrame for CatBoost native categorical handling
        cb_df = pd.DataFrame(num_scaled, columns=self.num_cols, index=X.index)
        for col in self.cat_cols:
            cb_df[col] = X_cat[col].astype(str)
        for i, ename in enumerate(eng_names):
            cb_df[ename] = eng_scaled[:, i]

        return X_mat, mask, cb_df

    def build_temporal_sequences(self, X_mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Convert tabular clinical biomarkers + missingness into ordered multi-panel sequences.

        Shape: (N, T=7 clinical panels, D=panel_max_dim + 2)
        Each step includes panel feature values + mean panel missingness + normalized step index,
        enabling Bi-LSTM, TCN, and Transformer encoders to attend across clinical domains.
        """
        n_samples = X_mat.shape[0]
        n_steps = len(self.panel_col_indices_)
        feat_dim = self.panel_max_dim_ + 2
        seq = np.zeros((n_samples, n_steps, feat_dim), dtype=np.float32)

        overall_miss = mask.mean(axis=1)
        for t, idxs in enumerate(self.panel_col_indices_):
            width = len(idxs)
            seq[:, t, :width] = X_mat[:, idxs]
            seq[:, t, self.panel_max_dim_] = overall_miss
            seq[:, t, self.panel_max_dim_ + 1] = float(t) / max(n_steps - 1, 1)

        return seq

    def prepare_fold(
        self,
        X_train_df: pd.DataFrame,
        y_train: np.ndarray,
        time_train: np.ndarray,
        event_train: np.ndarray,
        X_val_df: pd.DataFrame,
        y_val: np.ndarray,
        time_val: np.ndarray,
        event_val: np.ndarray,
        use_smote: bool = True,
    ) -> FoldData:
        """Fit on train fold, transform both folds, apply SMOTE inside train fold only."""
        self.fit(X_train_df)
        X_tr_raw, mask_tr_raw, cb_tr_df = self.transform(X_train_df)
        X_va, mask_va, cb_va_df = self.transform(X_val_df)

        if use_smote and np.sum(y_train == 1) >= 6:
            smote = SMOTE(
                sampling_strategy=0.75,
                k_neighbors=5,
                random_state=self.random_state,
            )
            # Concatenate features + missingness mask so SMOTE preserves mask alignment
            combined = np.hstack([X_tr_raw, mask_tr_raw])
            comb_res, y_tr_res = smote.fit_resample(combined, y_train)
            feat_dim = X_tr_raw.shape[1]
            X_tr = comb_res[:, :feat_dim].astype(np.float32)
            mask_tr = np.clip(np.round(comb_res[:, feat_dim:]), 0.0, 1.0).astype(np.float32)
        else:
            X_tr = X_tr_raw.copy()
            mask_tr = mask_tr_raw.copy()
            y_tr_res = y_train.copy()

        seq_tr = self.build_temporal_sequences(X_tr, mask_tr)
        seq_tr_raw = self.build_temporal_sequences(X_tr_raw, mask_tr_raw)
        seq_va = self.build_temporal_sequences(X_va, mask_va)

        return FoldData(
            X_train=X_tr,
            y_train=y_tr_res.astype(int),
            X_train_raw=X_tr_raw,
            y_train_raw=y_train.astype(int),
            X_val=X_va,
            y_val=y_val.astype(int),
            mask_train=mask_tr,
            mask_train_raw=mask_tr_raw,
            mask_val=mask_va,
            seq_train=seq_tr,
            seq_train_raw=seq_tr_raw,
            seq_val=seq_va,
            X_train_cat_df=cb_tr_df,
            X_val_cat_df=cb_va_df,
            feature_names=list(self.feature_names_),
            num_dim=len(self.num_cols),
            time_train_raw=time_train.astype(float),
            event_train_raw=event_train.astype(int),
            time_val=time_val.astype(float),
            event_val=event_val.astype(int),
        )


def build_patient_similarity_adjacency(X_all: np.ndarray, k: int = 8) -> np.ndarray:
    """Build normalized symmetric k-NN patient similarity adjacency matrix A_hat for GNN.

    Uses Gaussian cosine/Euclidean affinity over clinical feature vectors.
    """
    n = X_all.shape[0]
    # Pairwise squared Euclidean distances
    sq_norms = np.sum(X_all ** 2, axis=1, keepdims=True)
    dists_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (X_all @ X_all.T), 0.0)
    sigma = float(np.median(np.sqrt(dists_sq[dists_sq > 0]))) + 1e-6
    sim = np.exp(-dists_sq / (2.0 * sigma * sigma))

    # Keep top-k neighbors per patient (+ self-loop)
    adj = np.zeros((n, n), dtype=np.float32)
    k_eff = min(k, n - 1)
    for i in range(n):
        nbrs = np.argsort(sim[i])[-(k_eff + 1):]
        adj[i, nbrs] = sim[i, nbrs]

    # Symmetrize & add self-loops
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 1.0)

    # Symmetric normalization: D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    adj_norm = (deg_inv_sqrt[:, None] * adj) * deg_inv_sqrt[None, :]
    return adj_norm.astype(np.float32)
