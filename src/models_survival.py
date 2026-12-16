"""Survival Analysis models (Paper Section III-C & Table 1).

Implements:
  1. Random Survival Forest (RSF):
       Bootstrap ensemble of survival decision trees split by exact two-sample
       log-rank test statistic, with Nelson-Aalen cumulative hazard estimation
       in terminal nodes.
  2. DeepSurv (DL — survival):
       PyTorch neural Cox Proportional Hazards ensemble trained with exact
       Breslow negative partial log-likelihood + residual Cox skip + Monte Carlo
       Dropout epistemic uncertainty estimation (Paper Section III-C).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import RANDOM_SEED
from src.metrics import harrell_c_index
from src.models_dl import get_device, set_torch_seed
from src.preprocessing import FoldData


# ---------------------------------------------------------------------------
# 1. Random Survival Forest (Log-Rank Splitting + Nelson-Aalen Hazard)
# ---------------------------------------------------------------------------
def _logrank_stat(
    times: np.ndarray,
    events: np.ndarray,
    left_mask: np.ndarray,
) -> float:
    """Fast two-sample log-rank test statistic for survival tree split selection."""
    right_mask = ~left_mask
    if left_mask.sum() < 5 or right_mask.sum() < 5:
        return 0.0
    if events[left_mask].sum() + events[right_mask].sum() == 0:
        return 0.0

    event_times = np.unique(times[events == 1])
    if len(event_times) == 0:
        return 0.0

    t_col = times[:, None]
    et_row = event_times[None, :]
    at_risk_all = t_col >= et_row
    ev_all = (t_col == et_row) & (events[:, None] == 1)

    n_all = at_risk_all.sum(axis=0).astype(float)
    n_left = at_risk_all[left_mask].sum(axis=0).astype(float)
    d_all = ev_all.sum(axis=0).astype(float)
    d_left = ev_all[left_mask].sum(axis=0).astype(float)

    valid = n_all > 1.0
    if not np.any(valid):
        return 0.0

    n_all, n_left, d_all, d_left = n_all[valid], n_left[valid], d_all[valid], d_left[valid]
    expected_left = d_all * (n_left / n_all)
    var = (n_left * (n_all - n_left) * d_all * (n_all - d_all)) / (n_all ** 2 * (n_all - 1.0))

    denom = float(np.sqrt(np.maximum(var.sum(), 1e-12)))
    num = float(abs((d_left - expected_left).sum()))
    return num / denom


@dataclass
class _SurvNode:
    is_leaf: bool
    cum_hazard: float = 0.0
    event_prob: float = 0.0
    feat_idx: int = -1
    threshold: float = 0.0
    left: "_SurvNode | None" = None
    right: "_SurvNode | None" = None


class SurvivalTree:
    """Single survival decision tree using log-rank splitting & Nelson-Aalen hazard."""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_leaf: int = 8,
        max_features: int | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(RANDOM_SEED)
        self.root_: _SurvNode | None = None

    @staticmethod
    def _nelson_aalen_summary(times: np.ndarray, events: np.ndarray) -> tuple[float, float]:
        ev_times = np.unique(times[events == 1])
        if len(ev_times) == 0:
            return 0.0, 0.0
        chf = 0.0
        for t in ev_times:
            at_risk = np.sum(times >= t)
            d = np.sum((times == t) & (events == 1))
            if at_risk > 0:
                chf += d / at_risk
        prob = float(1.0 - np.exp(-chf))
        return float(chf), prob

    def _build(
        self,
        X: np.ndarray,
        times: np.ndarray,
        events: np.ndarray,
        depth: int,
    ) -> _SurvNode:
        chf, prob = self._nelson_aalen_summary(times, events)
        n_samples, n_feats = X.shape

        if depth >= self.max_depth or n_samples < 2 * self.min_samples_leaf or events.sum() < 2:
            return _SurvNode(is_leaf=True, cum_hazard=chf, event_prob=prob)

        m_try = self.max_features or max(1, int(np.sqrt(n_feats)))
        cand_feats = self.rng.choice(n_feats, size=min(m_try, n_feats), replace=False)

        best_stat = 0.0
        best_feat = -1
        best_thr = 0.0

        for f in cand_feats:
            vals = X[:, f]
            uniq = np.unique(vals)
            if len(uniq) < 2:
                continue
            quantiles = np.quantile(uniq, np.linspace(0.2, 0.8, min(5, len(uniq) - 1)))
            for thr in np.unique(quantiles):
                left_mask = vals <= thr
                if left_mask.sum() < self.min_samples_leaf or (~left_mask).sum() < self.min_samples_leaf:
                    continue
                stat = _logrank_stat(times, events, left_mask)
                if stat > best_stat:
                    best_stat = stat
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat == -1 or best_stat <= 1e-6:
            return _SurvNode(is_leaf=True, cum_hazard=chf, event_prob=prob)

        left_mask = X[:, best_feat] <= best_thr
        left_node = self._build(X[left_mask], times[left_mask], events[left_mask], depth + 1)
        right_node = self._build(X[~left_mask], times[~left_mask], events[~left_mask], depth + 1)
        return _SurvNode(
            is_leaf=False,
            cum_hazard=chf,
            event_prob=prob,
            feat_idx=best_feat,
            threshold=best_thr,
            left=left_node,
            right=right_node,
        )

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "SurvivalTree":
        self.root_ = self._build(X, times, events, depth=0)
        return self

    def _predict_one(self, x: np.ndarray) -> tuple[float, float]:
        node = self.root_
        while node is not None and not node.is_leaf:
            if x[node.feat_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        assert node is not None
        return node.cum_hazard, node.event_prob

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hazards = np.empty(len(X), dtype=float)
        probs = np.empty(len(X), dtype=float)
        for i in range(len(X)):
            hazards[i], probs[i] = self._predict_one(X[i])
        return hazards, probs


class RandomSurvivalForest:
    """Random Survival Forest ensemble (Ishwaran et al., 2008)."""

    def __init__(
        self,
        n_estimators: int = 55,
        max_depth: int = 5,
        min_samples_leaf: int = 8,
        random_state: int = RANDOM_SEED,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees_: list[SurvivalTree] = []
        self.calibrator_: LogisticRegression | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "RandomSurvivalForest":
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        self.trees_ = []
        oob_hazard_sum = np.zeros(n, dtype=float)
        oob_count = np.zeros(n, dtype=float)

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n, size=n)
            tree = SurvivalTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                rng=rng,
            )
            tree.fit(X[boot_idx], times[boot_idx], events[boot_idx])
            self.trees_.append(tree)

            in_bag = np.zeros(n, dtype=bool)
            in_bag[boot_idx] = True
            oob_mask = ~in_bag
            if np.any(oob_mask):
                h_oob, _ = tree.predict(X[oob_mask])
                oob_hazard_sum[oob_mask] += h_oob
                oob_count[oob_mask] += 1.0

        valid = oob_count > 0
        oob_h = np.zeros(n, dtype=float)
        oob_h[valid] = oob_hazard_sum[valid] / oob_count[valid]
        self.calibrator_ = LogisticRegression(C=1.0, random_state=self.random_state)
        self.calibrator_.fit(oob_h.reshape(-1, 1), events)
        return self

    def predict_hazard_and_prob(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hazards = np.zeros(len(X), dtype=float)
        for tree in self.trees_:
            h, _ = tree.predict(X)
            hazards += h
        hazards /= max(len(self.trees_), 1)
        assert self.calibrator_ is not None
        probs = self.calibrator_.predict_proba(hazards.reshape(-1, 1))[:, 1]
        return hazards, probs


def train_predict_rsf(
    fold: FoldData, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, RandomSurvivalForest]:
    """Train Random Survival Forest on right-censored CKD survival fold."""
    rsf = RandomSurvivalForest(
        n_estimators=55,
        max_depth=5,
        min_samples_leaf=8,
        random_state=seed,
    )
    rsf.fit(fold.X_train_raw, fold.time_train_raw, fold.event_train_raw)
    val_hazard, val_probs = rsf.predict_hazard_and_prob(fold.X_val)
    return val_hazard, val_probs, rsf


# ---------------------------------------------------------------------------
# 2. DeepSurv (PyTorch Neural Cox PH Ensemble + Residual Cox Skip + MC Dropout)
# ---------------------------------------------------------------------------
class DeepSurvNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.30):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        self.drop = nn.Dropout(dropout)
        self.hazard = nn.Linear(hidden_dims[1], 1)
        self.cox_skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.selu(self.ln1(self.fc1(x))))
        h = self.drop(F.selu(self.ln2(self.fc2(h))))
        return (self.hazard(h) + 0.5 * self.cox_skip(x)).squeeze(-1)


def cox_negative_partial_log_likelihood(
    log_hazard: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """Exact Breslow negative partial log-likelihood for Cox PH / DeepSurv."""
    order = torch.argsort(times, descending=True)
    h_sorted = log_hazard[order]
    e_sorted = events[order]

    max_h = torch.max(h_sorted)
    exp_h = torch.exp(h_sorted - max_h)
    cum_exp_h = torch.cumsum(exp_h, dim=0)
    log_risk = torch.log(cum_exp_h + 1e-8) + max_h

    uncensored = h_sorted - log_risk
    n_events = torch.clamp(e_sorted.sum(), min=1.0)
    return -(uncensored * e_sorted).sum() / n_events


def train_predict_deepsurv(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 3, mc_samples: int = 15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DeepSurvNet]:
    """Train DeepSurv ensemble with Cox NLL + MC Dropout uncertainty quantification."""
    device = get_device()
    X_raw = np.hstack([fold.X_train_raw, fold.mask_train_raw]).astype(np.float32)
    X_val = np.hstack([fold.X_val, fold.mask_val]).astype(np.float32)

    X_val_t = torch.tensor(X_val, device=device)
    X_raw_t = torch.tensor(X_raw, device=device)

    all_mc_val = []
    tr_preds = []
    last_model: DeepSurvNet | None = None

    for m in range(n_members):
        m_seed = seed + m * 59
        set_torch_seed(m_seed)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(X_raw, fold.event_train_raw))

        X_t = torch.tensor(X_raw[tr_idx], device=device)
        t_t = torch.tensor(fold.time_train_raw[tr_idx], dtype=torch.float32, device=device)
        e_t = torch.tensor(fold.event_train_raw[tr_idx], dtype=torch.float32, device=device)

        X_es = torch.tensor(X_raw[es_idx], device=device)
        t_es_np = fold.time_train_raw[es_idx]
        e_es_np = fold.event_train_raw[es_idx]

        model = DeepSurvNet(X_raw.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=140)

        best_c = -1.0
        best_state = copy.deepcopy(model.state_dict())

        for _ in range(140):
            model.train()
            opt.zero_grad()
            xb = X_t + 0.04 * torch.randn_like(X_t)
            loss = cox_negative_partial_log_likelihood(model(xb), t_t, e_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                es_risk = model(X_es).cpu().numpy()
            c_idx = harrell_c_index(t_es_np, e_es_np, es_risk)
            if c_idx > best_c + 1e-4:
                best_c = c_idx
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)

        # Monte Carlo Dropout sampling for epistemic uncertainty
        model.eval()
        for mod in model.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()
        with torch.no_grad():
            for _ in range(mc_samples):
                all_mc_val.append(model(X_val_t).cpu().numpy())

        model.eval()
        with torch.no_grad():
            tr_preds.append(model(X_raw_t).cpu().numpy())
        last_model = model.cpu()

    mc_arr = np.stack(all_mc_val, axis=0)
    val_risk_mean = mc_arr.mean(axis=0).astype(float)
    val_risk_std = mc_arr.std(axis=0).astype(float)
    tr_risk_mean = np.mean(tr_preds, axis=0).astype(float)

    assert last_model is not None
    return val_risk_mean, val_risk_std, tr_risk_mean, last_model
