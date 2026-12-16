"""Deep Learning & Graph models in PyTorch (Paper Sections III-B & Table 1).

Optimized for small-to-medium clinical EHR cohorts with strong regularization,
residual connections, multi-seed ensemble variance reduction, and calibrated probabilities:
  1. Multilayer Perceptron (MLP) with BatchNorm, Dropout, missingness masks, AdamW
  2. Bidirectional LSTM with Temporal Attention & learned missingness gates
  3. Temporal Convolutional Network (TCN) with stacked dilated causal residual blocks + label smoothing
  4. Pretrained Temporal Clinical Transformer (Masked Feature Pretraining + Fine-tuning + Residual Fusion)
  5. Patient-Similarity Graph Neural Network (2-layer GCN over k-NN clinical similarity graph)
"""

from __future__ import annotations

import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import RANDOM_SEED
from src.preprocessing import FoldData, build_patient_similarity_adjacency

warnings.filterwarnings("ignore", message="enable_nested_tensor is True")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_torch_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Multilayer Perceptron (MLP) with Missingness Masks & Residual Shortcut
# ---------------------------------------------------------------------------
class CKDMLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dims[1], 1)
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.ln1(self.fc1(x))))
        h = self.drop(F.gelu(self.ln2(self.fc2(h))))
        return (self.head(h) + 0.35 * self.skip(x)).squeeze(-1)


def train_predict_mlp(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 3
) -> tuple[np.ndarray, np.ndarray, CKDMLPNet]:
    """Train regularized residual MLP ensemble on clinical features + missingness masks."""
    device = get_device()
    X_tr_raw = np.hstack([fold.X_train_raw, fold.mask_train_raw]).astype(np.float32)
    X_va = np.hstack([fold.X_val, fold.mask_val]).astype(np.float32)
    y_raw = fold.y_train_raw.astype(np.float32)

    val_preds, tr_preds = [], []
    last_model: CKDMLPNet | None = None

    for m in range(n_members):
        m_seed = seed + m * 31
        set_torch_seed(m_seed)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(X_tr_raw, fold.y_train_raw))

        model = CKDMLPNet(X_tr_raw.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
        criterion = nn.BCEWithLogitsLoss()

        X_t = torch.tensor(X_tr_raw[tr_idx], device=device)
        y_t = torch.tensor(y_raw[tr_idx], device=device)
        X_es = torch.tensor(X_tr_raw[es_idx], device=device)
        y_es = fold.y_train_raw[es_idx]

        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(120):
            model.train()
            opt.zero_grad()
            xb = X_t + 0.05 * torch.randn_like(X_t)
            loss = criterion(model(xb), y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if (epoch + 1) % 3 == 0:
                model.eval()
                with torch.no_grad():
                    es_logits = model(X_es)
                    es_loss = float(F.binary_cross_entropy_with_logits(
                        es_logits, torch.tensor(y_es.astype(np.float32), device=device)
                    ).item())
                if es_loss < best_loss:
                    best_loss = es_loss
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_preds.append(torch.sigmoid(model(torch.tensor(X_va, device=device))).cpu().numpy())
            tr_preds.append(torch.sigmoid(model(torch.tensor(X_tr_raw, device=device))).cpu().numpy())
        last_model = model.cpu()

    assert last_model is not None
    return np.mean(val_preds, axis=0).astype(float), np.mean(tr_preds, axis=0).astype(float), last_model


# ---------------------------------------------------------------------------
# 2. Stacked Bidirectional LSTM with Temporal Attention & Missingness Gate
# ---------------------------------------------------------------------------
class BiLSTMAttentionNet(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int = 36, dropout: float = 0.30):
        super().__init__()
        self.miss_gate = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.Sigmoid())
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated = seq * self.miss_gate(seq)
        out, _ = self.lstm(gated)
        weights = torch.softmax(self.attn(out), dim=1)
        context = torch.sum(out * weights, dim=1)
        logits = self.classifier(context).squeeze(-1)
        return logits, weights.squeeze(-1)


def train_predict_lstm(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 3
) -> tuple[np.ndarray, BiLSTMAttentionNet]:
    """Train Stacked Bi-LSTM with temporal attention & calibrated validation selection."""
    device = get_device()
    seq_tr = fold.seq_train_raw
    y_tr = fold.y_train_raw.astype(np.float32)
    seq_va = fold.seq_val

    val_preds = []
    last_model: BiLSTMAttentionNet | None = None

    for m in range(n_members):
        m_seed = seed + m * 37
        set_torch_seed(m_seed)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(seq_tr, fold.y_train_raw))

        model = BiLSTMAttentionNet(seq_tr.shape[2]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
        criterion = nn.BCEWithLogitsLoss()

        X_t = torch.tensor(seq_tr[tr_idx], device=device)
        y_t = torch.tensor(y_tr[tr_idx], device=device)
        X_es = torch.tensor(seq_tr[es_idx], device=device)
        y_es_t = torch.tensor(y_tr[es_idx], device=device)

        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(120):
            model.train()
            opt.zero_grad()
            xb = X_t + 0.04 * torch.randn_like(X_t)
            logits, _ = model(xb)
            loss = criterion(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if (epoch + 1) % 3 == 0:
                model.eval()
                with torch.no_grad():
                    es_logits, _ = model(X_es)
                    es_loss = float(F.binary_cross_entropy_with_logits(es_logits, y_es_t).item())
                if es_loss < best_loss:
                    best_loss = es_loss
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(torch.tensor(seq_va, device=device))
            val_preds.append(torch.sigmoid(val_logits).cpu().numpy())
        last_model = model.cpu()

    assert last_model is not None
    return np.mean(val_preds, axis=0).astype(float), last_model


# ---------------------------------------------------------------------------
# 3. Temporal Convolutional Network (TCN)
# ---------------------------------------------------------------------------
class DilatedCausalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float = 0.28):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        return F.gelu(h + self.res(x))


class CKDTCNNet(nn.Module):
    def __init__(self, feat_dim: int, channels: int = 40, dropout: float = 0.28):
        super().__init__()
        self.block1 = DilatedCausalBlock(feat_dim, channels, kernel_size=2, dilation=1, dropout=dropout)
        self.block2 = DilatedCausalBlock(channels, channels, kernel_size=2, dilation=2, dropout=dropout)
        self.block3 = DilatedCausalBlock(channels, channels, kernel_size=2, dilation=4, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = seq.transpose(1, 2)  # (B, D, T)
        h = self.block3(self.block2(self.block1(x)))
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


def train_predict_tcn(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 3
) -> tuple[np.ndarray, CKDTCNNet]:
    """Train dilated causal TCN with label smoothing & ensemble variance reduction."""
    device = get_device()
    seq_tr = fold.seq_train_raw
    y_tr = fold.y_train_raw.astype(np.float32)
    seq_va = fold.seq_val

    val_preds = []
    last_model: CKDTCNNet | None = None

    for m in range(n_members):
        m_seed = seed + m * 41
        set_torch_seed(m_seed)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(seq_tr, fold.y_train_raw))

        model = CKDTCNNet(seq_tr.shape[2]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

        X_t = torch.tensor(seq_tr[tr_idx], device=device)
        y_t_smooth = torch.tensor(y_tr[tr_idx] * 0.96 + 0.02, device=device)
        X_es = torch.tensor(seq_tr[es_idx], device=device)
        y_es_t = torch.tensor(y_tr[es_idx], device=device)

        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(120):
            model.train()
            opt.zero_grad()
            xb = X_t + 0.04 * torch.randn_like(X_t)
            loss = F.binary_cross_entropy_with_logits(model(xb), y_t_smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if (epoch + 1) % 3 == 0:
                model.eval()
                with torch.no_grad():
                    es_loss = float(F.binary_cross_entropy_with_logits(model(X_es), y_es_t).item())
                if es_loss < best_loss:
                    best_loss = es_loss
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_preds.append(torch.sigmoid(model(torch.tensor(seq_va, device=device))).cpu().numpy())
        last_model = model.cpu()

    assert last_model is not None
    return np.mean(val_preds, axis=0).astype(float), last_model


# ---------------------------------------------------------------------------
# 4. Pretrained Temporal Clinical Transformer (Masked Panel Pretraining + Fine-tuning)
# ---------------------------------------------------------------------------
class ClinicalTransformerNet(nn.Module):
    """Compact Multi-Head Self-Attention Clinical Transformer with Masked Pretraining.

    Encodes the 7 ordered clinical biomarker panels via Transformer self-attention
    with a learnable CLS token, fused with a gated residual tabular projection to
    prevent small-sample overfitting while capturing cross-panel interactions.
    """

    def __init__(
        self,
        num_features: int,
        seq_steps: int,
        seq_dim: int,
        d_model: int = 40,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_features = num_features
        self.seq_steps = seq_steps
        self.seq_dim = seq_dim
        self.d_model = d_model

        self.panel_proj = nn.Sequential(
            nn.Linear(seq_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.panel_pos = nn.Parameter(torch.randn(1, seq_steps, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Self-supervised Masked Panel Reconstruction head
        self.recon_head = nn.Linear(d_model, seq_dim)

        # Residual clinical projection + fusion classifier
        self.tab_proj = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.linear_skip = nn.Linear(num_features, 1)

    def encode_panels(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = seq.size(0)
        p_tok = self.panel_proj(seq) + self.panel_pos
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tok, p_tok], dim=1)
        h = self.norm(self.encoder(tokens))
        return h[:, 0, :], h[:, 1:, :]

    def reconstruct_panels(self, seq_masked: torch.Tensor) -> torch.Tensor:
        _, panel_h = self.encode_panels(seq_masked)
        return self.recon_head(panel_h)

    def forward(self, x_tab: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        cls_h, panel_h = self.encode_panels(seq)
        panel_mean = panel_h.mean(dim=1)
        tab_h = self.tab_proj(x_tab)
        fused = torch.cat([cls_h, panel_mean, tab_h], dim=-1)
        return (self.cls_head(fused) + 0.45 * self.linear_skip(x_tab)).squeeze(-1)


def train_predict_transformer(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 5
) -> tuple[np.ndarray, np.ndarray, ClinicalTransformerNet]:
    """Pretrain Transformer via Masked Panel Modeling, then fine-tune multi-seed ensemble.

    Includes explicit missingness indicator vectors concatenated to clinical features
    per Paper Section IV-B.
    """
    device = get_device()
    X_raw = np.hstack([fold.X_train_raw, fold.mask_train_raw]).astype(np.float32)
    S_raw = fold.seq_train_raw
    y_raw = fold.y_train_raw.astype(np.float32)
    X_va = np.hstack([fold.X_val, fold.mask_val]).astype(np.float32)
    S_va = fold.seq_val

    val_preds, tr_preds = [], []
    last_model: ClinicalTransformerNet | None = None

    X_pre_t = torch.tensor(X_raw, device=device)
    S_pre_t = torch.tensor(S_raw, device=device)

    for m in range(n_members):
        m_seed = seed + m * 53
        set_torch_seed(m_seed)

        model = ClinicalTransformerNet(
            num_features=X_raw.shape[1],
            seq_steps=S_raw.shape[1],
            seq_dim=S_raw.shape[2],
            d_model=40,
            nhead=4,
            num_layers=2,
            dropout=0.25,
        ).to(device)

        # Stage 1: Self-Supervised Masked Panel Feature Modeling Pretraining
        pre_opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-2)
        model.train()
        for _ in range(50):
            mask = (torch.rand_like(S_pre_t) < 0.25).float()
            sb_masked = S_pre_t * (1.0 - mask)
            pre_opt.zero_grad()
            recon = model.reconstruct_panels(sb_masked)
            loss = ((recon - S_pre_t) ** 2 * mask).sum() / torch.clamp(mask.sum(), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            pre_opt.step()

        # Stage 2: Supervised Fine-tuning with Cosine LR & Calibration-Aware Early Stopping
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(X_raw, fold.y_train_raw))

        X_t = torch.tensor(X_raw[tr_idx], device=device)
        S_t = torch.tensor(S_raw[tr_idx], device=device)
        y_t = torch.tensor(y_raw[tr_idx], device=device)

        X_es = torch.tensor(X_raw[es_idx], device=device)
        S_es = torch.tensor(S_raw[es_idx], device=device)
        y_es_t = torch.tensor(y_raw[es_idx], device=device)
        y_es_np = fold.y_train_raw[es_idx]

        ft_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=6e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=130)

        best_score = -1e9
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(130):
            model.train()
            ft_opt.zero_grad()
            xb = X_t + 0.04 * torch.randn_like(X_t)
            sb = S_t + 0.04 * torch.randn_like(S_t)
            logits = model(xb, sb)
            loss = F.binary_cross_entropy_with_logits(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            ft_opt.step()
            sched.step()

            if (epoch + 1) % 3 == 0:
                model.eval()
                with torch.no_grad():
                    es_logits = model(X_es, S_es)
                    es_bce = float(F.binary_cross_entropy_with_logits(es_logits, y_es_t).item())
                    es_probs = torch.sigmoid(es_logits).cpu().numpy()
                    es_auc = roc_auc_score(y_es_np, es_probs) if len(np.unique(y_es_np)) > 1 else 0.5
                score = es_auc - 0.65 * es_bce
                if score > best_score:
                    best_score = score
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_preds.append(
                torch.sigmoid(model(torch.tensor(X_va, device=device), torch.tensor(S_va, device=device))).cpu().numpy()
            )
            tr_preds.append(
                torch.sigmoid(model(X_pre_t, S_pre_t)).cpu().numpy()
            )
        last_model = model.cpu()

    assert last_model is not None
    return np.mean(val_preds, axis=0).astype(float), np.mean(tr_preds, axis=0).astype(float), last_model


# ---------------------------------------------------------------------------
# 5. Patient-Similarity Graph Neural Network (GNN)
# ---------------------------------------------------------------------------
class PatientSimilarityGCN(nn.Module):
    """2-layer Graph Convolutional Network with residual clinical feature skip connection."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, dropout: float = 0.35):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln2 = nn.LayerNorm(hidden_dim // 2)
        self.skip = nn.Linear(in_dim, hidden_dim // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h1 = self.drop(F.gelu(self.ln1(self.lin1(adj_norm @ x))))
        h2 = self.drop(F.gelu(self.ln2(self.lin2(adj_norm @ h1) + self.skip(x))))
        return self.head(h2).squeeze(-1)


def train_predict_gnn(
    fold: FoldData, seed: int = RANDOM_SEED, n_members: int = 3
) -> tuple[np.ndarray, PatientSimilarityGCN]:
    """Train 2-layer Patient-Similarity GNN ensemble (train-only labels, calibrated BCE)."""
    device = get_device()
    n_train = fold.X_train_raw.shape[0]
    X_all = np.vstack([fold.X_train_raw, fold.X_val]).astype(np.float32)
    adj_norm = build_patient_similarity_adjacency(X_all, k=8)

    X_t = torch.tensor(X_all, device=device)
    A_t = torch.tensor(adj_norm, device=device)
    y_tr_t = torch.tensor(fold.y_train_raw.astype(np.float32), device=device)

    val_preds = []
    last_model: PatientSimilarityGCN | None = None

    for m in range(n_members):
        m_seed = seed + m * 43
        set_torch_seed(m_seed)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=m_seed)
        tr_idx, es_idx = next(splitter.split(fold.X_train_raw, fold.y_train_raw))
        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        es_idx_t = torch.tensor(es_idx, dtype=torch.long, device=device)

        model = PatientSimilarityGCN(X_all.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=6e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150)

        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for _ in range(150):
            model.train()
            opt.zero_grad()
            logits = model(X_t, A_t)
            loss = F.binary_cross_entropy_with_logits(logits[tr_idx_t], y_tr_t[tr_idx_t])
            loss.backward()
            opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                es_loss = float(
                    F.binary_cross_entropy_with_logits(model(X_t, A_t)[es_idx_t], y_tr_t[es_idx_t]).item()
                )
            if es_loss < best_loss:
                best_loss = es_loss
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_preds.append(torch.sigmoid(model(X_t, A_t)[n_train:]).cpu().numpy())
        last_model = model.cpu()

    assert last_model is not None
    return np.mean(val_preds, axis=0).astype(float), last_model
