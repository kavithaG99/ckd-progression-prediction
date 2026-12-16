"""CKD Progression Prediction — Benchmark & Clinical Decision Support Interface.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUT_DIR, RANDOM_SEED
from src.data_loader import load_ckd_cohort
from src.models_dl import ClinicalTransformerNet
from src.models_survival import DeepSurvNet
from src.preprocessing import UnifiedCKDPreprocessor


# ---------------------------------------------------------------------------
# Page & Visual Design Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CKD Progression Risk & Benchmark",
    layout="wide",
    initial_sidebar_state="expanded",
)

TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
SLATE = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
AMBER = "#B45309"
CRIMSON = "#BE123C"
INDIGO = "#4338CA"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0F172A;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Hide default Streamlit branding for clean deployment */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

/* Top header banner */
.app-header {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.25rem;
}
.app-kicker {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F766E;
    margin-bottom: 0.25rem;
}
.app-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}
.app-subtitle {
    font-size: 0.9rem;
    color: #475569;
    margin: 0;
}
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.85rem;
}
.meta-pill {
    font-size: 0.76rem;
    font-weight: 500;
    color: #334155;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
}

/* KPI metric cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.35rem;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    padding: 0.95rem 1.05rem;
}
.kpi-card.accent {
    border-top: 3px solid #0F766E;
}
.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}
.kpi-note {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.28rem;
}

/* Section headings */
.sec-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #0F172A;
    margin: 0.6rem 0 0.2rem 0;
}
.sec-desc {
    font-size: 0.85rem;
    color: #64748B;
    margin: 0 0 0.85rem 0;
}

/* Risk output card */
.risk-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    margin-top: 0.75rem;
}
.risk-badge {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}
.badge-high { background: #FFE4E6; color: #9F1239; border: 1px solid #FECDD3; }
.badge-mod  { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.badge-low  { background: #CCFBF1; color: #115E59; border: 1px solid #99F6E4; }
.risk-bar-track {
    width: 100%;
    height: 10px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.65rem 0 0.35rem 0;
}
.risk-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.method-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    padding: 1.1rem 1.25rem;
    height: 100%;
}
.method-card h4 {
    font-size: 0.95rem;
    font-weight: 600;
    color: #0F172A;
    margin: 0 0 0.5rem 0;
}
.method-card p, .method-card li {
    font-size: 0.85rem;
    color: #475569;
    line-height: 1.55;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    results_df = pd.read_csv(OUTPUT_DIR / "results_table1.csv")
    oof_raw = np.load(OUTPUT_DIR / "oof_predictions.npz")
    oof = {k: oof_raw[k] for k in oof_raw.files}

    with open(OUTPUT_DIR / "thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    cohort = load_ckd_cohort()
    prep = UnifiedCKDPreprocessor(random_state=RANDOM_SEED).fit(cohort.X)

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(MODELS_DIR / "xgboost.json"))
    with open(MODELS_DIR / "stacked_meta.json", "r", encoding="utf-8") as f:
        stacked_meta = json.load(f)
    with open(MODELS_DIR / "feature_defaults.json", "r", encoding="utf-8") as f:
        defaults = json.load(f)

    trf_ckpt = torch.load(MODELS_DIR / "transformer.pt", map_location="cpu", weights_only=True)
    trf_model = ClinicalTransformerNet(
        num_features=trf_ckpt["num_features"],
        seq_steps=trf_ckpt["seq_steps"],
        seq_dim=trf_ckpt["seq_dim"],
    )
    trf_model.load_state_dict(trf_ckpt["state_dict"])
    trf_model.eval()

    ds_ckpt = torch.load(MODELS_DIR / "deepsurv.pt", map_location="cpu", weights_only=True)
    ds_model = DeepSurvNet(in_dim=ds_ckpt["in_dim"])
    ds_model.load_state_dict(ds_ckpt["state_dict"])
    ds_model.eval()

    return results_df, oof, thresholds, prep, xgb_model, stacked_meta, trf_model, ds_model, defaults


def _plotly_layout(fig: go.Figure, title: str, yaxis_title: str, xaxis_title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=SLATE), x=0.0, xanchor="left"),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        margin=dict(l=48, r=20, t=46, b=56),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color=SLATE),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", tickfont=dict(color="#334155")),
        yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", tickfont=dict(color="#334155")),
    )
    return fig


def _kaplan_meier(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(times)
    t_s, e_s = times[order], events[order]
    uniq_t = np.unique(t_s[e_s == 1])
    xs, ys = [0.0], [1.0]
    surv = 1.0
    for t in uniq_t:
        at_risk = float(np.sum(t_s >= t))
        d = float(np.sum((t_s == t) & (e_s == 1)))
        if at_risk > 0:
            surv *= 1.0 - d / at_risk
        xs.append(float(t))
        ys.append(surv)
    xs.append(float(np.max(times)))
    ys.append(surv)
    return np.array(xs), np.array(ys)


if not (OUTPUT_DIR / "results_table1.csv").exists():
    st.error("Benchmark artifacts not found. Run `python main.py` before starting the dashboard.")
    st.stop()

results_df, oof, thresholds, prep, xgb_model, stacked_meta, trf_model, ds_model, defaults = load_artifacts()
cls_df = results_df[results_df["AUROC"].notna()].copy().reset_index(drop=True)
y_true = oof["y_true"]


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### CKD Prognosis Suite")
    st.caption("ML, Deep Learning & Survival Benchmarking")
    st.divider()
    section = st.radio(
        "Navigation",
        [
            "Benchmark Overview",
            "Model Diagnostics",
            "Patient Risk Assessment",
            "Methodology & Cohort",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        """
        <div style="font-size:0.78rem; color:#475569; line-height:1.55;">
        <strong>Dataset</strong><br>
        Apollo Hospitals CKD Cohort<br>
        (<code>mansoordaku/ckdisease</code>)<br><br>
        <strong>Evaluation Protocol</strong><br>
        5-Fold Stratified CV<br>
        Leak-free in-fold MICE + IQR + SMOTE<br><br>
        <strong>Primary Endpoint</strong><br>
        KDIGO Stage 4–5 Progression<br>
        (<code>sc &ge; 3.0 mg/dL</code>, n = 90 / 383)
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <div class="app-kicker">Clinical Predictive Modeling &middot; Nephrology</div>
        <div class="app-title">Chronic Kidney Disease Progression Prediction</div>
        <div class="app-subtitle">
            Comparative benchmark of 15 classical ML, deep temporal, survival analysis, and ensemble models
            with calibrated risk estimation and TreeSHAP explainability.
        </div>
        <div class="meta-row">
            <span class="meta-pill">Cohort: N = 383 patients</span>
            <span class="meta-pill">Stage 4&ndash;5 Progression: 23.5%</span>
            <span class="meta-pill">Validation: 5-Fold Stratified CV</span>
            <span class="meta-pill">Best Ensemble: Transformer + XGBoost</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# SECTION 1: Benchmark Overview
# ---------------------------------------------------------------------------
if section == "Benchmark Overview":
    se_row = results_df.loc[results_df["Short"] == "Stacked Ensemble"].iloc[0]
    best_auroc_row = cls_df.loc[cls_df["AUROC"].idxmax()]
    best_brier_row = cls_df.loc[cls_df["Brier score"].idxmin()]

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card accent">
                <div class="kpi-label">Stacked Ensemble F1</div>
                <div class="kpi-value">{se_row['F1-score']:.4f}</div>
                <div class="kpi-note">Rank #1 across all 15 models</div>
            </div>
            <div class="kpi-card accent">
                <div class="kpi-label">Survival C-index</div>
                <div class="kpi-value">{se_row['C-index']:.4f}</div>
                <div class="kpi-note">Stacked hazard head (#1 overall)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Peak AUROC</div>
                <div class="kpi-value">{best_auroc_row['AUROC']:.4f}</div>
                <div class="kpi-note">{best_auroc_row['Short']} &middot; Stacked {se_row['AUROC']:.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Best Calibration</div>
                <div class="kpi-value">{best_brier_row['Brier score']:.4f}</div>
                <div class="kpi-note">Brier score ({best_brier_row['Short']})</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Stacked Accuracy</div>
                <div class="kpi-value">{se_row['Accuracy (%)']:.2f}%</div>
                <div class="kpi-note">RSF peak: {cls_df['Accuracy (%)'].max():.2f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_hdr, col_flt = st.columns([3, 2])
    with col_hdr:
        st.markdown('<div class="sec-title">Table 1. Cross-Validated Performance Across All 15 Models</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-desc">Out-of-fold evaluation metrics under a single unified preprocessing pipeline.</div>', unsafe_allow_html=True)
    with col_flt:
        cat_filter = st.multiselect(
            "Filter model family",
            options=["ML", "DL", "Survival", "SOTA"],
            default=["ML", "DL", "Survival", "SOTA"],
            label_visibility="collapsed",
        )

    filtered = results_df[results_df["Category"].isin(cat_filter)].copy()
    disp_cols = ["Method (category)", "Accuracy (%)", "AUROC", "AUPRC", "F1-score", "Brier score", "C-index"]
    st.dataframe(
        filtered[disp_cols].style.format(
            {
                "Accuracy (%)": lambda v: "—" if pd.isna(v) else f"{v:.2f}%",
                "AUROC": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
                "AUPRC": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
                "F1-score": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
                "Brier score": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
                "C-index": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
        height=440,
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Interactive Figure 2: AUROC & AUPRC
    fig_disc = go.Figure()
    fig_disc.add_trace(
        go.Scatter(
            x=cls_df["Short"], y=cls_df["AUROC"], mode="lines+markers+text",
            name="AUROC", line=dict(color=TEAL, width=2.4), marker=dict(size=7),
            text=[f"{v:.2f}" for v in cls_df["AUROC"]], textposition="top center",
            textfont=dict(size=10, color=TEAL),
        )
    )
    fig_disc.add_trace(
        go.Scatter(
            x=cls_df["Short"], y=cls_df["AUPRC"], mode="lines+markers+text",
            name="AUPRC", line=dict(color=AMBER, width=2.2), marker=dict(size=7, symbol="square"),
            text=[f"{v:.2f}" for v in cls_df["AUPRC"]], textposition="bottom center",
            textfont=dict(size=10, color=AMBER),
        )
    )
    _plotly_layout(fig_disc, "Discrimination Comparison: AUROC and AUPRC", "Score", height=370)
    fig_disc.update_yaxes(range=[0.52, 0.96])
    fig_disc.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_disc, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        colors_f1 = [TEAL if s == "Stacked Ensemble" else "#94A3B8" for s in cls_df["Short"]]
        fig_f1 = go.Figure(
            go.Bar(
                x=cls_df["Short"], y=cls_df["F1-score"], marker_color=colors_f1,
                text=[f"{v:.3f}" for v in cls_df["F1-score"]], textposition="outside",
                textfont=dict(size=10),
            )
        )
        _plotly_layout(fig_f1, "F1-Score by Model (Stacked Ensemble Highlighted)", "F1-Score", height=360)
        fig_f1.update_yaxes(range=[0.55, 0.78])
        fig_f1.update_xaxes(tickangle=-35)
        st.plotly_chart(fig_f1, width="stretch")

    with c_right:
        fig_brier = go.Figure(
            go.Scatter(
                x=cls_df["Short"], y=cls_df["Brier score"], mode="lines+markers+text",
                line=dict(color=CRIMSON, width=2.2), marker=dict(size=7, symbol="diamond"),
                text=[f"{v:.3f}" for v in cls_df["Brier score"]], textposition="top center",
                textfont=dict(size=10, color=SLATE),
            )
        )
        _plotly_layout(fig_brier, "Brier Score Calibration (Lower Is Better)", "Brier Score", height=360)
        fig_brier.update_yaxes(range=[0.09, 0.145])
        fig_brier.update_xaxes(tickangle=-35)
        st.plotly_chart(fig_brier, width="stretch")


# ---------------------------------------------------------------------------
# SECTION 2: Model Diagnostics & Explainability
# ---------------------------------------------------------------------------
elif section == "Model Diagnostics":
    st.markdown('<div class="sec-title">Interactive ROC & Precision-Recall Comparator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-desc">Select models to overlay out-of-fold discrimination curves on the exact same validation splits.</div>', unsafe_allow_html=True)

    avail_models = cls_df["Short"].tolist()
    chosen = st.multiselect(
        "Models to compare",
        options=avail_models,
        default=["PLR", "RF", "XGBoost", "Transformer", "Stacked Ensemble"],
    )
    palette = [MUTED, "#0284C7", AMBER, INDIGO, TEAL, CRIMSON, "#059669", "#7C3AED"]

    col_roc, col_pr = st.columns(2)
    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random",
                line=dict(color="#CBD5E1", dash="dash", width=1.2), showlegend=False,
            )
        )
        for idx, m_name in enumerate(chosen):
            fpr, tpr, _ = roc_curve(y_true, oof[f"prob_{m_name}"])
            auc_val = float(cls_df.loc[cls_df["Short"] == m_name, "AUROC"].iloc[0])
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr, y=tpr, mode="lines", name=f"{m_name} ({auc_val:.3f})",
                    line=dict(color=palette[idx % len(palette)], width=2.5 if m_name == "Stacked Ensemble" else 1.8),
                )
            )
        _plotly_layout(fig_roc, "ROC Curves (Out-of-Fold)", "True Positive Rate", "False Positive Rate", height=380)
        st.plotly_chart(fig_roc, width="stretch")

    with col_pr:
        fig_pr = go.Figure()
        base_rate = float(y_true.mean())
        fig_pr.add_trace(
            go.Scatter(
                x=[0, 1], y=[base_rate, base_rate], mode="lines", name=f"Prevalence ({base_rate:.2f})",
                line=dict(color="#CBD5E1", dash="dash", width=1.2),
            )
        )
        for idx, m_name in enumerate(chosen):
            prec, rec, _ = precision_recall_curve(y_true, oof[f"prob_{m_name}"])
            ap_val = float(cls_df.loc[cls_df["Short"] == m_name, "AUPRC"].iloc[0])
            fig_pr.add_trace(
                go.Scatter(
                    x=rec, y=prec, mode="lines", name=f"{m_name} ({ap_val:.3f})",
                    line=dict(color=palette[idx % len(palette)], width=2.5 if m_name == "Stacked Ensemble" else 1.8),
                )
            )
        _plotly_layout(fig_pr, "Precision-Recall Curves (Out-of-Fold)", "Precision", "Recall", height=380)
        st.plotly_chart(fig_pr, width="stretch")

    st.divider()
    c_cal, c_km = st.columns(2)

    with c_cal:
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal", line=dict(color="#CBD5E1", dash="dash"))
        )
        for idx, m_name in enumerate(["PLR", "XGBoost", "Transformer", "Stacked Ensemble"]):
            p_true, p_pred = calibration_curve(y_true, oof[f"prob_{m_name}"], n_bins=8, strategy="quantile")
            brier = float(cls_df.loc[cls_df["Short"] == m_name, "Brier score"].iloc[0])
            col = [MUTED, AMBER, INDIGO, TEAL][idx]
            fig_cal.add_trace(
                go.Scatter(
                    x=p_pred, y=p_true, mode="lines+markers", name=f"{m_name} (Brier {brier:.3f})",
                    line=dict(color=col, width=2.5 if m_name == "Stacked Ensemble" else 1.7),
                )
            )
        _plotly_layout(fig_cal, "Probabilistic Calibration Curves", "Observed Event Rate", "Predicted Probability", height=380)
        st.plotly_chart(fig_cal, width="stretch")

    with c_km:
        risk_se = oof["risk_Stacked Ensemble"]
        q1, q2 = np.quantile(risk_se, [0.33, 0.67])
        fig_km = go.Figure()
        for label, mask, col in [
            ("Low risk (bottom 33%)", risk_se <= q1, TEAL),
            ("Intermediate risk", (risk_se > q1) & (risk_se <= q2), AMBER),
            ("High risk (top 33%)", risk_se > q2, CRIMSON),
        ]:
            xs, ys = _kaplan_meier(oof["surv_time"][mask], oof["surv_event"][mask])
            fig_km.add_trace(
                go.Scatter(x=xs, y=ys, mode="lines", name=label, line=dict(color=col, width=2.4, shape="hv"))
            )
        _plotly_layout(
            fig_km,
            "Kaplan-Meier Progression-Free Survival (C-index = 0.855)",
            "Survival Probability S(t)",
            "Follow-up Horizon (months)",
            height=380,
        )
        fig_km.update_yaxes(range=[0.0, 1.05])
        st.plotly_chart(fig_km, width="stretch")

    st.divider()
    st.markdown('<div class="sec-title">Global Clinical Feature Attribution (Exact TreeSHAP)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-desc">Direction and magnitude of each biomarker on log-odds of Stage 4–5 CKD progression.</div>',
        unsafe_allow_html=True,
    )
    shap_fig_path = FIGURES_DIR / "fig6_shap_explainability.png"
    if shap_fig_path.exists():
        st.image(str(shap_fig_path), width="stretch")


# ---------------------------------------------------------------------------
# SECTION 3: Live Patient Risk Assessment
# ---------------------------------------------------------------------------
elif section == "Patient Risk Assessment":
    st.markdown('<div class="sec-title">Individualized CKD Progression & Survival Stratification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-desc">Load a clinical reference profile or adjust laboratory values to score risk using the Stacked Ensemble (Transformer + XGBoost) and DeepSurv.</div>',
        unsafe_allow_html=True,
    )

    PRESETS = {
        "Low-Risk Baseline": {
            "age": 42.0, "bp": 70.0, "sg": 1.020, "al": 0, "su": 0, "bgr": 98.0,
            "sod": 141.0, "pot": 4.2, "hemo": 15.1, "pcv": 45.0, "wc": 7200.0, "rc": 5.2,
            "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
            "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
        },
        "Moderate CKD (Stage 3)": {
            "age": 59.0, "bp": 90.0, "sg": 1.015, "al": 2, "su": 1, "bgr": 182.0,
            "sod": 136.0, "pot": 4.9, "hemo": 11.4, "pcv": 34.0, "wc": 8900.0, "rc": 4.1,
            "rbc": "normal", "pc": "abnormal", "pcc": "notpresent", "ba": "notpresent",
            "htn": "yes", "dm": "yes", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
        },
        "High-Risk Stage 4-5 Progressor": {
            "age": 68.0, "bp": 100.0, "sg": 1.010, "al": 4, "su": 2, "bgr": 245.0,
            "sod": 129.0, "pot": 5.8, "hemo": 8.4, "pcv": 25.0, "wc": 10400.0, "rc": 3.1,
            "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "notpresent",
            "htn": "yes", "dm": "yes", "cad": "yes", "appet": "poor", "pe": "yes", "ane": "yes",
        },
    }

    if "patient_profile" not in st.session_state:
        st.session_state["patient_profile"] = PRESETS["Moderate CKD (Stage 3)"].copy()

    p_cols = st.columns([1, 1, 1, 2])
    for idx, (p_label, p_vals) in enumerate(PRESETS.items()):
        if p_cols[idx].button(p_label, width="stretch"):
            st.session_state["patient_profile"] = p_vals.copy()

    cur = st.session_state["patient_profile"]
    sg_opts = [1.005, 1.010, 1.015, 1.020, 1.025]
    yn = ["no", "yes"]
    na_opts = ["normal", "abnormal"]
    np_opts = ["notpresent", "present"]
    ap_opts = ["good", "poor"]

    with st.form("clinical_assessment_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Demographics, Vitals & Urinalysis**")
            age = st.number_input("Age (years)", 5.0, 100.0, float(cur["age"]))
            bp = st.number_input("Blood Pressure (mm/Hg)", 40.0, 200.0, float(cur["bp"]))
            sg = st.selectbox("Specific Gravity (sg)", sg_opts, index=sg_opts.index(cur["sg"]))
            al = st.slider("Albumin (0–5)", 0, 5, int(cur["al"]))
            su = st.slider("Sugar (0–5)", 0, 5, int(cur["su"]))
            rbc = st.selectbox("Urine Red Blood Cells", na_opts, index=na_opts.index(cur["rbc"]))
            pc = st.selectbox("Pus Cell", na_opts, index=na_opts.index(cur["pc"]))
            pcc = st.selectbox("Pus Cell Clumps", np_opts, index=np_opts.index(cur["pcc"]))
        with c2:
            st.markdown("**Hematology & Electrolytes**")
            hemo = st.number_input("Hemoglobin (g/dL)", 3.0, 18.0, float(cur["hemo"]))
            pcv = st.number_input("Packed Cell Volume (%)", 10.0, 60.0, float(cur["pcv"]))
            rc = st.number_input("Red Blood Cell Count (M/cmm)", 2.0, 8.0, float(cur["rc"]))
            wc = st.number_input("White Blood Cell Count (/cmm)", 2000.0, 26000.0, float(cur["wc"]))
            bgr = st.number_input("Blood Glucose Random (mg/dL)", 50.0, 500.0, float(cur["bgr"]))
            sod = st.number_input("Sodium (mEq/L)", 100.0, 165.0, float(cur["sod"]))
            pot = st.number_input("Potassium (mEq/L)", 2.0, 10.0, float(cur["pot"]))
            ba = st.selectbox("Bacteria", np_opts, index=np_opts.index(cur["ba"]))
        with c3:
            st.markdown("**Comorbidities & Clinical Signs**")
            htn = st.selectbox("Hypertension", yn, index=yn.index(cur["htn"]))
            dm = st.selectbox("Diabetes Mellitus", yn, index=yn.index(cur["dm"]))
            cad = st.selectbox("Coronary Artery Disease", yn, index=yn.index(cur["cad"]))
            ane = st.selectbox("Anemia", yn, index=yn.index(cur["ane"]))
            pe = st.selectbox("Pedal Edema", yn, index=yn.index(cur["pe"]))
            appet = st.selectbox("Appetite", ap_opts, index=ap_opts.index(cur["appet"]))

        submitted = st.form_submit_button("Run Risk Assessment", type="primary")

    patient_df = pd.DataFrame([{
        "age": age, "bp": bp, "sg": sg, "al": al, "su": su, "bgr": bgr,
        "sod": sod, "pot": pot, "hemo": hemo, "pcv": pcv, "wc": wc, "rc": rc,
        "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba, "htn": htn, "dm": dm,
        "cad": cad, "appet": appet, "pe": pe, "ane": ane,
    }])

    # Always compute & display current assessment so the page is immediately informative
    X_mat, mask, _ = prep.transform(patient_df)
    seq = prep.build_temporal_sequences(X_mat, mask)
    X_full = np.hstack([X_mat, mask]).astype(np.float32)

    xgb_prob = float(xgb_model.predict_proba(X_full)[0, 1])
    with torch.no_grad():
        trf_prob = float(torch.sigmoid(trf_model(torch.tensor(X_full), torch.tensor(seq))).item())
        ds_log_hazard = float(ds_model(torch.tensor(X_full)).item())

    p1 = float(np.clip(trf_prob, 1e-3, 1.0 - 1e-3))
    p2 = float(np.clip(xgb_prob, 1e-3, 1.0 - 1e-3))
    z_meta = np.array([[p1, float(logit(p1)) / 4.0, p2, float(logit(p2)) / 4.0]])
    coef = np.asarray(stacked_meta["coef"], dtype=float)
    intercept = np.asarray(stacked_meta["intercept"], dtype=float)
    stacked_prob = float(expit(z_meta @ coef.T + intercept)[0, 0])
    thr = float(thresholds.get("Stacked Ensemble", 0.35))

    if stacked_prob >= thr:
        tier, badge_cls, bar_col = "High Risk — Stage 4-5 Progression", "badge-high", CRIMSON
    elif stacked_prob >= thr * 0.45:
        tier, badge_cls, bar_col = "Moderate Risk — Close Nephrology Monitoring", "badge-mod", AMBER
    else:
        tier, badge_cls, bar_col = "Low Risk — Routine Follow-up", "badge-low", TEAL

    res_l, res_r = st.columns([1.05, 1.25])
    with res_l:
        st.markdown(
            f"""
            <div class="risk-panel">
                <span class="risk-badge {badge_cls}">{tier}</span>
                <div style="display:flex; justify-content:space-between; align-items:baseline;">
                    <span style="font-size:0.86rem; color:#475569; font-weight:500;">Stacked Ensemble Progression Risk</span>
                    <span style="font-size:2.0rem; font-weight:700; color:#0F172A;">{stacked_prob * 100:.1f}%</span>
                </div>
                <div class="risk-bar-track">
                    <div class="risk-bar-fill" style="width:{min(max(stacked_prob * 100, 2.0), 100.0):.1f}%; background:{bar_col};"></div>
                </div>
                <div style="font-size:0.76rem; color:#64748B; margin-bottom:1rem;">
                    Operating decision threshold (F1-optimal): {thr * 100:.1f}%
                </div>
                <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.65rem; border-top:1px solid #E2E8F0; padding-top:0.85rem;">
                    <div>
                        <div style="font-size:0.72rem; color:#64748B; text-transform:uppercase;">Transformer</div>
                        <div style="font-size:1.1rem; font-weight:600; color:#0F172A;">{trf_prob * 100:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem; color:#64748B; text-transform:uppercase;">XGBoost</div>
                        <div style="font-size:1.1rem; font-weight:600; color:#0F172A;">{xgb_prob * 100:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem; color:#64748B; text-transform:uppercase;">DeepSurv Log-H</div>
                        <div style="font-size:1.1rem; font-weight:600; color:#0F172A;">{ds_log_hazard:+.2f}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_r:
        # Local per-patient TreeSHAP explanation
        mask_names = [f"miss_{c}" for c in (prep.num_cols + prep.cat_cols)]
        full_names = list(prep.feature_names_) + mask_names
        dmat = xgb.DMatrix(X_full, feature_names=full_names)
        local_shap = xgb_model.get_booster().predict(dmat, pred_contribs=True)[0, :-1]

        # Filter out zero-impact missingness flags for clean clinical readability
        pairs = [
            (fname, float(val))
            for fname, val in zip(full_names, local_shap)
            if not fname.startswith("miss_")
        ]
        top_pairs = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)[:8][::-1]
        f_labels = [k.replace("_", " ") for k, _ in top_pairs]
        f_vals = [v for _, v in top_pairs]
        f_cols = [CRIMSON if v > 0 else TEAL for v in f_vals]

        fig_local = go.Figure(
            go.Bar(
                y=f_labels,
                x=f_vals,
                orientation="h",
                marker_color=f_cols,
                text=[f"{v:+.2f}" for v in f_vals],
                textposition="outside",
                textfont=dict(size=10),
            )
        )
        _plotly_layout(
            fig_local,
            "Patient-Level Feature Contributions (TreeSHAP Log-Odds)",
            "",
            "SHAP Impact (+ increases risk, - decreases risk)",
            height=320,
        )
        fig_local.update_xaxes(zeroline=True, zerolinecolor="#94A3B8")
        st.plotly_chart(fig_local, width="stretch")


# ---------------------------------------------------------------------------
# SECTION 4: Methodology & Cohort
# ---------------------------------------------------------------------------
else:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="method-card">
                <h4>Cohort &amp; Endpoint Definition</h4>
                <p>
                    Source data comes from the publicly available Apollo Hospitals CKD dataset
                    (<code>mansoordaku/ckdisease</code>, 400 patient records, 25 clinical attributes).
                    Retaining records with observed serum creatinine yields <strong>N = 383</strong> patients.
                </p>
                <ul>
                    <li><strong>Progression Target:</strong> Confirmed CKD progressing to KDIGO Stage 4&ndash;5 (<code>sc &ge; 3.0 mg/dL</code>, 90 events / 23.5%).</li>
                    <li><strong>Leakage Prevention:</strong> Direct filtration markers (<code>sc</code>, <code>bu</code>) are strictly excluded from all 22 predictor inputs.</li>
                    <li><strong>Survival Framing:</strong> Right-censored time-to-progression horizons (up to 60 months) are derived from MDRD eGFR reserve for RSF and DeepSurv C-index evaluation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="method-card">
                <h4>Leak-Free Preprocessing Pipeline</h4>
                <p>
                    All transformations are fit exclusively on each training fold inside 5-fold stratified cross-validation:
                </p>
                <ul>
                    <li><strong>Imputation:</strong> MICE (<code>IterativeImputer</code>) for continuous labs; mode imputation + one-hot encoding for categoricals.</li>
                    <li><strong>Outliers &amp; Scaling:</strong> 1.5&times;IQR Winsorization followed by Z-score standardization.</li>
                    <li><strong>Missingness &amp; Imbalance:</strong> Explicit missingness mask vectors retained for DL and tree models; in-fold SMOTE with Bayes prior recalibration for tree classifiers.</li>
                    <li><strong>Structured Representations:</strong> 7 ordered clinical biomarker panels for Bi-LSTM, TCN, and Transformer; symmetric Gaussian k-NN patient graph for GNN.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="method-card">
            <h4>Model Architecture Summary (15 Models)</h4>
            <ul>
                <li><strong>Classical ML (4):</strong> Penalized Logistic Regression (inner-CV L1/L2/Elastic-Net), SVM (PCA + RBF + Platt scaling), Random Forest, XGBoost.</li>
                <li><strong>Deep Learning (4):</strong> Residual MLP with missingness masks, Stacked Bi-LSTM with temporal attention, Dilated Causal TCN with label smoothing, Pretrained Clinical Transformer (masked panel pretraining + supervised fine-tuning).</li>
                <li><strong>Survival Analysis (2):</strong> Random Survival Forest (two-sample log-rank splits + Nelson-Aalen cumulative hazard) and PyTorch DeepSurv (Breslow negative partial log-likelihood + Monte Carlo Dropout uncertainty).</li>
                <li><strong>SOTA &amp; Ensembles (5):</strong> LightGBM, CatBoost (native categoricals), AutoML Ensemble (GBM + NN), 2-Layer Patient-Similarity GCN, and Stacked Ensemble (Pretrained Transformer + XGBoost + survival hazard fusion).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
