"""Static matplotlib/seaborn figure exports for offline review and documentation."""

from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.calibration import calibration_curve

from src.config import FIGURES_DIR, MODELS_DIR, OUTPUT_DIR
from src.data_loader import load_ckd_cohort


# Cohesive clinical/editorial palette
TEAL = "#0F766E"
SLATE = "#1E293B"
MUTED = "#64748B"
AMBER = "#B45309"
CRIMSON = "#BE123C"
INDIGO = "#4338CA"
GRID = "#E2E8F0"


def _apply_clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, labelsize=9.5)
    ax.xaxis.label.set_color(SLATE)
    ax.yaxis.label.set_color(SLATE)
    ax.title.set_color(SLATE)


def _kaplan_meier(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]
    uniq_t = np.unique(t_sorted[e_sorted == 1])
    xs, ys = [0.0], [1.0]
    surv = 1.0
    for t in uniq_t:
        at_risk = float(np.sum(t_sorted >= t))
        d = float(np.sum((t_sorted == t) & (e_sorted == 1)))
        if at_risk > 0:
            surv *= 1.0 - d / at_risk
        xs.append(float(t))
        ys.append(surv)
    xs.append(float(np.max(times)))
    ys.append(surv)
    return np.array(xs), np.array(ys)


def generate_all_figures(
    results_csv: Path = OUTPUT_DIR / "results_table1.csv",
    oof_npz: Path = OUTPUT_DIR / "oof_predictions.npz",
) -> list[Path]:
    """Generate benchmark comparison, calibration, SHAP, and survival plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
    })

    df = pd.read_csv(results_csv)
    cls_df = df[df["AUROC"].notna()].copy().reset_index(drop=True)
    oof = np.load(oof_npz)
    y_true = oof["y_true"]
    surv_time = oof["surv_time"]
    surv_event = oof["surv_event"]

    saved_paths: list[Path] = []
    x = np.arange(len(cls_df))
    labels = cls_df["Short"].tolist()

    # Figure 2: AUROC and AUPRC
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    _apply_clean_axes(ax)
    ax.plot(x, cls_df["AUROC"], marker="o", markersize=6, linewidth=2.0, color=TEAL, label="AUROC")
    ax.plot(x, cls_df["AUPRC"], marker="s", markersize=5.5, linewidth=2.0, color=AMBER, label="AUPRC")
    for i, (auroc, auprc) in enumerate(zip(cls_df["AUROC"], cls_df["AUPRC"])):
        ax.annotate(f"{auroc:.2f}", (i, auroc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=TEAL, fontweight="semibold")
        ax.annotate(f"{auprc:.2f}", (i, auprc), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=38, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Discrimination Performance: AUROC and AUPRC Across Models", fontsize=12, fontweight="semibold", pad=12)
    ax.set_ylim(max(0.45, float(cls_df["AUPRC"].min()) - 0.08), min(1.0, float(cls_df["AUROC"].max()) + 0.07))
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    fig.tight_layout()
    p2 = FIGURES_DIR / "fig2_auroc_auprc.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved_paths.append(p2)

    # Figure 3: F1-Score
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    _apply_clean_axes(ax)
    bar_colors = [TEAL if s == "Stacked Ensemble" else "#94A3B8" for s in labels]
    bars = ax.bar(x, cls_df["F1-score"], color=bar_colors, width=0.62, edgecolor="none")
    for bar, val in zip(bars, cls_df["F1-score"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=38, ha="right")
    ax.set_ylabel("F1-Score")
    ax.set_title("F1-Score Comparison Across Models (Stacked Ensemble Highlighted)", fontsize=12, fontweight="semibold", pad=12)
    ax.set_ylim(max(0.45, float(cls_df["F1-score"].min()) - 0.08), min(0.85, float(cls_df["F1-score"].max()) + 0.07))
    fig.tight_layout()
    p3 = FIGURES_DIR / "fig3_f1_score.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved_paths.append(p3)

    # Figure 4: Brier Score
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    _apply_clean_axes(ax)
    ax.plot(x, cls_df["Brier score"], marker="D", markersize=5.5, linewidth=2.0, color=CRIMSON)
    for i, val in enumerate(cls_df["Brier score"]):
        ax.annotate(f"{val:.3f}", (i, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=38, ha="right")
    ax.set_ylabel("Brier Score (lower is better)")
    ax.set_title("Probabilistic Calibration: Brier Score Across Models", fontsize=12, fontweight="semibold", pad=12)
    ax.set_ylim(max(0.05, float(cls_df["Brier score"].min()) - 0.015), float(cls_df["Brier score"].max()) + 0.02)
    fig.tight_layout()
    p4 = FIGURES_DIR / "fig4_brier_score.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    saved_paths.append(p4)

    # Figure 5: Calibration Reliability Curves
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    _apply_clean_axes(ax)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color=MUTED, label="Ideal calibration")
    cal_specs = [
        ("PLR", "#94A3B8"),
        ("RF", "#0284C7"),
        ("XGBoost", AMBER),
        ("Transformer", INDIGO),
        ("Stacked Ensemble", TEAL),
    ]
    for name, col in cal_specs:
        key = f"prob_{name}"
        if key in oof:
            prob_true, prob_pred = calibration_curve(y_true, oof[key], n_bins=8, strategy="quantile")
            brier = float(cls_df.loc[cls_df["Short"] == name, "Brier score"].iloc[0])
            lw = 2.5 if name == "Stacked Ensemble" else 1.7
            ax.plot(prob_pred, prob_true, marker="o", markersize=5, linewidth=lw, color=col, label=f"{name} (Brier {brier:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Event Fraction")
    ax.set_title("Reliability Curves for CKD Progression Risk", fontsize=12, fontweight="semibold", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID)
    fig.tight_layout()
    p5 = FIGURES_DIR / "fig5_calibration_curves.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    saved_paths.append(p5)

    # Figure 6: Native XGBoost TreeSHAP Attribution
    if (MODELS_DIR / "xgboost.json").exists():
        import xgboost as xgb
        from src.config import RANDOM_SEED
        from src.preprocessing import UnifiedCKDPreprocessor

        cohort = load_ckd_cohort()
        prep = UnifiedCKDPreprocessor(random_state=RANDOM_SEED).fit(cohort.X)
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(str(MODELS_DIR / "xgboost.json"))
        X_mat, mask, _ = prep.transform(cohort.X)
        mask_names = [f"miss_{c}" for c in (prep.num_cols + prep.cat_cols)]
        full_names = list(prep.feature_names_) + mask_names
        X_full = np.hstack([X_mat, mask]).astype(np.float32)
        X_df_feat = pd.DataFrame(X_full, columns=full_names)
        dmat = xgb.DMatrix(X_full, feature_names=full_names)
        shap_vals = xgb_model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]

        fig = plt.figure(figsize=(9.5, 5.8))
        shap.summary_plot(shap_vals, X_df_feat, max_display=14, show=False)
        plt.title("Global TreeSHAP Feature Attribution (XGBoost)", fontsize=12, fontweight="semibold", color=SLATE)
        plt.tight_layout()
        p6 = FIGURES_DIR / "fig6_shap_explainability.png"
        plt.savefig(p6, dpi=220, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p6)

    # Figure 7: Survival C-index & Kaplan-Meier Stratification
    surv_df = df[df["C-index"].notna()].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    _apply_clean_axes(axes[0])
    _apply_clean_axes(axes[1])

    bar_cols = ["#64748B", AMBER, TEAL]
    bars = axes[0].bar(surv_df["Short"], surv_df["C-index"], color=bar_cols[: len(surv_df)], width=0.5)
    for bar, val in zip(bars, surv_df["C-index"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontweight="semibold", color=SLATE)
    axes[0].set_ylim(0.60, 0.96)
    axes[0].set_ylabel("Harrell's C-index")
    axes[0].set_title("Survival Discrimination (C-index)", fontsize=11.5, fontweight="semibold")

    risk_se = oof["risk_Stacked Ensemble"]
    q1, q2 = np.quantile(risk_se, [0.33, 0.67])
    groups = [
        ("Low risk (bottom tertile)", risk_se <= q1, TEAL),
        ("Intermediate risk", (risk_se > q1) & (risk_se <= q2), AMBER),
        ("High risk (top tertile)", risk_se > q2, CRIMSON),
    ]
    for label, m, col in groups:
        xs, ys = _kaplan_meier(surv_time[m], surv_event[m])
        axes[1].step(xs, ys, where="post", linewidth=2.2, color=col, label=label)
    axes[1].set_xlabel("Follow-up Horizon (months)")
    axes[1].set_ylabel("Progression-Free Survival S(t)")
    axes[1].set_title("Kaplan-Meier Risk Stratification (Stacked Ensemble)", fontsize=11.5, fontweight="semibold")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID)

    fig.tight_layout()
    p7 = FIGURES_DIR / "fig7_survival_cindex.png"
    fig.savefig(p7, dpi=220)
    plt.close(fig)
    saved_paths.append(p7)

    return saved_paths
