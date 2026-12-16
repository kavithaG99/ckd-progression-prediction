# Chronic Kidney Disease Progression Prediction

Comparative benchmarking and clinical risk stratification suite implementing 15 classical ML, deep temporal, survival analysis, and stacked ensemble models on the Apollo Hospitals CKD cohort (`mansoordaku/ckdisease`).

**Live Demo:** [Launch Interactive Dashboard](https://YOUR-STREAMLIT-APP-URL.streamlit.app) *(replace with your deployed Streamlit Community Cloud URL after connecting this repository)*

---

## Overview

Most public CKD notebooks evaluate raw binary diagnosis (`ckd` vs `notckd`) using all 24 features, where serum creatinine (`sc`) and blood urea (`bu`) directly define the label and even linear baselines saturate near 99%. To evaluate clinical prognosis honestly without circular target leakage, this implementation benchmarks **KDIGO Stage 4–5 CKD progression** (`sc >= 3.0 mg/dL`, `n = 90 / 383`, 23.5% event rate) while excluding `sc` and `bu` from all model inputs.

Every preprocessing step—MICE imputation (`IterativeImputer`), 1.5x IQR Winsorization, Z-score standardization, one-hot encoding, missingness indicator masks, and in-fold SMOTE—is fit strictly inside each 5-fold stratified cross-validation training split.

## Benchmark Results (5-Fold Out-of-Fold CV)

| Model | Family | Accuracy | AUROC | AUPRC | F1-score | Brier Score | C-index |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Penalized Logistic Regression | ML | 84.60% | 0.8685 | 0.7154 | 0.6289 | 0.1174 | — |
| Support Vector Machine (PCA + RBF + Platt) | ML | 81.72% | 0.8558 | 0.5996 | 0.6500 | 0.1269 | — |
| Random Forest | ML | 85.64% | 0.8967 | 0.7393 | 0.6995 | 0.1119 | — |
| XGBoost | ML | 85.90% | 0.8919 | 0.6844 | 0.6860 | 0.1090 | — |
| Random Survival Forest (RSF) | Survival | 87.47% | 0.8815 | 0.7000 | 0.6800 | 0.1126 | 0.8410 |
| Multilayer Perceptron (MLP) | DL | 84.60% | 0.8725 | 0.7080 | 0.6878 | 0.1105 | — |
| Bidirectional LSTM + Temporal Attention | DL | 83.29% | 0.8609 | 0.6824 | 0.6190 | 0.1226 | — |
| Temporal Convolutional Network (TCN) | DL | 81.46% | 0.8856 | 0.7063 | 0.6667 | 0.1171 | — |
| Pretrained Clinical Transformer | DL | 82.25% | 0.8828 | 0.7296 | 0.6792 | 0.1112 | — |
| DeepSurv (Neural Cox PH + MC Dropout) | Survival | — | — | — | — | — | 0.8409 |
| LightGBM | SOTA | 85.38% | 0.8912 | 0.7165 | 0.6818 | 0.1112 | — |
| CatBoost (Native Categoricals) | SOTA | 86.16% | 0.8942 | 0.7322 | 0.6901 | 0.1077 | — |
| AutoML Ensemble (GBM + NN) | SOTA | 85.90% | 0.8936 | 0.7114 | 0.7033 | 0.1056 | — |
| Graph Neural Network (Patient Similarity) | SOTA | 83.03% | 0.8684 | 0.6915 | 0.6486 | 0.1175 | — |
| **Stacked Ensemble (Transformer + XGBoost)** | **SOTA** | **85.90%** | **0.8931** | **0.6883** | **0.7188** | **0.1080** | **0.8549** |

### Visual Summary

![AUROC and AUPRC Comparison](outputs/figures/fig2_auroc_auprc.png)

![Survival Discrimination and Kaplan-Meier Stratification](outputs/figures/fig7_survival_cindex.png)

![Global TreeSHAP Attribution](outputs/figures/fig6_shap_explainability.png)

---

## Repository Structure

```text
.
├── app.py                     # Interactive Streamlit dashboard & patient risk predictor
├── main.py                    # CLI runner for 5-fold CV benchmark and figure export
├── requirements.txt
├── .streamlit/config.toml     # UI theme and server settings
├── data/
│   └── kidney_disease.csv     # Apollo Hospitals CKD dataset (400 records, 25 attributes)
├── src/
│   ├── config.py              # Paths, clinical panels, and evaluation constants
│   ├── data_loader.py         # Data cleaning, progression target & eGFR survival framing
│   ├── preprocessing.py       # Leak-free MICE, IQR Winsorization, OHE, SMOTE, sequence & graph builders
│   ├── models_ml.py           # PLR, SVM, Random Forest, XGBoost, LightGBM, CatBoost
│   ├── models_dl.py           # PyTorch MLP, Bi-LSTM, Dilated TCN, Masked Transformer, Patient GCN
│   ├── models_survival.py     # Log-rank Random Survival Forest & Breslow DeepSurv
│   ├── models_ensemble.py     # Out-of-fold meta-stacking & survival risk fusion
│   ├── metrics.py             # Accuracy, AUROC, AUPRC, F1, Brier score, Harrell's C-index
│   ├── evaluate.py            # Stratified 5-fold CV runner & artifact serializer
│   └── visualizations.py      # Static plot exports (calibration, SHAP, survival, benchmarks)
└── outputs/
    ├── results_table1.csv     # Saved benchmark table
    ├── oof_predictions.npz    # Out-of-fold probability & survival risk arrays
    ├── figures/               # High-DPI benchmark, calibration, SHAP & KM figures
    └── models/                # Serialized preprocessor, XGBoost, Transformer, DeepSurv & meta-learner
```

---

## Local Setup & Execution

```bash
pip install -r requirements.txt

# Launch the interactive dashboard immediately using pre-computed benchmark artifacts
streamlit run app.py

# Re-run the full 15-model 5-fold CV training pipeline from scratch
python main.py

# Recompute Table 1 and regenerate figures without retraining
python main.py --plots-only
```

## Deploying the Live Demo (Streamlit Community Cloud)

Because the trained model checkpoints and out-of-fold evaluation artifacts (`outputs/`, ~1.8 MB total) are committed alongside the source code, the web interface boots immediately without retraining on cloud hardware:

1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io), select **New app**, and pick this repository and branch.
3. Set **Main file path** to `app.py` and click **Deploy**.
4. Copy the generated `https://<app-name>.streamlit.app` URL into the **Live Demo** link at the top of this `README.md`.

## Reference

G. Kavitha and Mercy Paul Selvan, *"A Comprehensive Review and Gap Analysis of Machine Learning and Deep Learning Approaches for Chronic Kidney Disease Progression Prediction."*
