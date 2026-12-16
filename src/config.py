"""Global configuration, paths, and reproducibility constants."""

from pathlib import Path
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "kidney_disease.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

RANDOM_SEED = 42
N_FOLDS = 5

# Clinical feature groups from Kaggle UCI CKD dataset (mansoordaku/ckdisease)
NUMERIC_COLS_ALL = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wc", "rc",
]

CATEGORICAL_COLS_ALL = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]

# Predictors for CKD Progression Prediction (excluding direct outcome-defining
# renal filtration markers `sc` and `bu` to prevent circular target leakage)
LEAKAGE_COLS = ["sc", "bu"]
NUMERIC_COLS = [c for c in NUMERIC_COLS_ALL if c not in LEAKAGE_COLS]
CATEGORICAL_COLS = list(CATEGORICAL_COLS_ALL)

# KDIGO Stage 4-5 clinical severe progression threshold (serum creatinine >= 3.0 mg/dL)
PROGRESSION_SC_THRESHOLD = 3.0

# Ordered clinical panels for temporal / sequential modeling (LSTM, TCN, Transformer)
# Groups biomarkers into 6 clinically ordered physiological stages (visits/panels):
# 1: Demographics & Vitals, 2: Urinalysis, 3: Glycemic/Metabolic,
# 4: Electrolytes, 5: Hematology, 6: Comorbidities & Symptoms
CLINICAL_PANELS = [
    ["age", "bp"],
    ["sg", "al", "su", "rbc", "pc", "pcc", "ba"],
    ["bgr"],
    ["sod", "pot"],
    ["hemo", "pcv", "wc", "rc"],
    ["htn", "dm", "cad", "appet", "pe", "ane"],
]
