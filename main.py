"""Main entry point to run the complete 15-model CKD Progression Prediction Benchmark."""

from __future__ import annotations

import argparse
import pandas as pd

from src.config import N_FOLDS, OUTPUT_DIR, RANDOM_SEED
from src.evaluate import recompute_table_from_oof, run_full_benchmark
from src.visualizations import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CKD Progression Prediction — 15-Model ML/DL/Survival/SOTA Benchmark"
    )
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of Stratified CV folds")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Global random seed")
    parser.add_argument("--plots-only", action="store_true", help="Recompute table & regenerate plots from saved OOF results")
    args = parser.parse_args()

    if not args.plots_only:
        results_df, _, _ = run_full_benchmark(n_splits=args.folds, seed=args.seed, save_artifacts=True)
    else:
        results_df = recompute_table_from_oof()

    print("\n" + "=" * 112)
    print("TABLE 1: Performance Comparison of ML, DL, Survival & SOTA Models for CKD Progression Prediction")
    print("=" * 112)
    cols = ["Method (category)", "Accuracy (%)", "AUROC", "AUPRC", "F1-score", "Brier score", "C-index"]
    disp = results_df[[c for c in cols if c in results_df.columns]].copy()
    print(disp.fillna("—").to_string(index=False))
    print("=" * 112)

    figs = generate_all_figures()
    print("\nSaved figures:")
    for p in figs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
