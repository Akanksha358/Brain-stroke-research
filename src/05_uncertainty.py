"""
Uncertainty Ensemble + Abstention (Referral)

Idea:
- Train the "best" model multiple times (different random seeds).
- For each sample, collect predicted probabilities from all models.
- Uncertainty = std-dev of probabilities across the ensemble.
- Abstention: only keep predictions with uncertainty <= threshold.
  (High uncertainty => "refer for tests")

Outputs:
- results/tables/uncertainty_abstention.csv  (coverage vs metrics)
- results/figures/uncertainty_coverage_curve.png
- results/tables/test_proba_uncertainty_ensemble.csv (mean proba + uncertainty)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    brier_score_loss,
    log_loss,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def ensure_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make the pipeline robust if your CSV splits don't already contain:
      - bmi_missing
      - smoking_missing

    This matches the earlier fix you applied in calibration.
    """
    df = df.copy()

    if "bmi_missing" not in df.columns and "bmi" in df.columns:
        df["bmi_missing"] = df["bmi"].isna().astype(int)

    if "smoking_missing" not in df.columns:
        if "smoking_status" in df.columns:
            s = df["smoking_status"]
            # treat NaN or literal "Unknown" as missing-like
            df["smoking_missing"] = (
                s.isna() | s.astype(str).str.strip().str.lower().eq("unknown")
            ).astype(int)
        else:
            # If smoking_status isn't present, just create a 0 column
            df["smoking_missing"] = 0

    return df


def load_split(csv_path: str, target: str, id_col: str | None) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    df = pd.read_csv(csv_path)
    df = ensure_missing_flags(df)

    y = None
    if target in df.columns:
        y = df[target].astype(int)

    ids = None
    if id_col and id_col in df.columns:
        ids = df[id_col]

    drop_cols = []
    if target in df.columns:
        drop_cols.append(target)
    if id_col and id_col in df.columns:
        drop_cols.append(id_col)

    X = df.drop(columns=drop_cols, errors="ignore")
    return X, y, ids


def set_seed_on_estimator(estimator, seed: int):
    """
    Try to push random_state down into common nested estimators.
    Works for sklearn Pipeline/ColumnTransformer + LightGBM/XGBoost etc.
    """
    try:
        estimator.set_params(random_state=seed)
    except Exception:
        pass

    # common Pipeline naming
    if hasattr(estimator, "named_steps"):
        for name, step in estimator.named_steps.items():
            try:
                step.set_params(random_state=seed)
            except Exception:
                pass

            # If the actual model is inside "clf" step, set it too
            if name == "clf":
                try:
                    step.set_params(random_state=seed)
                except Exception:
                    pass

    return estimator


def safe_metrics(y_true: np.ndarray, proba: np.ndarray, thr: float = 0.5) -> dict:
    """
    Compute metrics safely for subsets (may fail if only 1 class present).
    """
    out = {}

    # Classification at threshold
    pred = (proba >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)

    out["precision"] = float(prec)
    out["recall"] = float(rec)
    out["f1"] = float(f1)

    # Probability-based metrics
    out["brier"] = float(brier_score_loss(y_true, proba))
    out["log_loss"] = float(log_loss(y_true, proba, labels=[0, 1]))

    # Rank-based metrics (need both classes)
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
        out["pr_auc"] = float(average_precision_score(y_true, proba))
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to best model .joblib (pipeline).")
    ap.add_argument("--train", required=True, help="Train split CSV path.")
    ap.add_argument("--val", required=True, help="Validation split CSV path (used for abstention analysis).")
    ap.add_argument("--test", required=False, default=None, help="Test split CSV path (optional).")
    ap.add_argument("--target", required=True, help="Target column name, e.g., stroke")
    ap.add_argument("--id_col", required=False, default=None, help="ID column name, e.g., id")
    ap.add_argument("--n_models", type=int, default=7, help="Number of ensemble models to train.")
    ap.add_argument("--seed", type=int, default=42, help="Base seed.")
    ap.add_argument("--threshold", type=float, default=0.5, help="Classification threshold for F1/Recall.")
    ap.add_argument("--reports_dir", default="results", help="Base results directory.")
    ap.add_argument("--models_dir", default="results/models", help="Where to save ensemble models.")
    args = ap.parse_args()

    reports_dir = Path(args.reports_dir)
    tables_dir = reports_dir / "tables"
    figs_dir = reports_dir / "figures"
    models_dir = Path(args.models_dir)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load base template model (pipeline)
    base_model = joblib.load(args.model)

    # Load data
    X_train, y_train, _ = load_split(args.train, args.target, args.id_col)
    X_val, y_val, _ = load_split(args.val, args.target, args.id_col)

    if y_train is None or y_val is None:
        raise ValueError("Target column not found in train/val CSV. Check --target name.")

    # Train ensemble
    seeds = [args.seed + i * 101 for i in range(args.n_models)]
    models = []
    print(f"[INFO] Training ensemble: n_models={args.n_models}")

    for i, sd in enumerate(seeds, start=1):
        m = clone(base_model)
        m = set_seed_on_estimator(m, sd)
        m.fit(X_train, y_train)
        models.append(m)

        out_path = models_dir / f"ensemble_member_{i:02d}_seed_{sd}.joblib"
        joblib.dump(m, out_path)
        print(f"[OK] Saved: {out_path}")

    # Predict on val with all models
    val_probs = []
    for m in models:
        p = m.predict_proba(X_val)[:, 1]
        val_probs.append(p)
    val_probs = np.vstack(val_probs)  # shape: (n_models, n_samples)

    mean_proba = val_probs.mean(axis=0)
    std_proba = val_probs.std(axis=0)  # uncertainty proxy

    # Abstention curve: thresholds over uncertainty
    # We sweep from low uncertainty (strict) to high uncertainty (lenient)
    qs = np.quantile(std_proba, np.linspace(0.0, 1.0, 21))
    rows = []

    for t in qs:
        keep = std_proba <= t
        coverage = keep.mean()

        y_sub = y_val.values[keep]
        p_sub = mean_proba[keep]

        # If too few samples kept, skip
        if keep.sum() < 30:
            continue

        met = safe_metrics(y_sub, p_sub, thr=args.threshold)
        met.update(
            {
                "uncertainty_threshold": float(t),
                "coverage": float(coverage),
                "kept": int(keep.sum()),
                "total": int(len(keep)),
            }
        )
        rows.append(met)

    curve_df = pd.DataFrame(rows).sort_values("coverage").reset_index(drop=True)
    out_csv = tables_dir / "uncertainty_abstention.csv"
    curve_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved abstention table: {out_csv}")

    # Plot: coverage vs log_loss (and pr_auc if available)
    plt.figure()
    if "log_loss" in curve_df.columns:
        plt.plot(curve_df["coverage"], curve_df["log_loss"], marker="o")
        plt.xlabel("Coverage (fraction predicted)")
        plt.ylabel("Log Loss on kept subset")
        plt.title("Abstention Curve (Lower uncertainty => Lower log loss)")
        plt.grid(True)
        fig_path = figs_dir / "uncertainty_coverage_curve.png"
        plt.savefig(fig_path, bbox_inches="tight", dpi=200)
        print(f"[OK] Saved plot: {fig_path}")
    plt.close()

    # Optional: test predictions with uncertainty
    if args.test:
        X_test, y_test, ids_test = load_split(args.test, args.target, args.id_col)

        test_probs = []
        for m in models:
            p = m.predict_proba(X_test)[:, 1]
            test_probs.append(p)
        test_probs = np.vstack(test_probs)

        test_mean = test_probs.mean(axis=0)
        test_std = test_probs.std(axis=0)

        out = pd.DataFrame(
            {
                args.id_col if args.id_col else "id": ids_test if ids_test is not None else np.arange(len(test_mean)),
                "proba_mean": test_mean,
                "uncertainty_std": test_std,
            }
        )

        # if test has labels (usually not), compute metrics too
        if y_test is not None:
            m_all = safe_metrics(y_test.values, test_mean, thr=args.threshold)
            print("[TEST metrics using mean proba]:", m_all)

        out_test_csv = tables_dir / "test_proba_uncertainty_ensemble.csv"
        out.to_csv(out_test_csv, index=False)
        print(f"[OK] Saved test probs+uncertainty: {out_test_csv}")

    print("[DONE] Uncertainty ensemble + abstention finished.")


if __name__ == "__main__":
    main()
