# src/04_calibrate.py
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

# NEW: official replacement for cv="prefit"
from sklearn.frozen import FrozenEstimator


def ensure_missing_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure engineered missing-indicator columns exist."""
    df = df.copy()

    if "bmi_missing" not in df.columns:
        df["bmi_missing"] = (df["bmi"].isna()).astype(int) if "bmi" in df.columns else 0

    if "smoking_missing" not in df.columns:
        col = "smoking_status" if "smoking_status" in df.columns else "smoking"
        df["smoking_missing"] = (df[col].isna()).astype(int) if col in df.columns else 0

    return df


def split_xy(df: pd.DataFrame, target: str, id_col: str):
    df = df.copy()
    y = None

    if target in df.columns:
        y = df[target].astype(int).values
        df = df.drop(columns=[target])

    if id_col and id_col in df.columns:
        df = df.drop(columns=[id_col])

    return df, y


def compute_metrics(y_true, proba):
    metrics = {}
    metrics["roc_auc"] = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    metrics["pr_auc"] = average_precision_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    metrics["brier"] = brier_score_loss(y_true, proba)
    try:
        metrics["log_loss"] = log_loss(y_true, proba, labels=[0, 1])
    except Exception:
        metrics["log_loss"] = np.nan
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=str)
    ap.add_argument("--val", required=True, type=str)
    ap.add_argument("--test", required=True, type=str)
    ap.add_argument("--target", required=True, type=str)
    ap.add_argument("--id_col", default="id", type=str)
    ap.add_argument("--method", default="sigmoid", choices=["sigmoid", "isotonic"], type=str)
    ap.add_argument("--cv", default=3, type=int, help="CV folds for calibration (>=2).")
    ap.add_argument("--reports_dir", default="results", type=str)
    ap.add_argument("--models_dir", default="results/models", type=str)
    args = ap.parse_args()

    reports_dir = Path(args.reports_dir)
    models_dir = Path(args.models_dir)
    (reports_dir / "tables").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load base model pipeline (already trained)
    base_model = joblib.load(args.model)

    # Load data
    val_df = ensure_missing_cols(pd.read_csv(args.val))
    test_df = ensure_missing_cols(pd.read_csv(args.test))

    # Split
    X_val, y_val = split_xy(val_df, args.target, args.id_col)
    X_test, _ = split_xy(test_df, args.target, args.id_col)  # test may not have labels

    # Uncalibrated probs (val)
    proba_val_uncal = base_model.predict_proba(X_val)[:, 1]

    # ✅ Correct way in new sklearn: wrap fitted model
    frozen = FrozenEstimator(base_model)

    # Calibrate using CV (this calibrates a mapping on val set)
    calibrator = CalibratedClassifierCV(
        estimator=frozen,
        method=args.method,
        cv=args.cv
    )
    calibrator.fit(X_val, y_val)

    proba_val_cal = calibrator.predict_proba(X_val)[:, 1]
    proba_test_cal = calibrator.predict_proba(X_test)[:, 1]

    # Save calibrated model
    out_model = models_dir / f"best_model_kaggle_calibrated_{args.method}.joblib"
    joblib.dump(calibrator, out_model)

    # Metrics
    metrics_uncal = compute_metrics(y_val, proba_val_uncal)
    metrics_cal = compute_metrics(y_val, proba_val_cal)

    metrics_df = pd.DataFrame(
        [
            {"model": "uncalibrated", **metrics_uncal},
            {"model": f"calibrated_{args.method}", **metrics_cal},
        ]
    )
    out_metrics = reports_dir / "tables" / f"calibration_metrics_{args.method}.csv"
    metrics_df.to_csv(out_metrics, index=False)

    # Save calibrated test probabilities
    out_test = reports_dir / "tables" / f"test_proba_calibrated_{args.method}.csv"
    if args.id_col and args.id_col in test_df.columns:
        pd.DataFrame({args.id_col: test_df[args.id_col], "proba": proba_test_cal}).to_csv(out_test, index=False)
    else:
        pd.DataFrame({"proba": proba_test_cal}).to_csv(out_test, index=False)

    print(f"[OK] Saved calibrated model: {out_model}")
    print(f"[OK] Saved calibration metrics: {out_metrics}")
    print(f"[OK] Saved calibrated test probabilities: {out_test}")
    print(metrics_df)


if __name__ == "__main__":
    main()
