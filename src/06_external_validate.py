# load your calibrated model (.joblib)
# evaluate on Harvard standardized dataset once
# optionally choose threshold based on Kaggle val set
# save:
#   results/tables/harvard_external_metrics.csv
#   results/figures/harvard_pr_curve.png
#   (new) results/tables/val_threshold_selection.csv
#   (new) results/tables/val_threshold_sweep.csv

import os
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
)

import matplotlib.pyplot as plt


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_required_input_columns(model):
    """
    Recover raw input column names the pipeline/model was fit on.
    Works for sklearn Pipeline fitted on a pandas DataFrame.
    """
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        return list(cols)

    try:
        pre = model.named_steps.get("pre", None)
        if pre is not None and hasattr(pre, "feature_names_in_"):
            return list(pre.feature_names_in_)
    except Exception:
        pass

    return None


def align_columns_to_training(X: pd.DataFrame, required_cols):
    """
    Add missing columns with 0 and reorder/subset to match required_cols exactly.
    """
    X_aligned = X.copy()
    missing = [c for c in required_cols if c not in X_aligned.columns]
    for c in missing:
        X_aligned[c] = 0
    X_aligned = X_aligned[required_cols]
    return X_aligned, missing


def split_xy(df: pd.DataFrame, target: str, id_col: str | None):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available: {list(df.columns)[:30]}...")

    y = df[target].astype(int)
    drop_cols = [target]
    if id_col and id_col in df.columns:
        drop_cols.append(id_col)
    X = df.drop(columns=drop_cols)
    return X, y


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float):
    pred = (proba >= threshold).astype(int)

    try:
        roc_auc = float(roc_auc_score(y_true, proba))
    except Exception:
        roc_auc = np.nan

    pr_auc = float(average_precision_score(y_true, proba))
    brier = float(brier_score_loss(y_true, proba))

    proba_clip = np.clip(proba, 1e-15, 1 - 1e-15)
    ll = float(log_loss(y_true, proba_clip))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": brier,
        "log_loss": ll,
    }


def pick_threshold_from_val(y_val: np.ndarray, proba_val: np.ndarray, mode: str,
                            fixed_threshold: float, target_recall: float, topk: float):
    """
    Returns: chosen_threshold, sweep_df, selection_info(dict)
    """
    # Build a sweep grid from PR curve thresholds (more efficient than linspace)
    pr, rc, thr = precision_recall_curve(y_val, proba_val)
    # thr has length = len(pr)-1. We'll evaluate at these thresholds.
    thresholds = thr
    if thresholds is None or len(thresholds) == 0:
        # fallback
        thresholds = np.linspace(0.0, 1.0, 201)

    rows = []
    for t in thresholds:
        m = compute_metrics(y_val, proba_val, float(t))
        rows.append({"threshold": float(t), **m})

    sweep_df = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

    selection_info = {"mode": mode}

    if mode == "fixed":
        chosen = float(fixed_threshold)
        selection_info["chosen_reason"] = "user_fixed_threshold"
        return chosen, sweep_df, selection_info

    if mode == "from_val_topk":
        # topk is fraction in (0,1]; predict top-k as positive => threshold at (1-topk) quantile
        topk = float(topk)
        topk = min(max(topk, 1e-6), 1.0)
        chosen = float(np.quantile(proba_val, 1.0 - topk))
        selection_info["topk"] = topk
        selection_info["chosen_reason"] = "quantile_of_val_proba"
        return chosen, sweep_df, selection_info

    if mode == "from_val_f1":
        best_row = sweep_df.loc[sweep_df["f1"].idxmax()]
        chosen = float(best_row["threshold"])
        selection_info["chosen_reason"] = "max_f1_on_val"
        selection_info["val_f1"] = float(best_row["f1"])
        selection_info["val_precision"] = float(best_row["precision"])
        selection_info["val_recall"] = float(best_row["recall"])
        return chosen, sweep_df, selection_info

    if mode == "from_val_recall":
        target_recall = float(target_recall)
        feasible = sweep_df[sweep_df["recall"] >= target_recall].copy()
        selection_info["target_recall"] = target_recall

        if feasible.empty:
            # If impossible, pick threshold giving highest recall (usually lowest threshold)
            best_row = sweep_df.loc[sweep_df["recall"].idxmax()]
            chosen = float(best_row["threshold"])
            selection_info["chosen_reason"] = "no_threshold_met_target_recall;picked_max_recall"
            selection_info["val_recall"] = float(best_row["recall"])
            selection_info["val_precision"] = float(best_row["precision"])
            selection_info["val_f1"] = float(best_row["f1"])
            return chosen, sweep_df, selection_info

        # Among feasible: maximize precision, then f1 (stable choice for screening)
        feasible = feasible.sort_values(["precision", "f1", "threshold"], ascending=[False, False, False])
        best_row = feasible.iloc[0]
        chosen = float(best_row["threshold"])
        selection_info["chosen_reason"] = "met_target_recall_then_max_precision"
        selection_info["val_precision"] = float(best_row["precision"])
        selection_info["val_recall"] = float(best_row["recall"])
        selection_info["val_f1"] = float(best_row["f1"])
        return chosen, sweep_df, selection_info

    raise ValueError(f"Unknown threshold_mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to calibrated joblib model (Pipeline).")
    ap.add_argument("--data", required=True, help="Harvard CSV path (standardized).")
    ap.add_argument("--target", required=True, help="Target column name (e.g., stroke).")
    ap.add_argument("--id_col", default=None, help="Optional ID column name (e.g., id).")

    # Threshold options
    ap.add_argument("--threshold_mode", default="fixed",
                    choices=["fixed", "from_val_f1", "from_val_recall", "from_val_topk"],
                    help="How to choose classification threshold.")
    ap.add_argument("--threshold", type=float, default=0.5, help="Used only when threshold_mode=fixed.")
    ap.add_argument("--val", default=None, help="Optional Kaggle validation CSV (same target col) for threshold selection.")
    ap.add_argument("--target_recall", type=float, default=0.70, help="Used when threshold_mode=from_val_recall.")
    ap.add_argument("--topk", type=float, default=0.05, help="Used when threshold_mode=from_val_topk (fraction).")

    ap.add_argument("--reports_dir", default="results", help="Base results directory (default: results).")
    args = ap.parse_args()

    tables_dir = os.path.join(args.reports_dir, "tables")
    figs_dir = os.path.join(args.reports_dir, "figures")
    ensure_dir(tables_dir)
    ensure_dir(figs_dir)

    print(f"[INFO] Loading model: {args.model}")
    model = joblib.load(args.model)

    required_cols = get_required_input_columns(model)

    # --------- Optional VAL for threshold selection ----------
    chosen_threshold = float(args.threshold)
    missing_cols_val = []
    if args.threshold_mode != "fixed":
        if not args.val:
            raise ValueError("--val is required when --threshold_mode is not 'fixed'.")

        print(f"[INFO] Loading VAL data for threshold selection: {args.val}")
        df_val = pd.read_csv(args.val)
        X_val, y_val = split_xy(df_val, args.target, args.id_col)

        if required_cols is not None:
            X_val, missing_cols_val = align_columns_to_training(X_val, required_cols)
            if missing_cols_val:
                print(f"[WARN] VAL: Added missing columns (filled with 0): {missing_cols_val}")

        proba_val = model.predict_proba(X_val)[:, 1]

        chosen_threshold, sweep_df, sel_info = pick_threshold_from_val(
            y_val=y_val.values,
            proba_val=proba_val,
            mode=args.threshold_mode,
            fixed_threshold=args.threshold,
            target_recall=args.target_recall,
            topk=args.topk
        )

        # Save sweep + selection info
        out_sweep = os.path.join(tables_dir, "val_threshold_sweep.csv")
        sweep_df.to_csv(out_sweep, index=False)

        out_sel = os.path.join(tables_dir, "val_threshold_selection.csv")
        pd.DataFrame([{
            "threshold_mode": args.threshold_mode,
            "chosen_threshold": float(chosen_threshold),
            **{f"info_{k}": v for k, v in sel_info.items()}
        }]).to_csv(out_sel, index=False)

        print(f"[OK] Saved VAL threshold sweep: {out_sweep}")
        print(f"[OK] Saved VAL threshold selection: {out_sel}")
        print(f"[INFO] Chosen threshold from VAL = {chosen_threshold:.6f} (mode={args.threshold_mode})")

    # --------- Harvard evaluation ----------
    print(f"[INFO] Loading Harvard data: {args.data}")
    df = pd.read_csv(args.data)
    X, y = split_xy(df, args.target, args.id_col)

    missing_cols_harvard = []
    if required_cols is not None:
        X, missing_cols_harvard = align_columns_to_training(X, required_cols)
        if missing_cols_harvard:
            print(f"[WARN] Harvard: Added missing columns (filled with 0): {missing_cols_harvard}")
        print(f"[INFO] Using {X.shape[1]} aligned features (matches training).")
    else:
        print("[WARN] Could not detect training feature columns. Proceeding with current columns.")

    proba = model.predict_proba(X)[:, 1]

    # Metrics with chosen threshold
    m = compute_metrics(y.values, proba, chosen_threshold)

    # Extra counts
    pred = (proba >= chosen_threshold).astype(int)
    n_pred_pos = int(pred.sum())

    metrics = pd.DataFrame([{
        "dataset": "harvard_external",
        "model_file": os.path.basename(args.model),
        "threshold_mode": args.threshold_mode,
        "threshold": float(chosen_threshold),
        **m,
        "n": int(len(df)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "predicted_positives": n_pred_pos,
        "n_missing_cols_added_harvard": int(len(missing_cols_harvard)),
        "n_missing_cols_added_val": int(len(missing_cols_val)),
    }])

    out_metrics = os.path.join(tables_dir, "harvard_external_metrics.csv")
    metrics.to_csv(out_metrics, index=False)
    print(f"[OK] Saved Harvard metrics: {out_metrics}")

    # PR curve plot
    pr, rc, _ = precision_recall_curve(y, proba)
    plt.figure()
    plt.plot(rc, pr)
    plt.title("Precision-Recall Curve (Harvard External)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True)

    out_fig = os.path.join(figs_dir, "harvard_pr_curve.png")
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved PR curve: {out_fig}")

    print("[DONE] Harvard external validation finished.")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
