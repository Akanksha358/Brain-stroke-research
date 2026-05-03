# Explainability with SHAP:
# - global SHAP summary (beeswarm + bar)
# - per-case SHAP waterfall for n cases
#
# Saves:
#   results/figures/shap_summary_beeswarm.png
#   results/figures/shap_summary_bar.png
#   results/figures/shap_case_<id or row>.png
#   results/tables/shap_cases.csv

import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_required_input_columns(model):
    """Recover raw input column names the pipeline/model was fit on (best-effort)."""
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        return list(cols)

    try:
        if hasattr(model, "named_steps"):
            pre = model.named_steps.get("pre", None)
            if pre is not None and hasattr(pre, "feature_names_in_"):
                return list(pre.feature_names_in_)
    except Exception:
        pass

    return None


def align_columns_to_training(X: pd.DataFrame, required_cols):
    """Add missing columns with 0 and reorder/subset to match required_cols exactly."""
    X_aligned = X.copy()
    missing = [c for c in required_cols if c not in X_aligned.columns]
    for c in missing:
        X_aligned[c] = 0
    X_aligned = X_aligned[required_cols]
    return X_aligned, missing


def unwrap_frozen_estimator(est):
    """
    sklearn FrozenEstimator wraps a fitted estimator and SHAP can't read it.
    Unwrap recursively until the real estimator is reached.
    """
    seen = set()
    while True:
        key = (type(est).__name__, id(est))
        if key in seen:
            break
        seen.add(key)

        name = type(est).__name__
        if name == "FrozenEstimator" or "Frozen" in name:
            for attr in ["estimator", "estimator_", "_estimator", "base_estimator", "base_estimator_"]:
                if hasattr(est, attr):
                    inner = getattr(est, attr)
                    if inner is not None and inner is not est:
                        est = inner
                        break
            else:
                break
        else:
            break
    return est


def unwrap_estimator_for_shap(est):
    """
    Unwrap common wrappers:
    - CalibratedClassifierCV -> calibrated_classifiers_[0].estimator
    - FrozenEstimator
    """
    name = type(est).__name__

    # CalibratedClassifierCV: grab the underlying estimator used by the calibrator
    if hasattr(est, "calibrated_classifiers_"):
        try:
            cc = est.calibrated_classifiers_[0]
            if hasattr(cc, "estimator"):
                base = cc.estimator
                base = unwrap_frozen_estimator(base)
                return base, f"{name}->calibrated_classifiers_[0].estimator"
        except Exception:
            pass

    # other wrappers
    for attr in ["estimator", "base_estimator", "base_estimator_", "estimator_"]:
        if hasattr(est, attr):
            base = getattr(est, attr)
            if base is not None:
                base = unwrap_frozen_estimator(base)
                return base, f"{name}->{attr}"

    est = unwrap_frozen_estimator(est)
    return est, type(est).__name__


def get_preprocessor_and_estimator(model):
    """Handle Pipeline vs plain estimator."""
    if isinstance(model, Pipeline):
        steps = model.named_steps
        # "pre" is your ColumnTransformer in your project scripts
        pre = steps.get("pre", None)
        est = list(steps.values())[-1]
        return pre, est
    return None, model


def feature_names_after_preprocess(pre, X_raw):
    """Best effort to get feature names from a ColumnTransformer."""
    if pre is None:
        return list(X_raw.columns)

    if hasattr(pre, "get_feature_names_out"):
        try:
            return list(pre.get_feature_names_out())
        except Exception:
            pass

    # fallback
    try:
        d = pre.transform(X_raw).shape[1]
        return [f"f_{i}" for i in range(d)]
    except Exception:
        return list(X_raw.columns)


def to_dense(X_mat):
    """Convert sparse to dense if needed."""
    try:
        import scipy.sparse as sp
        if sp.issparse(X_mat):
            return X_mat.toarray()
    except Exception:
        pass
    return np.asarray(X_mat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to joblib model (calibrated pipeline ok).")
    ap.add_argument("--data", required=True, help="CSV to compute SHAP on (typically val).")
    ap.add_argument("--target", required=True, help="Target column name, e.g. stroke")
    ap.add_argument("--id_col", default=None, help="Optional ID column name, e.g. id")
    ap.add_argument("--reports_dir", default="results", help="Base results dir")
    ap.add_argument("--max_rows", type=int, default=5000, help="Max rows used for SHAP computations (speed).")
    ap.add_argument("--background_rows", type=int, default=512, help="Background rows for SHAP (speed).")
    ap.add_argument("--case_mode", default="top_risk", choices=["top_risk", "random", "by_id"])
    ap.add_argument("--case_ids", default="", help="Comma-separated IDs if case_mode=by_id")
    ap.add_argument("--n_cases", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tables_dir = os.path.join(args.reports_dir, "tables")
    figs_dir = os.path.join(args.reports_dir, "figures")
    ensure_dir(tables_dir)
    ensure_dir(figs_dir)

    try:
        import shap
        from shap.utils._exceptions import InvalidModelError
    except Exception as e:
        raise SystemExit(
            "SHAP is not installed. Run:\n  pip install shap\n"
            f"Original error: {e}"
        )

    print(f"[INFO] Loading model: {args.model}")
    model = joblib.load(args.model)

    print(f"[INFO] Loading data: {args.data}")
    df = pd.read_csv(args.data)

    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not found in data.")

    y = df[args.target].astype(int)

    # -------- Robust ID handling (fallback if id_col missing) --------
    if args.id_col and args.id_col in df.columns:
        id_all = df[args.id_col]
        id_label = args.id_col
    else:
        id_all = pd.Series(np.arange(len(df)), name="row_id")
        id_label = "row_id"
        if args.id_col:
            print(f"[WARN] id_col='{args.id_col}' not found in CSV. Using synthetic '{id_label}' instead.")
    # ---------------------------------------------------------------

    drop_cols = [args.target]
    if args.id_col and args.id_col in df.columns:
        drop_cols.append(args.id_col)
    X_raw = df.drop(columns=drop_cols)

    # Align raw columns to what the saved model expects
    required_cols = get_required_input_columns(model)
    missing_cols = []
    if required_cols is not None:
        X_raw, missing_cols = align_columns_to_training(X_raw, required_cols)
        if missing_cols:
            print(f"[WARN] Added missing columns (filled with 0): {missing_cols}")
        print(f"[INFO] Using {X_raw.shape[1]} aligned raw features.")

    rng = np.random.default_rng(args.seed)
    n = len(X_raw)

    if n > args.max_rows:
        idx = rng.choice(n, size=args.max_rows, replace=False)
        X_raw_small = X_raw.iloc[idx].reset_index(drop=True)
        y_small = y.iloc[idx].reset_index(drop=True)
        id_small = id_all.iloc[idx].reset_index(drop=True)
        print(f"[INFO] Subsampled rows for SHAP: {args.max_rows} / {n}")
    else:
        X_raw_small = X_raw.reset_index(drop=True)
        y_small = y.reset_index(drop=True)
        id_small = id_all.reset_index(drop=True)

    # Outer pipeline pieces (could be pre + calibrated classifier)
    outer_pre, outer_last = get_preprocessor_and_estimator(model)

    # Unwrap the estimator used for calibration
    unwrapped, unwrap_path = unwrap_estimator_for_shap(outer_last)
    print(f"[INFO] Unwrapped estimator for SHAP: {type(unwrapped).__name__} (unwrap={unwrap_path})")

    # If the unwrapped estimator is a Pipeline, SHAP can't use it directly.
    # Use its internal preprocessor + final tree model.
    shap_pre = outer_pre
    tree_model = unwrapped

    if isinstance(unwrapped, Pipeline):
        inner_pre, inner_last = get_preprocessor_and_estimator(unwrapped)
        shap_pre = inner_pre  # use the pre that matches the tree model
        tree_model = inner_last
        print(f"[INFO] Base estimator is Pipeline -> using inner tree model: {type(tree_model).__name__}")

    # Transform input for SHAP with the correct preprocessor
    if shap_pre is not None:
        X_mat = shap_pre.transform(X_raw_small)
        feat_names = feature_names_after_preprocess(shap_pre, X_raw_small)
    else:
        X_mat = X_raw_small.values
        feat_names = list(X_raw_small.columns)

    X_dense = to_dense(X_mat)

    # Background sample
    b = min(args.background_rows, len(X_dense))
    bg_idx = rng.choice(len(X_dense), size=b, replace=False)
    X_bg = X_dense[bg_idx]

    # Build explainer
    try:
        explainer = shap.TreeExplainer(tree_model, data=X_bg)
    except InvalidModelError:
        if hasattr(tree_model, "booster_"):
            print("[WARN] TreeExplainer didn't accept estimator; using booster_ instead.")
            explainer = shap.TreeExplainer(tree_model.booster_, data=X_bg)
        else:
            raise

    # SHAP values
    shap_vals = explainer.shap_values(X_dense)
    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        shap_vals = shap_vals[1]

    # Global plots
    out_beeswarm = os.path.join(figs_dir, "shap_summary_beeswarm.png")
    out_bar = os.path.join(figs_dir, "shap_summary_bar.png")

    plt.figure()
    shap.summary_plot(shap_vals, X_dense, feature_names=feat_names, show=False)
    plt.savefig(out_beeswarm, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved SHAP beeswarm: {out_beeswarm}")

    plt.figure()
    shap.summary_plot(shap_vals, X_dense, feature_names=feat_names, plot_type="bar", show=False)
    plt.savefig(out_bar, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved SHAP bar: {out_bar}")

    # Case selection uses the full model pipeline for probabilities (calibrated)
    proba = model.predict_proba(X_raw_small)[:, 1]

    if args.case_mode == "by_id":
        wanted = [s.strip() for s in args.case_ids.split(",") if s.strip()]
        if not wanted:
            raise ValueError("Provide --case_ids when case_mode=by_id.")

        # Match against the id_small values (string compare)
        case_rows = []
        id_small_str = id_small.astype(str).values
        for w in wanted:
            matches = np.where(id_small_str == str(w))[0]
            if len(matches) == 0:
                print(f"[WARN] ID not found in sampled SHAP data: {w}")
            else:
                case_rows.append(int(matches[0]))
        case_rows = case_rows[: args.n_cases]

    elif args.case_mode == "random":
        case_rows = list(rng.choice(len(X_raw_small), size=min(args.n_cases, len(X_raw_small)), replace=False))
    else:
        case_rows = list(np.argsort(-proba)[: min(args.n_cases, len(proba))])

    cases_out = []

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]

    for i, row_idx in enumerate(case_rows, start=1):
        case_id_raw = id_small.iloc[row_idx] if id_small is not None else None
        case_id = "" if (case_id_raw is None or pd.isna(case_id_raw)) else str(case_id_raw)

        sv_row = shap_vals[row_idx, :]
        exp = shap.Explanation(
            values=sv_row,
            base_values=base_value,
            data=X_dense[row_idx, :],
            feature_names=feat_names,
        )

        plt.figure()
        shap.plots.waterfall(exp, show=False, max_display=15)

        # Always stable + non-empty filename suffix
        suffix = f"{id_label}_{case_id}" if case_id != "" else f"row_{row_idx}"
        out_case = os.path.join(figs_dir, f"shap_case_{suffix}.png")
        plt.savefig(out_case, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[OK] Saved case SHAP: {out_case}")

        abs_idx = np.argsort(-np.abs(sv_row))[:10]
        top_feats = [(feat_names[j], float(sv_row[j])) for j in abs_idx]

        cases_out.append(
            {
                "case_rank": i,
                "case_id_col": id_label,
                "case_id": case_id if case_id != "" else f"row_{row_idx}",
                "row_index_in_shap_data": int(row_idx),
                "true_label": int(y_small.iloc[row_idx]),
                "pred_proba": float(proba[row_idx]),
                "top_features": "; ".join([f"{f}:{v:+.4f}" for f, v in top_feats]),
                "n_missing_cols_added": int(len(missing_cols)),
            }
        )

    out_cases_csv = os.path.join(tables_dir, "shap_cases.csv")
    pd.DataFrame(cases_out).to_csv(out_cases_csv, index=False)
    print(f"[OK] Saved case summary table: {out_cases_csv}")

    print("[DONE] Explainability finished.")


if __name__ == "__main__":
    main()
