# Compare Kaggle vs Harvard distribution shift + missingness shift
# Saves:
#   results/tables/shift_numeric_summary.csv
#   results/tables/shift_numeric_tests.csv
#   results/tables/missingness_compare.csv
#   results/figures/shift_hist_<col>.png
#   results/figures/shift_cdf_<col>.png
#   results/figures/missingness_smoking_status.png

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def numeric_summary(df: pd.DataFrame, cols, dataset_name: str) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in df.columns:
            rows.append({
                "dataset": dataset_name,
                "column": c,
                "present": False,
                "n": 0,
                "missing": np.nan,
                "missing_pct": np.nan,
                "mean": np.nan,
                "std": np.nan,
                "p05": np.nan,
                "p25": np.nan,
                "p50": np.nan,
                "p75": np.nan,
                "p95": np.nan,
                "min": np.nan,
                "max": np.nan,
            })
            continue

        x = coerce_numeric(df[c])
        n = int(len(x))
        miss = int(x.isna().sum())
        x2 = x.dropna().astype(float)

        if len(x2) == 0:
            rows.append({
                "dataset": dataset_name,
                "column": c,
                "present": True,
                "n": n,
                "missing": miss,
                "missing_pct": 100.0 * miss / max(1, n),
                "mean": np.nan,
                "std": np.nan,
                "p05": np.nan,
                "p25": np.nan,
                "p50": np.nan,
                "p75": np.nan,
                "p95": np.nan,
                "min": np.nan,
                "max": np.nan,
            })
            continue

        qs = np.percentile(x2, [5, 25, 50, 75, 95])
        rows.append({
            "dataset": dataset_name,
            "column": c,
            "present": True,
            "n": n,
            "missing": miss,
            "missing_pct": 100.0 * miss / max(1, n),
            "mean": float(np.mean(x2)),
            "std": float(np.std(x2, ddof=1)) if len(x2) > 1 else 0.0,
            "p05": float(qs[0]),
            "p25": float(qs[1]),
            "p50": float(qs[2]),
            "p75": float(qs[3]),
            "p95": float(qs[4]),
            "min": float(np.min(x2)),
            "max": float(np.max(x2)),
        })

    return pd.DataFrame(rows)


def try_ks_test(a: np.ndarray, b: np.ndarray):
    """
    Try scipy KS test; if scipy not installed, return NaNs.
    """
    try:
        from scipy.stats import ks_2samp
        stat, p = ks_2samp(a, b)
        return float(stat), float(p)
    except Exception:
        return np.nan, np.nan


def wasserstein_distance_safe(a: np.ndarray, b: np.ndarray):
    """
    Try scipy Wasserstein distance; if scipy not installed, return NaN.
    """
    try:
        from scipy.stats import wasserstein_distance
        return float(wasserstein_distance(a, b))
    except Exception:
        return np.nan


def plot_hist_overlay(a: np.ndarray, b: np.ndarray, col: str, out_path: str, label_a: str, label_b: str):
    # Shared bins from combined data (stable comparison)
    combined = np.concatenate([a, b])
    if combined.size == 0:
        return

    # Use robust binning: 50 bins between 1st and 99th percentile
    lo, hi = np.percentile(combined, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = np.min(combined), np.max(combined)
        if lo == hi:
            return

    bins = np.linspace(lo, hi, 50)

    plt.figure()
    plt.hist(a, bins=bins, density=True, alpha=0.5, label=label_a)
    plt.hist(b, bins=bins, density=True, alpha=0.5, label=label_b)
    plt.title(f"Distribution Shift (Histogram): {col}")
    plt.xlabel(col)
    plt.ylabel("Density")
    plt.grid(True)
    plt.legend()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_cdf(a: np.ndarray, b: np.ndarray, col: str, out_path: str, label_a: str, label_b: str):
    if a.size == 0 or b.size == 0:
        return

    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    ya = np.arange(1, len(a_sorted) + 1) / len(a_sorted)
    yb = np.arange(1, len(b_sorted) + 1) / len(b_sorted)

    plt.figure()
    plt.plot(a_sorted, ya, label=label_a)
    plt.plot(b_sorted, yb, label=label_b)
    plt.title(f"Distribution Shift (CDF): {col}")
    plt.xlabel(col)
    plt.ylabel("CDF")
    plt.grid(True)
    plt.legend()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def missingness_table(df: pd.DataFrame, cols, dataset_name: str) -> pd.DataFrame:
    rows = []
    n = len(df)
    for c in cols:
        if c not in df.columns:
            rows.append({
                "dataset": dataset_name,
                "column": c,
                "present": False,
                "n": n,
                "missing": np.nan,
                "missing_pct": np.nan,
            })
        else:
            miss = int(df[c].isna().sum())
            rows.append({
                "dataset": dataset_name,
                "column": c,
                "present": True,
                "n": n,
                "missing": miss,
                "missing_pct": 100.0 * miss / max(1, n),
            })
    return pd.DataFrame(rows)


def plot_smoking_missingness(kaggle: pd.DataFrame, harvard: pd.DataFrame, col: str, out_path: str):
    # For smoking_status, "missing" could be NaN or explicit "Unknown" depending on dataset.
    # We'll report NaN-missing and also "Unknown"-rate if exists.

    def rates(df):
        n = len(df)
        if col not in df.columns:
            return (np.nan, np.nan, np.nan)
        s = df[col]
        nan_rate = 100.0 * s.isna().mean()
        unk_rate = np.nan
        if s.dtype == object:
            unk_rate = 100.0 * (s.astype(str).str.strip().str.lower().eq("unknown")).mean()
        return (nan_rate, unk_rate, 100.0 - nan_rate)

    k_nan, k_unk, _ = rates(kaggle)
    h_nan, h_unk, _ = rates(harvard)

    labels = ["Kaggle", "Harvard"]
    x = np.arange(len(labels))
    width = 0.35

    plt.figure()
    plt.bar(x - width / 2, [k_nan, h_nan], width, label="NaN missing (%)")
    if not (np.isnan(k_unk) and np.isnan(h_unk)):
        plt.bar(x + width / 2, [k_unk, h_unk], width, label='"Unknown" value (%)')

    plt.title(f"Missingness Comparison: {col}")
    plt.ylabel("Percent")
    plt.xticks(x, labels)
    plt.grid(True, axis="y")
    plt.legend()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", required=True, help="Path to Kaggle standardized CSV (e.g., results/standardized/kaggle_standardized.csv)")
    ap.add_argument("--harvard", required=True, help="Path to Harvard standardized CSV (e.g., results/standardized/harvard_standardized.csv)")
    ap.add_argument("--reports_dir", default="results", help="Base results directory (default: results)")
    ap.add_argument("--numeric_cols", default="age,bmi,avg_glucose_level",
                    help="Comma-separated numeric columns to compare (default: age,bmi,avg_glucose_level)")
    ap.add_argument("--missing_cols", default="smoking_status",
                    help="Comma-separated columns for missingness compare (default: smoking_status)")
    args = ap.parse_args()

    figs_dir = os.path.join(args.reports_dir, "figures")
    tables_dir = os.path.join(args.reports_dir, "tables")
    ensure_dir(figs_dir)
    ensure_dir(tables_dir)

    print(f"[INFO] Loading Kaggle: {args.kaggle}")
    df_k = safe_read_csv(args.kaggle)
    print(f"[INFO] Loading Harvard: {args.harvard}")
    df_h = safe_read_csv(args.harvard)

    numeric_cols = [c.strip() for c in args.numeric_cols.split(",") if c.strip()]
    missing_cols = [c.strip() for c in args.missing_cols.split(",") if c.strip()]

    # ---- Numeric summaries
    sum_k = numeric_summary(df_k, numeric_cols, "kaggle")
    sum_h = numeric_summary(df_h, numeric_cols, "harvard")
    summary = pd.concat([sum_k, sum_h], ignore_index=True)
    out_summary = os.path.join(tables_dir, "shift_numeric_summary.csv")
    summary.to_csv(out_summary, index=False)
    print(f"[OK] Saved numeric summaries: {out_summary}")

    # ---- Shift tests per numeric column
    test_rows = []
    for c in numeric_cols:
        if c not in df_k.columns or c not in df_h.columns:
            test_rows.append({
                "column": c,
                "present_in_kaggle": c in df_k.columns,
                "present_in_harvard": c in df_h.columns,
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
                "wasserstein": np.nan,
                "kaggle_n": 0,
                "harvard_n": 0,
            })
            continue

        a = coerce_numeric(df_k[c]).dropna().astype(float).values
        b = coerce_numeric(df_h[c]).dropna().astype(float).values

        ks_stat, ks_p = try_ks_test(a, b)
        wd = wasserstein_distance_safe(a, b)

        test_rows.append({
            "column": c,
            "present_in_kaggle": True,
            "present_in_harvard": True,
            "ks_stat": ks_stat,
            "ks_pvalue": ks_p,
            "wasserstein": wd,
            "kaggle_n": int(len(a)),
            "harvard_n": int(len(b)),
        })

        # plots
        out_hist = os.path.join(figs_dir, f"shift_hist_{c}.png")
        out_cdf = os.path.join(figs_dir, f"shift_cdf_{c}.png")
        plot_hist_overlay(a, b, c, out_hist, "Kaggle", "Harvard")
        plot_cdf(a, b, c, out_cdf, "Kaggle", "Harvard")
        print(f"[OK] Saved plots for {c}: {out_hist}, {out_cdf}")

    tests = pd.DataFrame(test_rows)
    out_tests = os.path.join(tables_dir, "shift_numeric_tests.csv")
    tests.to_csv(out_tests, index=False)
    print(f"[OK] Saved numeric shift tests: {out_tests}")

    # ---- Missingness compare
    miss_k = missingness_table(df_k, missing_cols, "kaggle")
    miss_h = missingness_table(df_h, missing_cols, "harvard")
    miss = pd.concat([miss_k, miss_h], ignore_index=True)
    out_miss = os.path.join(tables_dir, "missingness_compare.csv")
    miss.to_csv(out_miss, index=False)
    print(f"[OK] Saved missingness table: {out_miss}")

    # Smoking-specific plot (if requested)
    if "smoking_status" in missing_cols:
        out_smoke = os.path.join(figs_dir, "missingness_smoking_status.png")
        plot_smoking_missingness(df_k, df_h, "smoking_status", out_smoke)
        print(f"[OK] Saved smoking missingness plot: {out_smoke}")

    print("[DONE] Shift analysis finished.")


if __name__ == "__main__":
    main()
