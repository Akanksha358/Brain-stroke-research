# What this script does (layman terms)
# Reads both CSV files (Kaggle + Harvard)
# Makes the column names clean and consistent (lowercase, no spaces)
# Drops id because it’s just an identifier, not a real health factor
# Forces correct data types (stroke/heart_disease/hypertension as numbers; others as categories)
# Creates two important tables:
# dataset size + stroke rate
# missing values % per column (Kaggle vs Harvard)

import pandas as pd
from pathlib import Path


KAGGLE_PATH = Path("data/healthcare-dataset-stroke-data.csv")
HARVARD_PATH = Path("data/Strokesdataset.csv")

OUT_STD_DIR = Path("results/standardized")
OUT_TABLE_DIR = Path("results/tables")
OUT_STD_DIR.mkdir(parents=True, exist_ok=True)
OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ---- which columns should exist (after standardizing) ----
EXPECTED_COLS = [
    "gender","age","hypertension","heart_disease","ever_married","work_type",
    "residence_type","avg_glucose_level","bmi","smoking_status","stroke"
]

CATEGORICAL_COLS = ["gender","ever_married","work_type","residence_type","smoking_status"]
INT_COLS = ["stroke","hypertension","heart_disease"]
FLOAT_COLS = ["age","avg_glucose_level","bmi"]

def load_and_standardize(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 1) lowercase + strip spaces in column names
    df.columns = [c.strip().lower() for c in df.columns]

    # common variants fix (optional safety)
    rename_map = {
        "residence_type": "residence_type",
        "avg_glucose_level": "avg_glucose_level",
        "heart disease": "heart_disease",
        "heart_disease ": "heart_disease",
    }
    df = df.rename(columns=rename_map)

    # 2) drop id (not a real predictive feature)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # 3) verify expected columns exist
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    if missing:
        raise ValueError(f"Missing expected columns in {path.name}: {missing}")
    if extra:
        print(f"[INFO] Extra columns in {path.name} (kept): {extra}")

    # 4) enforce datatypes (safe conversions)
    for c in INT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    for c in FLOAT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype("category")

    return df

def profile(df: pd.DataFrame, name: str) -> dict:
    stroke_rate = float(df["stroke"].mean() * 100) if df["stroke"].notna().any() else float("nan")
    return {"dataset": name, "rows": len(df), "cols": df.shape[1], "stroke_rate_%": stroke_rate}

def missingness(df: pd.DataFrame) -> pd.Series:
    return (df.isna().mean() * 100).round(3)

# ---- load + standardize ----
kaggle = load_and_standardize(KAGGLE_PATH)
harvard = load_and_standardize(HARVARD_PATH)

# ---- save standardized copies ----
kaggle.to_csv(OUT_STD_DIR / "kaggle_standardized.csv", index=False)
harvard.to_csv(OUT_STD_DIR / "harvard_standardized.csv", index=False)

# ---- save profile + missingness tables ----
profiles = pd.DataFrame([profile(kaggle, "kaggle"), profile(harvard, "harvard")])
profiles.to_csv(OUT_TABLE_DIR / "dataset_profiles.csv", index=False)

miss = pd.DataFrame({
    "column": EXPECTED_COLS,
    "kaggle_missing_%": [missingness(kaggle).get(c, 0.0) for c in EXPECTED_COLS],
    "harvard_missing_%": [missingness(harvard).get(c, 0.0) for c in EXPECTED_COLS],
})
miss.to_csv(OUT_TABLE_DIR / "missingness_compare.csv", index=False)

print("Saved:")
print(" -", OUT_STD_DIR / "kaggle_standardized.csv")
print(" -", OUT_STD_DIR / "harvard_standardized.csv")
print(" -", OUT_TABLE_DIR / "dataset_profiles.csv")
print(" -", OUT_TABLE_DIR / "missingness_compare.csv")


