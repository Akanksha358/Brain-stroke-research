# What this step does (layman terms)
# Take the standardized Kaggle CSV (from Step 1)

# Split it into:
#     Train 70%
#     Validation 15%
#     Test 15%
# Make sure each split has roughly the same % of stroke cases (stratified)
# Save the three CSVs to data/splits/
# Harvard stays as-is (used later only for external validation)


import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# =====================
# Paths (project structure)
# =====================
KAGGLE_STD_PATH = Path("results/standardized/kaggle_standardized.csv")
HARVARD_STD_PATH = Path("results/standardized/harvard_standardized.csv")  # not split; just sanity checks

SPLIT_DIR = Path("data/splits")
TABLE_DIR = Path("results/tables")
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# =====================
# Split configuration
# =====================
SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
TARGET_COL = "stroke"

def split_and_save(df: pd.DataFrame) -> dict:
    # 1) Split out test first
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df[TARGET_COL]
    )

    # 2) Split train_val into train + val
    # val fraction relative to the remaining data
    val_frac_of_train_val = VAL_SIZE / (1.0 - TEST_SIZE)

    train, val = train_test_split(
        train_val,
        test_size=val_frac_of_train_val,
        random_state=SEED,
        stratify=train_val[TARGET_COL]
    )

    # Save splits
    train.to_csv(SPLIT_DIR / "kaggle_train.csv", index=False)
    val.to_csv(SPLIT_DIR / "kaggle_val.csv", index=False)
    test.to_csv(SPLIT_DIR / "kaggle_test.csv", index=False)

    return {"train": train, "val": val, "test": test}

def split_stats(df: pd.DataFrame, name: str) -> dict:
    stroke_rate = float(df[TARGET_COL].mean() * 100)
    return {
        "split": name,
        "rows": len(df),
        "stroke_rate_%": round(stroke_rate, 3),
        "stroke_1_count": int(df[TARGET_COL].sum()),
        "stroke_0_count": int((1 - df[TARGET_COL]).sum())
    }

def main():
    # Load standardized Kaggle
    if not KAGGLE_STD_PATH.exists():
        raise FileNotFoundError(
            f"Missing {KAGGLE_STD_PATH}. Run src/01_profile_data.py first."
        )

    kaggle = pd.read_csv(KAGGLE_STD_PATH)

    # Basic sanity checks
    if TARGET_COL not in kaggle.columns:
        raise ValueError(f"'{TARGET_COL}' not found in Kaggle standardized file.")

    # Ensure target is numeric 0/1
    kaggle[TARGET_COL] = pd.to_numeric(kaggle[TARGET_COL], errors="coerce").astype(int)

    # Perform split
    splits = split_and_save(kaggle)

    # Create & save stats table
    stats = pd.DataFrame([
        split_stats(splits["train"], "train"),
        split_stats(splits["val"], "val"),
        split_stats(splits["test"], "test"),
    ])
    stats.to_csv(TABLE_DIR / "kaggle_split_stats.csv", index=False)

    # Harvard check (optional): just confirm file exists for later external validation
    if not HARVARD_STD_PATH.exists():
        print(f"[WARN] {HARVARD_STD_PATH} not found yet (external validation later).")
    else:
        print(f"[OK] Found Harvard standardized file: {HARVARD_STD_PATH}")

    print("[DONE] Saved Kaggle splits:")
    print(" - data/splits/kaggle_train.csv")
    print(" - data/splits/kaggle_val.csv")
    print(" - data/splits/kaggle_test.csv")
    print("[DONE] Saved split stats:")
    print(" - results/tables/kaggle_split_stats.csv")

if __name__ == "__main__":
    main()
