# What this step does (layman terms)

# Takes Kaggle train/val splits
# Cleans + converts columns
# Builds a preprocessing pipeline (encoding, imputing, scaling, missing flags)
# Trains multiple models
# Picks the best model using stroke-friendly metrics (PR-AUC + Recall/F1)
# Saves:
#   best model file
#   comparison results table
#   plots (PR curve, confusion matrix)

import warnings
warnings.filterwarnings("ignore", message="No further splits with positive gain*")

import os
os.environ["LIGHTGBM_VERBOSE"] = "-1"


import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score, recall_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb



# =======================
# Paths
# =======================
TRAIN_PATH = Path("data/splits/kaggle_train.csv")
VAL_PATH   = Path("data/splits/kaggle_val.csv")
TEST_PATH  = Path("data/splits/kaggle_test.csv")

OUT_DIR = Path("results")
MODEL_DIR = OUT_DIR / "models"
TABLE_DIR = OUT_DIR / "tables"
PLOT_DIR = OUT_DIR / "plots"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "stroke"

# Columns
NUM_COLS = ["age", "avg_glucose_level", "bmi"]
BIN_COLS = ["hypertension", "heart_disease"]  # numeric 0/1
CAT_COLS = ["gender", "ever_married", "work_type", "residence_type", "smoking_status"]

# =======================
# Helpers
# =======================

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    # Ensure types
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").astype(int)
    for c in BIN_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(int)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bmi_missing"] = df["bmi"].isna().astype(int)
    df["smoking_missing"] = df["smoking_status"].isna().astype(int)
    return df

def make_preprocessor():
    # Numeric: impute + scale
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Binary: impute (most frequent) no scaling needed
    bin_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    # Categorical: impute + onehot
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("bin", bin_pipe, BIN_COLS + ["bmi_missing", "smoking_missing"]),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop"
    )
    return pre

def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn_fp_fn_tp": confusion_matrix(y, pred).ravel().tolist(),
    }

def get_scale_pos_weight(y: np.ndarray) -> float:
    # For XGBoost/LightGBM: neg/pos
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return float(neg / max(pos, 1))

# =======================
# Main
# =======================

def main():
    # Load splits
    train = add_missing_indicators(load_csv(TRAIN_PATH))
    val   = add_missing_indicators(load_csv(VAL_PATH))
    test  = add_missing_indicators(load_csv(TEST_PATH))

    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET].values
    X_val, y_val     = val.drop(columns=[TARGET]), val[TARGET].values
    X_test, y_test   = test.drop(columns=[TARGET]), test[TARGET].values

    pre = make_preprocessor()
    spw = get_scale_pos_weight(y_train)

    # ============
    # Define models + search spaces
    # ============
    models = []

    # Logistic Regression (class_weight)
    lr = Pipeline(steps=[
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED))
    ])
    lr_space = {
        "clf__C": np.logspace(-3, 2, 20),
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"]
    }
    models.append(("LogReg_balanced", lr, lr_space, False))

    # RandomForest (class_weight)
    rf = Pipeline(steps=[
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ))
    ])
    rf_space = {
        "clf__max_depth": [None, 5, 8, 12, 16],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", None],
    }
    models.append(("RF_balanced", rf, rf_space, False))

    # XGBoost (scale_pos_weight)
    xgb_clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_estimators=800,
        scale_pos_weight=spw,
        n_jobs=-1
    )
    xgb_pipe = Pipeline(steps=[("pre", pre), ("clf", xgb_clf)])
    xgb_space = {
        "clf__max_depth": [2, 3, 4, 5, 6],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__reg_lambda": [1.0, 2.0, 5.0, 10.0],
        "clf__min_child_weight": [1, 3, 5, 10],
    }
    models.append(("XGBoost_spw", xgb_pipe, xgb_space, False))

    # LightGBM (scale_pos_weight)
    lgb_clf = lgb.LGBMClassifier(
        # objective="binary",
        # random_state=42,
        # n_estimators=1500,
        # learning_rate=0.03,
        # num_leaves=63,
        # verbose=-1,
        # # min_child_samples=10,
        # min_child_samples=5,
        # min_split_gain=0.0,
        # subsample=0.9,
        # colsample_bytree=0.9,
        # reg_alpha=0.0,
        # reg_lambda=1.0,
        # scale_pos_weight=19.43,   # IMPORTANT for Kaggle imbalance
        # force_col_wise=True
        objective="binary",
        random_state=42,
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=10,
        min_split_gain=0.0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        scale_pos_weight=19.43,
        force_col_wise=True,
        verbose=-1
    )
    lgb_pipe = Pipeline(steps=[("pre", pre), ("clf", lgb_clf)])
    lgb_space = {
        # "clf__num_leaves": [15, 31, 63, 127],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        # "clf__min_child_samples": [10, 20, 40, 60],
        # "clf__subsample": [0.7, 0.85, 1.0],
        # "clf__colsample_bytree": [0.7, 0.85, 1.0],
        # "clf__reg_lambda": [0.0, 1.0, 3.0, 10.0],
        # "clf__min_split_gain": [0.0, 0.01, 0.05],
        # "clf__min_child_samples": [5, 10, 20, 40],
        "clf__num_leaves": [31, 63, 127],
        # "clf__min_child_samples": [5, 10, 20, 40],
        "clf__min_child_samples": [5, 10, 20],
        "clf__min_split_gain": [0.0, 0.01, 0.05],
        "clf__subsample": [0.7, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.9, 1.0],
        "clf__reg_lambda": [0.5, 1.0, 2.0],
    }
    models.append(("LightGBM_spw", lgb_pipe, lgb_space, False))

    # Optional: SMOTE variant for one strong model (LightGBM + SMOTE)
    # This is a novelty experiment: compare class weights vs SMOTE.
    lgb_smote_pipe = ImbPipeline(steps=[
        ("pre", pre),
        ("smote", SMOTE(random_state=SEED)),
        ("clf", lgb.LGBMClassifier(objective="binary",
        random_state=SEED,
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=10,
        min_split_gain=0.0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        force_col_wise=True,
        n_jobs=-1))])
    lgb_smote_space = {
        "clf__num_leaves": [15, 31, 63, 127],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__min_child_samples": [10, 20, 40, 60],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__reg_lambda": [0.0, 1.0, 3.0, 10.0],
    }
    models.append(("LightGBM_SMOTE", lgb_smote_pipe, lgb_smote_space, True))

    # ============
    # Search & evaluate
    # ============
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = []
    best_model = None
    best_name = None
    best_score = -1.0

    for name, pipe, space, is_smote in models:
        print(f"\n[TRAIN] {name} (SMOTE={is_smote})")

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=space,
            n_iter=25,               # increase to 50 for stronger tuning
            scoring="average_precision",  # PR-AUC (best for imbalance)
            cv=cv,
            random_state=SEED,
            n_jobs=-1,
            verbose=0
        )
        search.fit(X_train, y_train)

        best_pipe = search.best_estimator_

        # Evaluate on validation
        val_metrics = evaluate(best_pipe, X_val, y_val)
        val_metrics.update({
            "model": name,
            "best_params": json.dumps(search.best_params_),
            "smote": is_smote
        })
        results.append(val_metrics)

        # Choose best by PR-AUC then recall
        score = val_metrics["pr_auc"] * 0.7 + val_metrics["recall"] * 0.3
        if score > best_score:
            best_score = score
            best_model = best_pipe
            best_name = name

        print(f"[VAL] PR-AUC={val_metrics['pr_auc']:.4f} | Recall={val_metrics['recall']:.4f} | F1={val_metrics['f1']:.4f}")

    # Save comparison table
    res_df = pd.DataFrame(results).sort_values(by=["pr_auc", "recall"], ascending=False)
    res_df.to_csv(TABLE_DIR / "kaggle_val_model_comparison.csv", index=False)

    print("\n[BEST on VAL]", best_name)

    # Retrain best model on Train+Val
    full = pd.concat([train, val], ignore_index=True)
    X_full, y_full = full.drop(columns=[TARGET]), full[TARGET].values
    best_model.fit(X_full, y_full)

    # Evaluate on Kaggle Test
    test_metrics = evaluate(best_model, X_test, y_test)
    test_metrics["model"] = best_name
    pd.DataFrame([test_metrics]).to_csv(TABLE_DIR / "kaggle_test_best_model_metrics.csv", index=False)

    # Save model
    model_path = MODEL_DIR / "best_model_kaggle.joblib"
    joblib.dump(best_model, model_path)

    print("\n[SAVED]")
    print(" -", TABLE_DIR / "kaggle_val_model_comparison.csv")
    print(" -", TABLE_DIR / "kaggle_test_best_model_metrics.csv")
    print(" -", model_path)

if __name__ == "__main__":
    main()
