"""
Home Credit: raw data cleaning
==============================

Input:
    train.csv
    test.csv

Output:
    train_clean.csv
    test_clean.csv
    eda_checks.txt

Cleaning decisions follow the EDA decisions supplied by the user:
- DAYS_EMPLOYED == 365243 -> DAYS_EMPLOYED_ANOM = 1 and DAYS_EMPLOYED = NaN
- Drop AGE_YEARS / EMPLOYED_YEARS if already present
- Add missingness flags for EXT_SOURCE_1/2/3 and OWN_CAR_AGE
- Strip whitespace from text columns
- CODE_GENDER == 'XNA' -> missing
- Fill missing text categories with 'Missing'
- Keep outliers and duplicate rows
- Keep SK_ID_CURR for submission; the modeling script excludes it
"""

import warnings
import numpy as np
import pandas as pd
import os
import sys
warnings.filterwarnings("ignore")

# Usage: python src/data_cleaning.py [data_dir]   (default: ./data)
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
PLACEHOLDER = 365243

# Keep False: removing rows would change row alignment with saved OOF predictions.
DROP_DUPLICATE_ROWS = False


def say(message="", log=None):
    print(message)
    if log is not None:
        log.append(str(message))


def clean_dataframe(df):
    df = df.copy()

    # DAYS_EMPLOYED placeholder.
    if "DAYS_EMPLOYED" in df.columns:
        days = pd.to_numeric(df["DAYS_EMPLOYED"], errors="coerce")
        df["DAYS_EMPLOYED_ANOM"] = (days == PLACEHOLDER).astype("int8")
        df["DAYS_EMPLOYED"] = days.replace(PLACEHOLDER, np.nan)

    # Keep one representation per variable.
    df = df.drop(
        columns=[
            col for col in ["AGE_YEARS", "EMPLOYED_YEARS"]
            if col in df.columns
        ],
        errors="ignore",
    )

    # Missingness indicators.
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "OWN_CAR_AGE"]:
        if col in df.columns:
            df[f"{col}_NA"] = df[col].isna().astype("int8")

    # Normalize text columns and categorical missing values.
    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    for col in text_cols:
        values = df[col].astype("string").str.strip()
        if col == "CODE_GENDER":
            values = values.replace("XNA", pd.NA)
        df[col] = values.fillna("Missing").astype(object)

    # Defensive handling for numeric infinities.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    return df


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    log = []

    say("=== RAW DATA CHECKS ===", log)
    say(f"Train shape: {train.shape}", log)
    say(f"Test shape:  {test.shape}", log)
    say(f"Duplicated full rows - train: {train.duplicated().sum()}, "
        f"test: {test.duplicated().sum()}", log)

    if ID_COL in train.columns and ID_COL in test.columns:
        say(f"Duplicated {ID_COL} - train: {train[ID_COL].duplicated().sum()}, "
            f"test: {test[ID_COL].duplicated().sum()}", log)
        overlap = len(set(train[ID_COL]).intersection(set(test[ID_COL])))
        say(f"IDs appearing in both train and test: {overlap}", log)

    say("\n=== RAW TRAIN MISSING VALUES ===", log)
    missing = pd.DataFrame({
        "missing": train.isna().sum(),
        "missing_pct": (train.isna().mean() * 100).round(2),
    })
    missing = missing[missing["missing"] > 0].sort_values(
        "missing", ascending=False
    )
    say(missing.to_string(), log)

    say("\n=== TRAIN / TEST MISSING RATE DIFFERENCES ===", log)
    common_cols = [col for col in train.columns if col in test.columns]
    comparison = pd.DataFrame({
        "train_missing_pct": train[common_cols].isna().mean() * 100,
        "test_missing_pct": test[common_cols].isna().mean() * 100,
    }).round(2)
    comparison["absolute_difference"] = (
        comparison["train_missing_pct"] - comparison["test_missing_pct"]
    ).abs().round(2)
    say(
        comparison[
            (comparison["train_missing_pct"] > 0)
            | (comparison["test_missing_pct"] > 0)
        ].sort_values("absolute_difference", ascending=False)
        .head(20).to_string(),
        log,
    )

    say("\n=== RAW CATEGORICAL CARDINALITY ===", log)
    for col in train.select_dtypes(include=["object", "string"]).columns:
        test_nunique = test[col].nunique(dropna=True) if col in test else "n/a"
        say(
            f"{col:<28} train={train[col].nunique(dropna=True):<5} "
            f"test={test_nunique}",
            log,
        )

    if DROP_DUPLICATE_ROWS:
        train = train.drop_duplicates().reset_index(drop=True)

    train_clean = clean_dataframe(train)
    test_clean = clean_dataframe(test)

    # Test should have exactly the same feature columns as train, excluding target.
    train_feature_cols = [
        col for col in train_clean.columns if col != TARGET
    ]

    for col in train_feature_cols:
        if col not in test_clean.columns:
            test_clean[col] = np.nan

    extra_test_cols = [
        col for col in test_clean.columns
        if col not in train_feature_cols
    ]
    if extra_test_cols:
        test_clean = test_clean.drop(columns=extra_test_cols)

    test_clean = test_clean[train_feature_cols]

    say("\n=== AFTER CLEANING ===", log)
    say(f"train_clean shape: {train_clean.shape}", log)
    say(f"test_clean shape:  {test_clean.shape}", log)

    if "DAYS_EMPLOYED_ANOM" in train_clean.columns:
        anomaly_count = int(train_clean["DAYS_EMPLOYED_ANOM"].sum())
        say(f"DAYS_EMPLOYED placeholder rows: {anomaly_count}", log)
        if TARGET in train_clean.columns and anomaly_count:
            anomaly_rate = (
                train_clean.loc[
                    train_clean["DAYS_EMPLOYED_ANOM"] == 1, TARGET
                ].mean() * 100
            )
            say(f"Default rate among placeholder rows: {anomaly_rate:.2f}%", log)

    if TARGET in train_clean.columns:
        say(f"Overall target rate: {train_clean[TARGET].mean() * 100:.2f}%", log)

    numeric_missing = int(
        train_clean.select_dtypes(include=[np.number]).isna().sum().sum()
    )
    say(
        f"Remaining numeric missing cells (intentionally retained): "
        f"{numeric_missing}",
        log,
    )

    train_clean.to_csv(os.path.join(DATA_DIR, "train_clean.csv"), index=False)
    test_clean.to_csv(os.path.join(DATA_DIR, "test_clean.csv"), index=False)

    with open(os.path.join(DATA_DIR, "eda_checks.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(log))

    print("\nSaved train_clean.csv, test_clean.csv, eda_checks.txt")


if __name__ == "__main__":
    main()
