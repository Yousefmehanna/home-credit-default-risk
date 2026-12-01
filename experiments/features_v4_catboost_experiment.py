"""
Home Credit: cleaned data + LightGBM feature experiments
========================================================

Input:
    train.csv and test.csv (default), or train_clean.csv and test_clean.csv
    if the default files are not present.

Run:
    python features_v4_groups.py            (same as "groups")
    python features_v4_groups.py groups
        Feature-group experiment (identical CV splits and parameters):
            baseline (loan segmentation K=4)
            baseline + external-source features
            baseline + credit-burden features
            baseline + employment-stability features
            baseline + all three groups
        Saves feature_group_comparison.csv.

    python features_v4_groups.py repeat [seed]
        Runs the repeat-applicant comparison for one seed.

    python features_v4_ext_source_test.py ext_impute
        Runs the controlled three-way comparison at fixed seed 42:
            A: loan baseline
            B: loan + repeat_within_set
            C: loan + repeat_within_set + predicted missing EXT_SOURCE values
        Saves ext_source_imputation_comparison_seed42.csv.
        Needs train.csv, test.csv, and repeat_features_within_set.csv.

    python features_v4_ext_source_test_within_set.py within_set_multi
        Runs A/B/C within-set comparison across seeds 21, 42, 7, 100, 2026.
        Saves within_set_multi_seed_summary.csv and per-seed comparison files.

    python features_v4_groups.py ablation
        Runs the original baseline vs. cluster-count comparison.

    python features_v4_groups.py final
        Trains the selected final configuration and saves:
            oof_lgb2.npy
            test_lgb2.npy
            submission_lgb2.csv

Important:
- Reads train.csv/test.csv by default; falls back to train_clean.csv/test_clean.csv.
- No additional Home Credit relational tables are required.
- SK_ID_CURR is retained only for submission, never used as a feature.
- Loan segmentation is fitted independently inside each CV training fold.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMRegressor
from catboost import CatBoostClassifier, Pool
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. SETTINGS
# ============================================================

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
CLEAN_TRAIN_FALLBACK = "train_clean.csv"
CLEAN_TEST_FALLBACK = "test_clean.csv"
SAMPLE_SUBMISSION_PATH = "sample_submission.csv"

# Use the directory containing this script for input and output files.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

N_SPLITS = 5
RANDOM_STATE = 42

PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "n_estimators": 5000,
    "num_leaves": 15,
    "max_depth": -1,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 5.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}



FINAL_PARAMS = {**PARAMS, "learning_rate": 0.02}
EARLY_STOPPING_ROUNDS = 200

# CatBoost experiment settings. LightGBM parameters are not changed.
CATBOOST_PARAMS = {
    "iterations": 5000,
    "learning_rate": 0.03,
    "depth": 6,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "l2_leaf_reg": 5.0,
    "random_strength": 0.5,
    "random_seed": RANDOM_STATE,
    "thread_count": -1,
    "verbose": 200,
    "allow_writing_files": False,
}

# Run all these loan-segmentation sizes automatically.
CLUSTER_EXPERIMENTS = [4, 6, 8, 10, 12]
# Selected from the five-seed comparison.
FINAL_BLOCKS = ["loan", "repeat_within_set", "ext_impute"]
FINAL_N_CLUSTERS = 4

# Loan-segmentation size used as the baseline in the feature-group experiment.
GROUP_N_CLUSTERS = 4

# Repeat-applicant features written by repeat_applicant_features.py.
# Block name -> file. REPEAT_FEATURES is filled in "repeat" mode only:
# block name -> (train_features, test_features), indexed like X_train / X_test.
REPEAT_FILES = {
    "repeat_within_set": "repeat_features_within_set.csv",
}
REPEAT_FEATURES = {}


def set_seed(seed):
    """Change the CV split seed and the model seed (used by the repeat mode)."""
    global RANDOM_STATE
    RANDOM_STATE = seed
    PARAMS["random_state"] = seed
    FINAL_PARAMS["random_state"] = seed

# ============================================================
# 2. LOAD CLEANED DATA
# ============================================================

def load_data():
    train_path = TRAIN_PATH
    test_path = TEST_PATH

    # If train.csv/test.csv are not present, try the cleaned filenames.
    if not os.path.exists(train_path) and os.path.exists(CLEAN_TRAIN_FALLBACK):
        train_path = CLEAN_TRAIN_FALLBACK
    if not os.path.exists(test_path) and os.path.exists(CLEAN_TEST_FALLBACK):
        test_path = CLEAN_TEST_FALLBACK

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training file not found: tried {TRAIN_PATH} and {CLEAN_TRAIN_FALLBACK}."
        )
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Test file not found: tried {TEST_PATH} and {CLEAN_TEST_FALLBACK}."
        )

    print(f"Reading training data: {train_path}")
    print(f"Reading test data:     {test_path}")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if TARGET not in train.columns:
        raise ValueError(f"{TARGET} is missing from {train_path}.")
    if ID_COL not in train.columns or ID_COL not in test.columns:
        raise ValueError(f"{ID_COL} must exist in both training and test files.")

    y = train[TARGET].astype("int8").copy()
    train_ids = train[ID_COL].copy()
    test_ids = test[ID_COL].copy()

    X_train = train.drop(columns=[TARGET, ID_COL]).copy()
    X_test = test.drop(columns=[ID_COL]).copy()

    missing_test = sorted(set(X_train.columns) - set(X_test.columns))
    extra_test = sorted(set(X_test.columns) - set(X_train.columns))
    if missing_test or extra_test:
        raise ValueError(
            "Train/test columns do not match. "
            f"Missing in test: {missing_test}; extra in test: {extra_test}"
        )

    X_test = X_test[X_train.columns].copy()
    return X_train, X_test, y, train_ids, test_ids


def load_repeat_features(train_ids, test_ids):
    """
    Read the repeat-applicant feature files and align them to the rows of
    X_train / X_test by SK_ID_CURR. No TARGET is involved, so the features can
    be attached to every fold without leakage.
    """
    for block, path in REPEAT_FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run repeat_applicant_features.py first."
            )
        feats = pd.read_csv(path).set_index(ID_COL)
        tr = feats.reindex(train_ids.values)
        te = feats.reindex(test_ids.values)
        tr.index = train_ids.index
        te.index = test_ids.index
        # An id missing from the file is simply "not in a group".
        tr["RA_GROUP_SIZE"] = tr["RA_GROUP_SIZE"].fillna(1)
        te["RA_GROUP_SIZE"] = te["RA_GROUP_SIZE"].fillna(1)
        REPEAT_FEATURES[block] = (tr, te)
        print(f"Loaded {path}: {tr.shape[1]} features, "
              f"{int((tr['RA_GROUP_SIZE'] >= 2).sum()):,} train rows and "
              f"{int((te['RA_GROUP_SIZE'] >= 2).sum()):,} test rows in groups")


# ============================================================
# 3. BASE FEATURE ENGINEERING
# ============================================================

def safe_divide(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def base_features(X):
    X = X.copy()

    # Count missing values among the cleaned input columns.
    X["RAW_NAN_COUNT"] = X.isna().sum(axis=1)

    # Time-derived features. Keep original DAYS_* columns too.
    if "DAYS_BIRTH" in X:
        X["AGE_YEARS"] = -X["DAYS_BIRTH"] / 365.25

    if "DAYS_EMPLOYED" in X:
        X["EMPLOYED_YEARS"] = -X["DAYS_EMPLOYED"] / 365.25

    if "DAYS_REGISTRATION" in X:
        X["REGISTRATION_YEARS"] = -X["DAYS_REGISTRATION"] / 365.25

    if "DAYS_ID_PUBLISH" in X:
        X["ID_PUBLISH_YEARS"] = -X["DAYS_ID_PUBLISH"] / 365.25

    if "DAYS_LAST_PHONE_CHANGE" in X:
        X["PHONE_CHANGE_YEARS"] = -X["DAYS_LAST_PHONE_CHANGE"] / 365.25

    # Financial ratios.
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(X.columns):
        X["CREDIT_INCOME"] = safe_divide(
            X["AMT_CREDIT"], X["AMT_INCOME_TOTAL"]
        )

    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(X.columns):
        X["ANNUITY_INCOME"] = safe_divide(
            X["AMT_ANNUITY"], X["AMT_INCOME_TOTAL"]
        )

    if {"AMT_CREDIT", "AMT_ANNUITY"}.issubset(X.columns):
        X["CREDIT_TERM"] = safe_divide(
            X["AMT_CREDIT"], X["AMT_ANNUITY"]
        )

    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(X.columns):
        X["GOODS_CREDIT"] = safe_divide(
            X["AMT_GOODS_PRICE"], X["AMT_CREDIT"]
        )

    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(X.columns):
        X["INCOME_PER_PERSON"] = safe_divide(
            X["AMT_INCOME_TOTAL"], X["CNT_FAM_MEMBERS"]
        )

    if {"EMPLOYED_YEARS", "AGE_YEARS"}.issubset(X.columns):
        X["EMPLOYED_BIRTH"] = safe_divide(
            X["EMPLOYED_YEARS"], X["AGE_YEARS"]
        )

    # External-score summaries. Missingness flags from cleaning are retained.
    ext_cols = [
        col for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
        if col in X.columns
    ]

    if ext_cols:
        ext = X[ext_cols]
        X["EXT_MEAN"] = ext.mean(axis=1)
        X["EXT_MIN"] = ext.min(axis=1)
        X["EXT_MAX"] = ext.max(axis=1)
        X["EXT_MISSING_COUNT"] = ext.isna().sum(axis=1)
        X["EXT_PROD"] = ext.prod(axis=1, skipna=True)

    return X



def add_categorical_frequency_features(X_train, X_test):
    """
    Add unsupervised frequency encodings for selected categorical columns
    and a small set of two-column categorical interactions.

    Frequencies are computed from train + test without using TARGET.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()

    categorical_cols = [
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
    ]
    categorical_cols = [
        col for col in categorical_cols
        if col in X_train.columns and col in X_test.columns
    ]

    def normalized_values(series):
        return series.astype("string").fillna("__MISSING__")

    combined = pd.concat(
        [X_train[categorical_cols], X_test[categorical_cols]],
        axis=0,
        ignore_index=True,
    )

    # Single-column frequency encodings.
    for col in categorical_cols:
        all_values = normalized_values(combined[col])
        frequencies = all_values.value_counts(normalize=True)

        X_train[f"{col}_FREQ"] = (
            normalized_values(X_train[col]).map(frequencies).fillna(0).astype("float32")
        )
        X_test[f"{col}_FREQ"] = (
            normalized_values(X_test[col]).map(frequencies).fillna(0).astype("float32")
        )

    # Selected interactions avoid an unnecessarily large feature explosion.
    interactions = [
        ("NAME_CONTRACT_TYPE", "CODE_GENDER"),
        ("NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"),
        ("NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE"),
        ("OCCUPATION_TYPE", "ORGANIZATION_TYPE"),
    ]

    for col1, col2 in interactions:
        if col1 not in categorical_cols or col2 not in categorical_cols:
            continue

        feature_name = f"{col1}__{col2}_FREQ"
        train_pair = (
            normalized_values(X_train[col1]) + "|||" +
            normalized_values(X_train[col2])
        )
        test_pair = (
            normalized_values(X_test[col1]) + "|||" +
            normalized_values(X_test[col2])
        )
        all_pairs = pd.concat([train_pair, test_pair], ignore_index=True)
        frequencies = all_pairs.value_counts(normalize=True)

        X_train[feature_name] = (
            train_pair.map(frequencies).fillna(0).astype("float32")
        )
        X_test[feature_name] = (
            test_pair.map(frequencies).fillna(0).astype("float32")
        )

    print(f"Added categorical frequency features. Train shape: {X_train.shape}")
    return X_train, X_test

def align_categories(X_train, X_test):
    """Give train/test categorical columns the same category vocabulary."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    cat_cols = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    for col in cat_cols:
        train_values = X_train[col].astype("string")
        test_values = X_test[col].astype("string")

        categories = pd.Index(
            pd.concat([train_values, test_values], ignore_index=True)
            .dropna()
            .unique()
        )

        X_train[col] = pd.Categorical(train_values, categories=categories)
        X_test[col] = pd.Categorical(test_values, categories=categories)

    return X_train, X_test


# ============================================================
# 4. LOAN-TERM SEGMENTATION
# ============================================================

class LoanSegmentFeatures:
    """
    Segment CREDIT_TERM = AMT_CREDIT / AMT_ANNUITY.

    All learned quantities are fitted on the current CV training fold only:
    clipping quantiles, KMeans centers, within-cluster distributions,
    and approximate histogram peaks.
    """

    def __init__(self, n_clusters=8, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.lower = None
        self.upper = None
        self.kmeans = None
        self.sorted_cluster_values = {}
        self.cluster_peaks = {}
        self.n_clusters_fit = 0
        self.fitted = False

    def fit(self, X):
        if "CREDIT_TERM" not in X.columns:
            raise ValueError(
                "CREDIT_TERM not found. Check AMT_CREDIT and AMT_ANNUITY."
            )

        values = pd.to_numeric(
            X["CREDIT_TERM"], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        valid = values[(values > 0) & values.notna()]
        if len(valid) < 10:
            raise ValueError("Too few valid CREDIT_TERM values.")

        self.lower = float(valid.quantile(0.01))
        self.upper = float(valid.quantile(0.99))

        log_values = np.log1p(
            valid.clip(self.lower, self.upper).to_numpy()
        ).reshape(-1, 1)

        unique_count = np.unique(log_values).size
        self.n_clusters_fit = min(
            self.n_clusters, unique_count, len(log_values)
        )

        self.kmeans = KMeans(
            n_clusters=self.n_clusters_fit,
            random_state=self.random_state,
            n_init=10,
        )
        labels = self.kmeans.fit_predict(log_values)

        self.sorted_cluster_values = {}
        self.cluster_peaks = {}

        for cluster_id in range(self.n_clusters_fit):
            cluster_values = log_values[labels == cluster_id].ravel()
            if len(cluster_values) == 0:
                continue

            self.sorted_cluster_values[cluster_id] = np.sort(cluster_values)

            n_bins = min(30, max(5, int(np.sqrt(len(cluster_values)))))
            counts, edges = np.histogram(cluster_values, bins=n_bins)
            peak_bin = int(np.argmax(counts))
            self.cluster_peaks[cluster_id] = float(
                (edges[peak_bin] + edges[peak_bin + 1]) / 2
            )

        self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("LoanSegmentFeatures must be fitted first.")

        values = pd.to_numeric(
            X["CREDIT_TERM"], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        valid_mask = values.notna() & (values > 0)
        output = pd.DataFrame(index=X.index)

        output["LOAN_TERM_LOG"] = np.nan
        output["LOAN_SEGMENT_POSITION"] = np.nan
        output["LOAN_SEGMENT_PEAK_DISTANCE"] = np.nan
        output["LOAN_SEGMENT_CENTER_DISTANCE"] = np.nan

        segment = pd.Series(-1, index=X.index, dtype="int64")

        if valid_mask.any():
            clipped = values.loc[valid_mask].clip(self.lower, self.upper)
            log_values = np.log1p(clipped.to_numpy()).reshape(-1, 1)
            labels = self.kmeans.predict(log_values)

            segment.loc[valid_mask] = labels
            flat_values = log_values.ravel()

            centers = self.kmeans.cluster_centers_.ravel()
            output.loc[
                valid_mask, "LOAN_TERM_LOG"
            ] = flat_values
            output.loc[
                valid_mask, "LOAN_SEGMENT_CENTER_DISTANCE"
            ] = np.abs(flat_values - centers[labels])

            positions = []
            peak_distances = []

            for value, cluster_id in zip(flat_values, labels):
                reference = self.sorted_cluster_values.get(cluster_id)

                if reference is None or len(reference) == 0:
                    positions.append(np.nan)
                    peak_distances.append(np.nan)
                    continue

                positions.append(
                    np.searchsorted(reference, value, side="right")
                    / len(reference)
                )
                peak = self.cluster_peaks.get(cluster_id, np.nan)
                peak_distances.append(abs(value - peak))

            output.loc[
                valid_mask, "LOAN_SEGMENT_POSITION"
            ] = positions
            output.loc[
                valid_mask, "LOAN_SEGMENT_PEAK_DISTANCE"
            ] = peak_distances

        category_levels = list(range(-1, self.n_clusters_fit))
        output["LOAN_SEGMENT"] = pd.Categorical(
            segment, categories=category_levels
        )

        return output


# ============================================================
# 5. FOLD-SAFE FEATURE BLOCKS
# ============================================================

def _num(X, col):
    """Numeric column or None if absent."""
    if col not in X.columns:
        return None
    return pd.to_numeric(X[col], errors="coerce")


def _years(X, col):
    """Convert a negative DAYS_* column to positive years (None if absent)."""
    s = _num(X, col)
    return None if s is None else -s / 365.25


def external_score_features(X):
    """Row-level features from EXT_SOURCE_1/2/3 (no target, no fitting)."""
    out = pd.DataFrame(index=X.index)
    e1, e2, e3 = (_num(X, f"EXT_SOURCE_{i}") for i in (1, 2, 3))
    scores = {"1": e1, "2": e2, "3": e3}

    # Pairwise differences and ratios.
    for a, b in [("1", "2"), ("1", "3"), ("2", "3")]:
        if scores[a] is not None and scores[b] is not None:
            out[f"EXTX_DIFF_{a}_{b}"] = scores[a] - scores[b]
            out[f"EXTX_RATIO_{a}_{b}"] = safe_divide(scores[a], scores[b])
            out[f"EXTX_PROD_{a}_{b}"] = scores[a] * scores[b]

    avail = [v for v in (e1, e2, e3) if v is not None]
    if len(avail) >= 2:
        ext = pd.concat(avail, axis=1)
        out["EXTX_STD"] = ext.std(axis=1)
        out["EXTX_RANGE"] = ext.max(axis=1) - ext.min(axis=1)
        mean = ext.mean(axis=1)
        out["EXTX_MEAN_SQ"] = mean ** 2
        out["EXTX_GEOM_MEAN"] = np.sqrt(ext.clip(lower=0).prod(axis=1, skipna=True))
        out["EXTX_SQ_MEAN"] = (ext ** 2).mean(axis=1)

    # Fixed-weight blend (weights chosen a priori, not fitted to TARGET).
    if e1 is not None and e2 is not None and e3 is not None:
        out["EXTX_WEIGHTED"] = (e1 * 1.0 + e2 * 2.0 + e3 * 3.0) / 6.0

    # Interaction with age.
    age = _years(X, "DAYS_BIRTH")
    if age is not None and avail:
        out["EXTX_MEAN_X_AGE"] = pd.concat(avail, axis=1).mean(axis=1) * age

    return out.replace([np.inf, -np.inf], np.nan)


def credit_burden_features(X):
    """Additional ratios between credit, income, annuity and goods price."""
    out = pd.DataFrame(index=X.index)
    credit = _num(X, "AMT_CREDIT")
    income = _num(X, "AMT_INCOME_TOTAL")
    annuity = _num(X, "AMT_ANNUITY")
    goods = _num(X, "AMT_GOODS_PRICE")
    fam = _num(X, "CNT_FAM_MEMBERS")
    age = _years(X, "DAYS_BIRTH")

    if credit is not None and goods is not None:
        out["CRX_CREDIT_GOODS_RATIO"] = safe_divide(credit, goods)
        out["CRX_CREDIT_GOODS_DIFF"] = credit - goods
        out["CRX_CREDIT_GOODS_DIFF_PCT"] = safe_divide(credit - goods, goods)
    if goods is not None and income is not None:
        out["CRX_GOODS_INCOME"] = safe_divide(goods, income)
    if annuity is not None and credit is not None:
        out["CRX_ANNUITY_CREDIT"] = safe_divide(annuity, credit)
    if annuity is not None and goods is not None:
        out["CRX_ANNUITY_GOODS"] = safe_divide(annuity, goods)
    if income is not None and annuity is not None:
        out["CRX_INCOME_MINUS_ANNUITY"] = income - annuity
        out["CRX_INCOME_LEFT_PCT"] = safe_divide(income - annuity, income)
    if income is not None and credit is not None:
        out["CRX_LOG_CREDIT_INCOME"] = np.log1p(
            safe_divide(credit, income).clip(lower=0)
        )
    if fam is not None:
        if credit is not None:
            out["CRX_CREDIT_PER_PERSON"] = safe_divide(credit, fam)
        if annuity is not None:
            out["CRX_ANNUITY_PER_PERSON"] = safe_divide(annuity, fam)
    if age is not None:
        if credit is not None:
            out["CRX_CREDIT_PER_AGE"] = safe_divide(credit, age)
        if income is not None:
            out["CRX_INCOME_PER_AGE"] = safe_divide(income, age)

    return out.replace([np.inf, -np.inf], np.nan)


def employment_stability_features(X):
    """Employment, registration, ID and phone-change durations vs. age."""
    out = pd.DataFrame(index=X.index)
    age = _years(X, "DAYS_BIRTH")
    emp = _years(X, "DAYS_EMPLOYED")
    reg = _years(X, "DAYS_REGISTRATION")
    idp = _years(X, "DAYS_ID_PUBLISH")
    phone = _years(X, "DAYS_LAST_PHONE_CHANGE")
    income = _num(X, "AMT_INCOME_TOTAL")
    credit = _num(X, "AMT_CREDIT")

    if age is not None:
        if reg is not None:
            out["EMPX_REG_AGE"] = safe_divide(reg, age)
        if idp is not None:
            out["EMPX_ID_AGE"] = safe_divide(idp, age)
        if phone is not None:
            out["EMPX_PHONE_AGE"] = safe_divide(phone, age)
        if emp is not None:
            out["EMPX_AGE_AT_JOB_START"] = age - emp
    if emp is not None:
        if reg is not None:
            out["EMPX_EMP_MINUS_REG"] = emp - reg
        if idp is not None:
            out["EMPX_EMP_MINUS_ID"] = emp - idp
        if phone is not None:
            out["EMPX_EMP_PHONE"] = safe_divide(emp, phone)
        if income is not None:
            out["EMPX_INCOME_PER_EMP_YEAR"] = safe_divide(income, emp)
        if credit is not None:
            out["EMPX_CREDIT_PER_EMP_YEAR"] = safe_divide(credit, emp)
    if reg is not None and idp is not None:
        out["EMPX_REG_MINUS_ID"] = reg - idp

    return out.replace([np.inf, -np.inf], np.nan)


# Stateless (row-level, target-free) feature groups: safe to compute inside
# every fold because nothing is learned from the data.
STATELESS_BLOCKS = {
    "ext": external_score_features,
    "credit": credit_burden_features,
    "employ": employment_stability_features,
}


def add_ext_source_imputation_features(X_train_fold, X_valid_fold, X_test, y_train_fold):
    """
    Predict missing EXT_SOURCE values using only the current outer-fold
    training rows where that particular EXT_SOURCE value is observed.

    Observed scores are kept unchanged. Only missing scores are replaced.
    The same fold-fitted regressor is applied to missing values in the fold's
    training rows, validation rows, and test rows. TARGET is never used.
    """
    train_out = X_train_fold.copy()
    valid_out = X_valid_fold.copy()
    test_out = X_test.copy()

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
                if c in X_train_fold.columns]
    if not ext_cols:
        print("No EXT_SOURCE columns found; skipping ext_impute.")
        return train_out, valid_out, test_out

    for target_col in ext_cols:
        # Do not use aggregate/repeat features that may contain the target
        # EXT_SOURCE value itself. Keep the other raw EXT_SOURCE columns.
        feature_cols = [
            c for c in X_train_fold.columns
            if c != target_col
            and (
                c in ext_cols
                or (
                    "EXT_SOURCE" not in c
                    and not c.startswith("EXT_")
                    and not c.startswith("RA_")
                )
            )
        ]
        observed_mask = X_train_fold[target_col].notna()
        missing_train = ~observed_mask

        train_out[f"{target_col}_MISSING_FLAG"] = missing_train.astype("int8")
        valid_out[f"{target_col}_MISSING_FLAG"] = (
            X_valid_fold[target_col].isna().astype("int8")
        )
        test_out[f"{target_col}_MISSING_FLAG"] = (
            X_test[target_col].isna().astype("int8")
        )

        observed_count = int(observed_mask.sum())
        if observed_count < 1000:
            # Defensive fallback for unusually small or heavily missing data.
            fallback = X_train_fold.loc[observed_mask, target_col].median()
            if pd.isna(fallback):
                fallback = 0.0
            train_pred = pd.Series(fallback, index=X_train_fold.index)
            valid_pred = pd.Series(fallback, index=X_valid_fold.index)
            test_pred = pd.Series(fallback, index=X_test.index)
            print(f"{target_col}: only {observed_count} observed values; using fold median.")
        else:
            reg = LGBMRegressor(
                objective="regression",
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=-1,
                min_child_samples=100,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=-1,
            )
            X_observed = X_train_fold.loc[observed_mask, feature_cols]
            y_observed = pd.to_numeric(
                X_train_fold.loc[observed_mask, target_col], errors="coerce"
            )
            valid_target_mask = y_observed.notna()
            reg.fit(X_observed.loc[valid_target_mask], y_observed.loc[valid_target_mask])

            train_pred = pd.Series(index=X_train_fold.index, dtype="float64")
            valid_pred = pd.Series(index=X_valid_fold.index, dtype="float64")
            test_pred = pd.Series(index=X_test.index, dtype="float64")

            if missing_train.any():
                train_pred.loc[missing_train] = reg.predict(
                    X_train_fold.loc[missing_train, feature_cols]
                )
            if X_valid_fold[target_col].isna().any():
                mask = X_valid_fold[target_col].isna()
                valid_pred.loc[mask] = reg.predict(
                    X_valid_fold.loc[mask, feature_cols]
                )
            if X_test[target_col].isna().any():
                mask = X_test[target_col].isna()
                test_pred.loc[mask] = reg.predict(
                    X_test.loc[mask, feature_cols]
                )

            fallback = float(y_observed.median())
            train_pred = train_pred.fillna(fallback)
            valid_pred = valid_pred.fillna(fallback)
            test_pred = test_pred.fillna(fallback)

        # Preserve real observed values; fill only missing values.
        train_out[f"{target_col}_IMPUTED"] = X_train_fold[target_col].where(
            observed_mask, train_pred
        ).astype("float32")
        valid_out[f"{target_col}_IMPUTED"] = X_valid_fold[target_col].fillna(
            valid_pred
        ).astype("float32")
        test_out[f"{target_col}_IMPUTED"] = X_test[target_col].fillna(
            test_pred
        ).astype("float32")

        print(f"{target_col}: trained imputer on {observed_count:,} fold-training rows.")

    return train_out, valid_out, test_out


def add_feature_block(
    block, X_train_fold, X_valid_fold, X_test, y_train_fold=None, n_clusters=8
):
    if block in REPEAT_FEATURES:
        train_all, test_all = REPEAT_FEATURES[block]
        return (
            pd.concat([X_train_fold, train_all.loc[X_train_fold.index]], axis=1),
            pd.concat([X_valid_fold, train_all.loc[X_valid_fold.index]], axis=1),
            pd.concat([X_test, test_all.loc[X_test.index]], axis=1),
        )

    if block in STATELESS_BLOCKS:
        fn = STATELESS_BLOCKS[block]
        return (
            pd.concat([X_train_fold, fn(X_train_fold)], axis=1),
            pd.concat([X_valid_fold, fn(X_valid_fold)], axis=1),
            pd.concat([X_test, fn(X_test)], axis=1),
        )

    if block == "ext_impute":
        if y_train_fold is None:
            raise ValueError("ext_impute requires y_train_fold.")
        return add_ext_source_imputation_features(
            X_train_fold, X_valid_fold, X_test, y_train_fold
        )

    if block != "loan":
        raise ValueError(f"Unsupported feature block: {block}")

    transformer = LoanSegmentFeatures(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
    ).fit(X_train_fold)

    train_new = transformer.transform(X_train_fold)
    valid_new = transformer.transform(X_valid_fold)
    test_new = transformer.transform(X_test)

    X_train_fold = pd.concat([X_train_fold, train_new], axis=1)
    X_valid_fold = pd.concat([X_valid_fold, valid_new], axis=1)
    X_test = pd.concat([X_test, test_new], axis=1)

    return X_train_fold, X_valid_fold, X_test


# ============================================================
# 6. CROSS-VALIDATION
# ============================================================

def run_cv(
    X_train, X_test, y, blocks, params, experiment_name, n_clusters=8
):
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof = np.zeros(len(X_train), dtype=float)
    test_predictions = np.zeros(len(X_test), dtype=float)

    fold_aucs = []
    best_iterations = []

    print("\n" + "=" * 68)
    print(f"Experiment: {experiment_name}")
    print(f"Feature blocks: {blocks if blocks else 'BASELINE'}")
    print("=" * 68)

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_train, y), start=1
    ):
        print(f"\nFold {fold}/{N_SPLITS}")

        X_tr = X_train.iloc[train_idx].copy()
        X_va = X_train.iloc[valid_idx].copy()
        X_te = X_test.copy()

        y_tr = y.iloc[train_idx]
        y_va = y.iloc[valid_idx]

        for block in blocks:
            X_tr, X_va, X_te = add_feature_block(
                block, X_tr, X_va, X_te, y_train_fold=y_tr, n_clusters=n_clusters
            )

        # Keep identical columns and clean infinite values.
        X_va = X_va.reindex(columns=X_tr.columns)
        X_te = X_te.reindex(columns=X_tr.columns)

        X_tr = X_tr.replace([np.inf, -np.inf], np.nan)
        X_va = X_va.replace([np.inf, -np.inf], np.nan)
        X_te = X_te.replace([np.inf, -np.inf], np.nan)

        model = lgb.LGBMClassifier(**params)

        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=EARLY_STOPPING_ROUNDS,
                    verbose=False,
                ),
                lgb.log_evaluation(period=200),
            ],
        )

        valid_pred = model.predict_proba(
            X_va, num_iteration=model.best_iteration_
        )[:, 1]

        test_pred = model.predict_proba(
            X_te, num_iteration=model.best_iteration_
        )[:, 1]

        oof[valid_idx] = valid_pred
        test_predictions += test_pred / N_SPLITS

        fold_auc = roc_auc_score(y_va, valid_pred)
        fold_aucs.append(fold_auc)
        best_iterations.append(model.best_iteration_)

        print(
            f"Fold {fold} AUC: {fold_auc:.6f} | "
            f"best iteration: {model.best_iteration_}"
        )

    oof_auc = roc_auc_score(y, oof)

    print("\n" + "-" * 50)
    print(f"OOF AUC:       {oof_auc:.7f}")
    print(f"Mean fold AUC: {np.mean(fold_aucs):.7f}")
    print(f"Std fold AUC:  {np.std(fold_aucs):.7f}")
    print(f"Mean best iteration: {np.mean(best_iterations):.1f}")

    return {
        "name": experiment_name,
        "blocks": "+".join(blocks) if blocks else "baseline",
        "oof_auc": oof_auc,
        "fold_aucs": fold_aucs,
        "best_iterations": best_iterations,
        "oof": oof,
        "test": test_predictions,
    }


# ============================================================
# 7. ABLATION MODE
# ============================================================

def run_ablation(X_train, X_test, y):
    """Run baseline once, then compare every requested loan cluster count."""
    results = []

    baseline = run_cv(
        X_train, X_test, y,
        blocks=[],
        params=PARAMS,
        experiment_name="baseline",
    )
    results.append({
        "Experiment": "baseline",
        "Feature_Blocks": "baseline",
        "Clusters": np.nan,
        "OOF_AUC": baseline["oof_auc"],
        "Mean_Fold_AUC": np.mean(baseline["fold_aucs"]),
        "Std_Fold_AUC": np.std(baseline["fold_aucs"]),
    })

    baseline_auc = baseline["oof_auc"]

    for k in CLUSTER_EXPERIMENTS:
        result = run_cv(
            X_train, X_test, y,
            blocks=["loan"],
            params=PARAMS,
            experiment_name=f"loan_k{k}",
            n_clusters=k,
        )
        results.append({
            "Experiment": f"loan_k{k}",
            "Feature_Blocks": "loan",
            "Clusters": k,
            "OOF_AUC": result["oof_auc"],
            "Delta_vs_Baseline": result["oof_auc"] - baseline_auc,
            "Mean_Fold_AUC": np.mean(result["fold_aucs"]),
            "Std_Fold_AUC": np.std(result["fold_aucs"]),
        })

    summary = pd.DataFrame(results)
    summary["Delta_vs_Baseline"] = summary["OOF_AUC"] - baseline_auc
    summary = summary.sort_values("OOF_AUC", ascending=False).reset_index(drop=True)

    print("\\n\\n" + "=" * 76)
    print("CLEANED-DATA LOAN CLUSTER COMPARISON")
    print("=" * 76)
    print(summary.to_string(
        index=False, float_format=lambda value: f"{value:.7f}"
    ))

    output_path = "loan_cluster_comparison.csv"
    summary.to_csv(output_path, index=False)
    print(f"\nSaved {output_path}")



# ============================================================
# 8b. FEATURE-GROUP EXPERIMENT
# ============================================================

GROUP_EXPERIMENTS = [
    ("baseline",            ["loan"]),
    ("baseline+ext",        ["loan", "ext"]),
    ("baseline+credit",     ["loan", "credit"]),
    ("baseline+employ",     ["loan", "employ"]),
    ("baseline+all_groups", ["loan", "ext", "credit", "employ"]),
]


REPEAT_EXPERIMENTS = [
    ("A_baseline_loan", ["loan"]),
    ("B_loan_plus_repeat_within_set", ["loan", "repeat_within_set"]),
    ("C_loan_repeat_within_set_plus_ext_impute",
     ["loan", "repeat_within_set", "ext_impute"]),
]

# Fixed list for a repeat-applicant robustness comparison.
MULTI_SEEDS = [21, 42, 7, 100, 2026]


def run_feature_groups(
    X_train, X_test, y,
    experiments=None,
    output_path="feature_group_comparison.csv",
):
    """
    Same CV splits (fixed seed) and same PARAMS for every experiment, so
    OOF AUC differences come only from the feature groups.
    """
    results = []
    baseline_auc = None
    print("\nFixed LightGBM parameters:")
    for k in ("num_leaves", "min_child_samples", "colsample_bytree",
              "reg_lambda", "reg_alpha", "subsample", "learning_rate"):
        print(f"  {k}: {PARAMS.get(k, 0)}")

    for name, blocks in (experiments or GROUP_EXPERIMENTS):
        result = run_cv(
            X_train, X_test, y,
            blocks=blocks,
            params=PARAMS,
            experiment_name=name,
            n_clusters=GROUP_N_CLUSTERS,
        )
        if baseline_auc is None:
            baseline_auc = result["oof_auc"]

        results.append({
            "Experiment": name,
            "Feature_Blocks": "+".join(blocks),
            "OOF_AUC": result["oof_auc"],
            "Delta_vs_Baseline": result["oof_auc"] - baseline_auc,
            "Mean_Fold_AUC": np.mean(result["fold_aucs"]),
            "Std_Fold_AUC": np.std(result["fold_aucs"]),
            "Mean_Best_Iteration": np.mean(result["best_iterations"]),
        })

    summary = pd.DataFrame(results).sort_values(
        "OOF_AUC", ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 76)
    print(f"FEATURE-GROUP COMPARISON (identical CV splits and parameters, "
          f"seed {RANDOM_STATE})")
    print("=" * 76)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.7f}"))

    summary.to_csv(output_path, index=False)
    print(f"\nSaved {output_path}")
    return summary



def run_multi_seed_repeat(X_train, X_test, y):
    """Run the within-set repeat configurations across fixed seeds and summarize."""
    all_results = []

    for seed in MULTI_SEEDS:
        print("\\n" + "#" * 76)
        print(f"MULTI-SEED REPEAT EXPERIMENT — SEED {seed}")
        print("#" * 76)

        set_seed(seed)
        seed_summary = run_feature_groups(
            X_train,
            X_test,
            y,
            experiments=REPEAT_EXPERIMENTS,
            output_path=f"within_set_feature_comparison_seed{seed}.csv",
        )
        seed_summary.insert(0, "Seed", seed)
        all_results.append(seed_summary)

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv("within_set_multi_seed_all_results.csv", index=False)

    summary = (
        combined.groupby("Experiment", as_index=False)
        .agg(
            Feature_Blocks=("Feature_Blocks", "first"),
            Mean_OOF_AUC=("OOF_AUC", "mean"),
            Std_OOF_AUC=("OOF_AUC", "std"),
            Mean_Delta_vs_Baseline=("Delta_vs_Baseline", "mean"),
            Std_Delta_vs_Baseline=("Delta_vs_Baseline", "std"),
            Mean_Fold_AUC=("Mean_Fold_AUC", "mean"),
            Mean_Within_Seed_Fold_Std=("Std_Fold_AUC", "mean"),
            Mean_Best_Iteration=("Mean_Best_Iteration", "mean"),
        )
        .sort_values("Mean_OOF_AUC", ascending=False)
        .reset_index(drop=True)
    )

    print("\\n" + "=" * 88)
    print("FIVE-SEED REPEAT FEATURE SUMMARY")
    print("=" * 88)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.7f}"))
    summary.to_csv("within_set_multi_seed_summary.csv", index=False)

    print("\\nSaved:")
    print("  within_set_multi_seed_all_results.csv")
    print("  within_set_multi_seed_summary.csv")
    print("  within_set_feature_comparison_seed<seed>.csv (one file per seed)")

    return summary



# ============================================================
# 9. CATBOOST EXPERIMENT
# ============================================================

def prepare_catboost_frames(X_tr, X_va, X_te):
    """Convert categorical columns to stable strings for CatBoost."""
    X_tr = X_tr.copy()
    X_va = X_va.reindex(columns=X_tr.columns).copy()
    X_te = X_te.reindex(columns=X_tr.columns).copy()

    cat_cols = X_tr.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    for col in cat_cols:
        for frame in (X_tr, X_va, X_te):
            frame[col] = (
                frame[col].astype("string")
                .fillna("__MISSING__")
                .astype(str)
            )

    # CatBoost handles numeric NaNs natively; remove infinities.
    for frame in (X_tr, X_va, X_te):
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    return X_tr, X_va, X_te, cat_cols


def run_catboost_cv(X_train, X_test, y, blocks, experiment_name,
                    n_clusters=4):
    """Five-fold CatBoost using the same split seed and feature pipeline."""
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    oof = np.zeros(len(X_train), dtype=float)
    test_predictions = np.zeros(len(X_test), dtype=float)
    fold_aucs = []
    best_iterations = []

    print("\\n" + "=" * 72)
    print(f"CatBoost experiment: {experiment_name}")
    print(f"Feature blocks: {blocks}")
    print(f"CV seed: {RANDOM_STATE} | folds: {N_SPLITS}")
    print("=" * 72)

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(X_train, y), start=1
    ):
        print(f"\\nFold {fold}/{N_SPLITS}")

        X_tr = X_train.iloc[train_idx].copy()
        X_va = X_train.iloc[valid_idx].copy()
        X_te = X_test.copy()
        y_tr = y.iloc[train_idx]
        y_va = y.iloc[valid_idx]

        for block in blocks:
            X_tr, X_va, X_te = add_feature_block(
                block, X_tr, X_va, X_te,
                y_train_fold=y_tr, n_clusters=n_clusters
            )

        X_tr, X_va, X_te, cat_cols = prepare_catboost_frames(
            X_tr, X_va, X_te
        )

        train_pool = Pool(X_tr, label=y_tr, cat_features=cat_cols)
        valid_pool = Pool(X_va, label=y_va, cat_features=cat_cols)
        test_pool = Pool(X_te, cat_features=cat_cols)

        params = dict(CATBOOST_PARAMS)
        params["random_seed"] = RANDOM_STATE
        model = CatBoostClassifier(**params)

        model.fit(
            train_pool,
            eval_set=valid_pool,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            use_best_model=True,
            verbose=200,
        )

        valid_pred = model.predict_proba(valid_pool)[:, 1]
        test_pred = model.predict_proba(test_pool)[:, 1]

        oof[valid_idx] = valid_pred
        test_predictions += test_pred / N_SPLITS

        fold_auc = roc_auc_score(y_va, valid_pred)
        fold_aucs.append(fold_auc)
        best_iter = model.get_best_iteration()
        best_iterations.append(
            int(best_iter + 1) if best_iter is not None and best_iter >= 0
            else int(CATBOOST_PARAMS["iterations"])
        )

        print(
            f"Fold {fold} AUC: {fold_auc:.7f} | "
            f"best iteration: {best_iterations[-1]}"
        )

    oof_auc = roc_auc_score(y, oof)
    print("\\n" + "-" * 52)
    print(f"CatBoost OOF AUC:       {oof_auc:.7f}")
    print(f"Mean fold AUC:          {np.mean(fold_aucs):.7f}")
    print(f"Std fold AUC:           {np.std(fold_aucs):.7f}")
    print(f"Mean best iteration:    {np.mean(best_iterations):.1f}")

    return {
        "oof_auc": oof_auc,
        "fold_aucs": fold_aucs,
        "best_iterations": best_iterations,
        "oof": oof,
        "test": test_predictions,
    }


def run_catboost_experiment(X_train, X_test, y, test_ids):
    """Run CatBoost with the selected LightGBM feature combination."""
    # Same selected features as the current LightGBM model.
    result = run_catboost_cv(
        X_train, X_test, y,
        blocks=["loan", "repeat_within_set", "ext_impute"],
        experiment_name="CatBoost_selected_features",
        n_clusters=FINAL_N_CLUSTERS,
    )

    np.save("oof_catboost.npy", result["oof"])
    np.save("test_catboost.npy", result["test"])

    submission = pd.DataFrame({
        ID_COL: test_ids.values,
        TARGET: result["test"],
    })
    if os.path.exists(SAMPLE_SUBMISSION_PATH):
        sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
        if ID_COL in sample.columns:
            lookup = pd.Series(result["test"], index=test_ids.values)
            sample[TARGET] = sample[ID_COL].map(lookup)
            submission = sample
    submission.to_csv("submission_catboost.csv", index=False)

    print("\\nSaved:")
    print("  oof_catboost.npy")
    print("  test_catboost.npy")
    print("  submission_catboost.csv")


# ============================================================
# 9. FINAL TRAINING / SUBMISSION
# ============================================================

def run_final(X_train, X_test, y, test_ids):
    """Train a five-fold ensemble using the selected feature combination."""
    result = run_cv(
        X_train, X_test, y,
        blocks=FINAL_BLOCKS,
        params=FINAL_PARAMS,
        experiment_name="FINAL",
        n_clusters=FINAL_N_CLUSTERS,
    )

    np.save("oof_lgb2.npy", result["oof"])
    np.save("test_lgb2.npy", result["test"])

    submission = pd.DataFrame({
        ID_COL: test_ids.values,
        TARGET: result["test"],
    })

    if os.path.exists(SAMPLE_SUBMISSION_PATH):
        sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
        if ID_COL in sample.columns:
            prediction_lookup = pd.Series(
                result["test"], index=test_ids.values
            )
            sample[TARGET] = sample[ID_COL].map(prediction_lookup)
            submission = sample

    submission.to_csv("submission_lgb2.csv", index=False)

    print("\nSaved:")
    print("  oof_lgb2.npy")
    print("  test_lgb2.npy")
    print("  submission_lgb2.csv")


# ============================================================
# 10. MAIN
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=FutureWarning)

    # The feature-group experiment is the default mode.
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "groups"
    if mode not in ("groups", "final", "ablation", "repeat", "repeat_multi",
                    "ext_impute", "within_set_multi", "catboost"):
        raise ValueError(
            "Use one of: python features_v4_ext_source_test.py "
            "[groups|ablation|final|repeat [seed]|repeat_multi|ext_impute|within_set_multi|catboost]"
        )
    if len(sys.argv) > 2:
        if mode != "repeat":
            raise ValueError("A seed argument is only supported in single-seed repeat mode.")
        set_seed(int(sys.argv[2]))

    print(f"Script: {os.path.abspath(__file__)}")
    print(f"Working directory: {os.getcwd()}")
    print(f"Selected mode: {mode}")
    print(f"Random seed: {RANDOM_STATE}")

    print("\\nLoading CLEANED data...")
    X_train, X_test, y, train_ids, test_ids = load_data()

    print(f"Train features before engineering: {X_train.shape}")
    print(f"Test features before engineering:  {X_test.shape}")
    print(f"Target default rate: {y.mean():.6f}")

    print("\nCreating row-level features...")
    X_train = base_features(X_train)
    X_test = base_features(X_test)
    X_test = X_test.reindex(columns=X_train.columns)

    print("\nAdding categorical frequency and interaction features...")
    X_train, X_test = add_categorical_frequency_features(X_train, X_test)

    X_train, X_test = align_categories(X_train, X_test)

    if mode == "final":
        # The selected final configuration requires within-set repeat features.
        load_repeat_features(train_ids, test_ids)
        run_final(X_train, X_test, y, test_ids)
    elif mode == "catboost":
        load_repeat_features(train_ids, test_ids)
        run_catboost_experiment(X_train, X_test, y, test_ids)
    elif mode == "groups":
        run_feature_groups(X_train, X_test, y)
    elif mode == "ablation":
        run_ablation(X_train, X_test, y)
    elif mode in ("repeat", "repeat_multi", "ext_impute", "within_set_multi"):
        load_repeat_features(train_ids, test_ids)
        if mode == "repeat":
            run_feature_groups(
                X_train, X_test, y,
                experiments=REPEAT_EXPERIMENTS,
                output_path=f"repeat_feature_comparison_seed{RANDOM_STATE}.csv",
            )
        elif mode == "ext_impute":
            # Fixed-seed pooled repeat comparison (legacy mode).
            set_seed(42)
            run_feature_groups(
                X_train, X_test, y,
                experiments=REPEAT_EXPERIMENTS,
                output_path="ext_source_imputation_comparison_seed42.csv",
            )
        else:
            # Five-seed within-set comparison; outputs use separate filenames.
            run_multi_seed_repeat(X_train, X_test, y)
    else:
        raise ValueError("Use one of: groups, ablation, final, repeat")


if __name__ == "__main__":
    main()