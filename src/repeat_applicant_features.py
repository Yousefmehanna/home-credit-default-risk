"""
Repeat-applicant features using matching key C (no model training, no TARGET).

Key C = CODE_GENDER + (DAYS_BIRTH - DAYS_REGISTRATION)
        + (DAYS_BIRTH - DAYS_ID_PUBLISH) + REGION_POPULATION_RELATIVE

Run (default data folder: ./data, containing train.csv / test.csv, or train_clean.csv / test_clean.csv):
    python src/repeat_applicant_features.py [--data-dir data] [--mode pooled|within_set|both]

Modes
  pooled      groups are formed over train + test together. Uses test rows when
              building train features and vice versa, so check the competition
              rules before relying on it.
  within_set  train rows are matched only with train rows, test rows only with
              test rows. No cross-set use, but fewer matched rows.
              (This is the mode used by the final model.)

Output: repeat_features_<mode>.csv with SK_ID_CURR + RA_* columns, one row per
application (train and test together).

Rows outside any group get RA_GROUP_SIZE = 1 and NaN in every other RA_ column.

Time ordering: DAYS_BIRTH is measured back from the application date, so a later
application has a MORE negative DAYS_BIRTH. Rows with equal DAYS_BIRTH (same
application date) are ordered by SK_ID_CURR and have a gap of 0 days.
"""
import argparse
import os

import numpy as np
import pandas as pd

ID_COL = "SK_ID_CURR"
KEY = ["CODE_GENDER", "D_BIRTH_REG", "D_BIRTH_ID", "REGION_POPULATION_RELATIVE"]
AMT_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def load(data_dir):
    def pick(raw, clean):
        p = os.path.join(data_dir, raw)
        return p if os.path.exists(p) else os.path.join(data_dir, clean)

    tr, te = pick("train.csv", "train_clean.csv"), pick("test.csv", "test_clean.csv")
    print(f"Reading {tr} and {te}")
    train = pd.read_csv(tr)
    test = pd.read_csv(te)
    train["_SET"] = "train"
    test["_SET"] = "test"
    return pd.concat([train, test], ignore_index=True)


def build_features(df, within_set):
    need = ["CODE_GENDER", "DAYS_BIRTH", "DAYS_REGISTRATION",
            "DAYS_ID_PUBLISH", "REGION_POPULATION_RELATIVE", ID_COL]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    amt = [c for c in AMT_COLS if c in df.columns]
    ext = [c for c in EXT_COLS if c in df.columns]

    df = df.copy()
    df["D_BIRTH_REG"] = df["DAYS_BIRTH"] - df["DAYS_REGISTRATION"]
    df["D_BIRTH_ID"] = df["DAYS_BIRTH"] - df["DAYS_ID_PUBLISH"]

    cols = KEY + (["_SET"] if within_set else [])
    valid = df[cols].notna().all(axis=1)
    gid = pd.Series(np.nan, index=df.index)
    gid[valid] = df[valid].groupby(cols, sort=False).ngroup()
    df["_GID"] = gid
    df["RA_GROUP_SIZE"] = df.groupby("_GID")[ID_COL].transform("size")

    m = df[df["RA_GROUP_SIZE"] >= 2]
    g = m.sort_values(["_GID", "DAYS_BIRTH", ID_COL],
                      ascending=[True, False, True])
    grp = g.groupby("_GID", sort=False)
    size = g["RA_GROUP_SIZE"]

    out = pd.DataFrame(index=g.index)
    out["RA_GROUP_SIZE"] = size
    out["RA_ORDER"] = grp.cumcount()
    out["RA_IS_LATEST"] = (out["RA_ORDER"] == size - 1).astype(int)

    birth = g["DAYS_BIRTH"]
    out["RA_DAYS_SINCE_PREV"] = grp["DAYS_BIRTH"].shift(1) - birth
    out["RA_DAYS_TO_NEXT"] = birth - grp["DAYS_BIRTH"].shift(-1)

    for c in amt:
        lg = np.log1p(g[c].clip(lower=0))
        lg_prev = np.log1p(grp[c].shift(1).clip(lower=0))
        lg_next = np.log1p(grp[c].shift(-1).clip(lower=0))
        out[f"RA_{c}_LOGRATIO_PREV"] = lg - lg_prev
        out[f"RA_{c}_LOGRATIO_NEXT"] = lg - lg_next

    for c in ext:
        out[f"RA_{c}_DIFF_PREV"] = g[c] - grp[c].shift(1)
        out[f"RA_{c}_DIFF_NEXT"] = g[c] - grp[c].shift(-1)
        # mean of the other application(s); fills gaps when this row's score is missing
        tot = grp[c].transform("sum")
        cnt = grp[c].transform("count")
        oth_cnt = (cnt - g[c].notna().astype(int)).replace(0, np.nan)
        out[f"RA_{c}_OTHER_MEAN"] = (tot - g[c].fillna(0)) / oth_cnt

    feats = out.reindex(df.index)
    feats["RA_GROUP_SIZE"] = feats["RA_GROUP_SIZE"].fillna(1).astype(int)
    result = pd.concat([df[[ID_COL]], feats], axis=1)

    # Summary (no TARGET used)
    n_grouped = int((df["RA_GROUP_SIZE"] >= 2).sum())
    n_groups = int(m["_GID"].nunique())
    cross = m.groupby("_GID")["_SET"].nunique().gt(1).sum()
    gap = result["RA_DAYS_SINCE_PREV"].dropna()
    print(f"  groups: {n_groups:,} | rows with repeat features: {n_grouped:,} "
          f"({n_grouped / len(df):.2%}) | groups spanning train+test: {int(cross):,}")
    if len(gap):
        print(f"  days since previous application: median={gap.median():.0f}  "
              f"90%={gap.quantile(.9):.0f}  | share with gap 0: {(gap == 0).mean():.1%}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pooled", "within_set", "both"], default="both")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    df = load(args.data_dir)
    print(f"Combined rows: {len(df):,}")
    modes = ["pooled", "within_set"] if args.mode == "both" else [args.mode]
    for mode in modes:
        print(f"\nMode {mode}")
        res = build_features(df, within_set=(mode == "within_set"))
        path = os.path.join(args.data_dir, f"repeat_features_{mode}.csv")
        res.to_csv(path, index=False)
        print(f"  saved {path} ({res.shape[1] - 1} feature columns)")
    print("\nDone.")


if __name__ == "__main__":
    main()
