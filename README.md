# Home Credit Default Risk: LightGBM + CatBoost Blend

Predicting the probability that a loan applicant defaults, built for the in-class
**GCI Global 2026** competition (adapted from the 2018 Kaggle
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition).
The score is ROC AUC on hidden test data, and only the provided `train.csv` / `test.csv` may be used.

**Final score:** ROC AUC ≈ 0.77 (estimate).

## The problem

Each row is one loan application with about 120 columns: income, credit amount, annuity, age,
employment length, family situation, housing, three anonymous external credit scores
(`EXT_SOURCE_1/2/3`) and more. The target is `TARGET = 1` if the applicant had payment difficulties.
Only about 8% of applicants default, so the classes are imbalanced, which is why AUC is the metric.

## What I did

I worked in small, tested steps. Each idea was added to a fixed baseline and kept only if the
cross-validated AUC improved on identical folds. The final pipeline is
cleaning → feature engineering → two models → blend.

### 1. Cleaning (`src/data_cleaning.py`)
- `DAYS_EMPLOYED = 365243` is a placeholder for "not employed", not a real value. It becomes missing,
  and a flag `DAYS_EMPLOYED_ANOM` keeps the information.
- Missing-value flags for `EXT_SOURCE_1/2/3` and `OWN_CAR_AGE`, because whether a value is missing can itself be predictive.
- Text columns are trimmed, `CODE_GENDER = "XNA"` is treated as missing, and missing categories become `"Missing"`.
- Outliers and duplicate rows are kept on purpose. Tree models handle outliers, and removing rows
  would break the row alignment with saved predictions.

### 2. Row-level features
- **Ratios** such as credit/income, annuity/income and credit/annuity (the loan term). Trees split on one
  column at a time and cannot easily build a ratio themselves, and these ratios describe affordability.
- **Durations in years** for age, employment, registration, ID publication and phone change, which are easier to read than negative day counts.
- **`EXT_SOURCE` summaries** (mean, min, max, product, missing count). These scores are among the strongest predictors, so combining them helps.
- **`RAW_NAN_COUNT`**, the number of missing values in the row.

### 3. Frequency encoding
Each category (gender, income type, education, family status, housing, occupation, organization, contract type)
is replaced by how common it is, plus four pairwise combinations such as occupation × organization.
It is computed on train and test together without using the target, so it cannot leak labels,
and it avoids hundreds of one-hot columns.

### 4. Loan segmentation
`CREDIT_TERM = AMT_CREDIT / AMT_ANNUITY` is roughly the loan length in months. Loans cluster at standard
lengths because they come from standard products. KMeans (K=4) on the log of this value gives each loan a
segment, its position inside the segment, and its distance to the segment's peak and center. This tells the model
how typical or unusual a loan's terms are for its product type. K=4 and K=12 scored almost the same, so I kept the simpler K=4.

### 5. EXT_SOURCE imputation
A LightGBM regressor predicts missing `EXT_SOURCE` values from the other columns. Real values are never changed,
only missing ones are filled, and a flag marks which ones were filled. The other `EXT_*` aggregates and the repeat features
are excluded from the regressor's inputs, because they contain the value being predicted.

### 6. Repeat-applicant features (`src/repeat_applicant_features.py`)
Some people apply more than once. Applicants are matched with **key C** = gender + (birth − registration days) +
(birth − ID-publish days) + region population. Matching is done **within the same set** (train rows with train rows,
test rows with test rows), so no test information is used to build train features. Each application is compared with
the previous and next one in its group: time gap, log-ratios of income / credit / annuity / goods price, and differences in
`EXT_SOURCE`. No target is used. A pooled mode (train and test together) exists in the script, but I did not use it
because of the competition rules.

### 7. Models and blend
LightGBM (small trees, strong regularization, early stopping) and CatBoost (native categorical handling),
both trained on identical stratified 5-fold splits. Their predictions are converted to ranks and averaged,
with the weight chosen on out-of-fold AUC.

## How leakage is prevented

Anything that learns from data (KMeans, the clipping limits, the `EXT_SOURCE` imputer) is fitted only on the training
part of each fold, then applied to the validation fold and to test. Row-level features learn nothing, so they are
computed once. `SK_ID_CURR` is only used to write the submission. This keeps the out-of-fold AUC an honest estimate of the test score.

## Experiments

The scripts in `experiments/` are the tools I used to decide what goes into the final model. Every experiment uses
**identical CV splits and identical model parameters**, so any AUC change comes from the features alone. The differences are small
(often a few thousandths), so the important comparisons were repeated over several seeds.

| Mode | What it does | Output |
|---|---|---|
| `ablation` | Baseline versus loan segmentation with K = 4, 6, 8, 10, 12 | `loan_cluster_comparison.csv` |
| `groups` | Baseline (loan K=4) versus adding each feature group: external-score (`ext`), credit-burden (`credit`), employment-stability (`employ`), and all three together | `feature_group_comparison.csv` |
| `repeat [seed]` / `ext_impute` | Three-way comparison at one seed: A = loan baseline, B = A + repeat-applicant features, C = B + imputed `EXT_SOURCE` | `repeat_feature_comparison_seed<seed>.csv`, `ext_source_imputation_comparison_seed42.csv` |
| `within_set_multi` | The same A/B/C comparison across seeds 21, 42, 7, 100, 2026, with mean and standard deviation to check the gain is real | `within_set_multi_seed_summary.csv` and per-seed files |
| `new_features` (demographic-financial script) | Final stack versus final stack + household and financial interaction features: income, credit and annuity per adult, children share, burden × age, credit bureau inquiry totals, and recent-to-yearly inquiries | `demographic_financial_feature_comparison.csv`, `oof_lgb_demo_fin.npy` |
| `catboost` (CatBoost script) | Trains CatBoost on the selected final features with the same folds, for use in the blend | `oof_catboost.npy`, `test_catboost.npy`, `submission_catboost.csv` |
| `final` | Trains the selected LightGBM configuration and writes the predictions | `oof_lgb2.npy`, `test_lgb2.npy`, `submission_lgb2.csv` |

Recorded results (5-fold OOF AUC, LightGBM):

| Configuration | Seed | OOF AUC |
|---|---|---|
| Baseline features | 42 | 0.7573 |
| Baseline + loan segmentation (K=4) | 42 | 0.7603 |
| Baseline + loan segmentation (K=4) | 2027 | 0.7595 |

The final configuration was selected from the five-seed comparison: **loan segmentation (K=4) + within-set repeat-applicant
features + `EXT_SOURCE` imputation**.

## Repository layout

```
notebooks/home_credit_final.ipynb   full pipeline: cleaning -> features -> models -> blend -> submission
src/data_cleaning.py                standalone cleaning script
src/repeat_applicant_features.py    repeat-applicant features (key C), pooled or within-set mode
experiments/                        the experiment scripts described above
data/                               put the competition files here (not included)
```

## How to run

```bash
pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.csv in data/
jupyter notebook notebooks/home_credit_final.ipynb     # Run all
```

The notebook builds every feature itself and writes `output/submission.csv`. Seeds are fixed (`SEEDS = [42]`;
add more seeds for a more stable but slower run).

To run an experiment, create the repeat features and copy the data and the file next to the script:

```bash
python src/repeat_applicant_features.py --mode within_set
cd experiments
python features_v4_catboost_experiment.py groups
```

## Tools

Python, pandas, NumPy, scikit-learn, LightGBM, CatBoost, Jupyter.

## Data and rules

The competition data is not redistributed here. No external data was used. Predictions come only from trained models,
with no hand-labeling, and all randomness is seeded.

## License

MIT
