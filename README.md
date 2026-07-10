# Imbalanced Binary Classification — Auto Insurance Claim Prediction

Predicting whether a driver will file an auto insurance claim, using a dataset of ~595K
policyholders where only 3.6% filed a claim — a severe class imbalance problem. The dataset
schema (`ps_ind_*`, `ps_reg_*`, `ps_car_*`, `ps_calc_*` columns with `_bin`/`_cat` suffixes,
missing values encoded as `-1`) matches Kaggle's
[Porto Seguro's Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction)
competition dataset.

## What this covers

- Stratified train/validation/test splitting
- Missing-value analysis and imputation strategy
- Binning and feature transformation, evaluated head-to-head against a common baseline
- Multiple class-balancing techniques (random undersampling, SMOTE, class weighting) compared
  directly rather than defaulting to one
- Feature selection (filter + embedded methods, no PCA) and PCA-based dimensionality reduction,
  evaluated separately and in combination
- A single held-out test set touched only once, at the very end, for an honest final comparison

## Key findings

1. **Class balancing is the single biggest lever.** F1 jumps from 0.0009 (unbalanced baseline) to
   ~0.10 once the 96.4%/3.6% imbalance is addressed — random undersampling (ratio 0.75) and
   class-weighting perform similarly; SMOTE underperforms both, likely because synthetic samples
   in this high-dimensional, heavily-overlapping feature space don't add a clean signal.
2. **Binning adds nothing** for a Random Forest, since tree splits already do implicit binning.
3. **Feature engineering, selection, and PCA each give only marginal gains** on top of a balanced
   baseline (F1 ≈ 0.10–0.107) — none of them meaningfully outperform simply fixing the class
   imbalance.
4. **Final test-set result:** the balanced baseline alone (F1 = 0.1070) beat every more elaborate
   pipeline combination, reinforcing that for this dataset, addressing imbalance matters far more
   than downstream feature/dimensionality tricks.

## Running it

```bash
pip install -r requirements.txt
```

The notebook expects a `data.csv` in this folder (595,212 rows × 58 feature columns + a binary
target column named `y`) — not included here due to size and Kaggle's redistribution terms.
Download the training set from the
[Porto Seguro's Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/data)
competition, save it as `data.csv`, and rename its target column to `y` if needed.

## Stack

pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), SciPy, Matplotlib, Seaborn.
