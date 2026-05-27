# Methodology

A detailed walkthrough of the modeling decisions behind this project. The aim
is to show *why* each step was taken, not just *what* the code does.

## 1. Problem and metric

The task is to predict `SalePrice` for residential homes from 79 explanatory
variables describing nearly every aspect of a property — size, quality,
location, age, amenities. Kaggle scores submissions on the **root mean squared
error of `log(SalePrice)`**. Working on the log scale means proportional
errors matter equally across price ranges: being off by \$20k on a \$100k home
is penalized like being off by \$80k on a \$400k home. Every CV score reported
here is on that same log scale, so it is directly comparable to the public
leaderboard.

## 2. Target distribution

Raw `SalePrice` is right-skewed (skew ≈ 1.88) — a long tail of expensive
homes. A `log1p` transform brings it close to symmetric (skew ≈ 0.12), which
both satisfies the metric and stabilizes linear-model residuals.

![Target distribution](../outputs/figures/target_distribution.png)

## 3. Cleaning: the central idea

The single most important insight in the Ames data is that **`NA` usually does
not mean "missing"**. The data dictionary makes this explicit: `BsmtQual = NA`
means the house has no basement; `PoolQC = NA` means no pool. Treating these as
missing values to impute would be wrong and would destroy signal.

So missing values are split into two groups:

- **Meaningful absences** → filled with `"None"` (categoricals) or `0`
  (areas/counts). These cover basement, garage, fireplace, pool, fence, and
  alley features.
- **Genuine missing values** → imputed from **training statistics only**.
  `LotFrontage` is filled by neighborhood median (lots in the same
  neighborhood are similar), with an overall-median fallback. Other numeric
  gaps use the train median; categorical gaps use the train mode.

Computing every imputation statistic on the training set and applying it to
both splits prevents test information from leaking into the fitted transforms —
a subtle but real source of overoptimistic CV scores.

Two more cleaning steps follow:

- **Consistency checks** repair logical contradictions: no basement but
  basement bathrooms; zero garage area but positive car capacity; remodel year
  before build year; masonry area/type disagreement.
- **Outlier capping** limits a handful of area features to domain-reasonable
  ranges (e.g. `GrLivArea` to 500–8,000 sq ft), using the 95th percentile for
  high-end caps rather than hard limits.

## 4. Feature engineering

All models share one feature-engineering function, so any score difference
reflects the model, not divergent features.

**Ordinal encoding.** Quality and condition scales are inherently ordered, so
`Po < Fa < TA < Gd < Ex` becomes `1 < 2 < 3 < 4 < 5` (with `0` for absent).
This applies to exterior, basement, kitchen, fireplace, and garage quality,
plus basement exposure, finish type, functionality, lot shape, and slope.

**Domain features.** Real-estate intuition motivates several constructed
features:

- `TotalSF` = basement + 1st floor + 2nd floor — overall living footprint.
- `HouseAge`, `TimeSinceRemodel`, `IsRemodeled` — temporal condition.
- `TotalBathrooms` — full + 0.5·half across floors and basement.
- `TotalPorchSF` — combined outdoor space.
- `QualxTotalSF`, `QualxGrLivArea` — quality×size interactions.
- Binary flags: `HasBasement`, `HasGarage`, `HasFireplace`, `HasPool`, etc.

**Skew correction.** Skewed area features (`LotArea`, `GrLivArea`, `TotalSF`,
`1stFlrSF`) get a `log1p` companion column.

The XGBoost importance ranking validates this work: the engineered
`QualxTotalSF` interaction is the single strongest predictor, well ahead of any
raw feature.

![Feature importance](../outputs/figures/xgb_feature_importance.png)

## 5. Models

**Lasso.** After one-hot encoding, the feature space is wide (~320 columns) and
many features are weak. L1 regularization performs automatic feature selection,
shrinking irrelevant coefficients to zero. Features are standardized inside the
pipeline so the penalty applies fairly, and `alpha` is chosen by internal CV.
Result: **0.1357** CV RMSE.

**XGBoost.** Gradient-boosted trees capture non-linear relationships and
feature interactions that a linear model cannot. Hyperparameters (learning
rate, depth, subsampling, regularization, tree count) are tuned with a 25-trial
randomized search, each trial scored by 5-fold CV. The search favored shallow
trees (depth 3) with strong L2 regularization — sensible for ~1,500 rows.
Result: **0.1285** CV RMSE.

## 6. Ensemble

Lasso and XGBoost are trained independently, then blended. Because a linear
model and a tree ensemble make uncorrelated errors, a weighted average reduces
variance. The blend weight is chosen to minimize error on the **out-of-fold**
predictions — these were never trained on the rows they score, so the search is
leak-free. The optimum (0.31 Lasso / 0.69 XGB) gives **0.1266**, beating both
components.

| Model | CV RMSE (log) |
|---|---|
| Lasso | 0.1357 |
| XGBoost | 0.1285 |
| Blend | **0.1266** |

## 7. Validation and reproducibility

Every reported number is an out-of-fold 5-fold CV estimate, which is a more
honest performance signal than a single hold-out split on a dataset this size.
A fixed random seed (`config.SEED`) makes the entire pipeline reproducible:
rerunning yields identical scores.

## 8. From baseline to Kaggle: the iteration that matters

The pipeline above (in `src/`) is the v1 baseline. The notebook
(`notebooks/house_prices_experiments.ipynb`) extends it and submits to Kaggle.
The honest record of what helped:

| Iteration | Change | CV RMSE | Public LB |
|---|---|---|---|
| v1 | Cleaning + features, Lasso + XGBoost blend | 0.1090 | 0.12284 |
| v2 | + target encoding, + diverse models, optimized blend of 8 learners | 0.1081 | **0.12071** |
| v3 | + Optuna tuning + multi-seed averaging | 0.1057 | 0.12111 |

**v1 → v2** added three things: K-fold target encoding for `Neighborhood` and
other high-cardinality categoricals (a smoothed, leak-free mean-of-target that
carries more signal than 25 sparse one-hot columns); two more diverse base
learners (SVR and KernelRidge); and an eight-model optimized blend. Both CV and
LB improved — a genuine generalization gain.

**v2 → v3** added Optuna hyperparameter tuning and multi-seed averaging. CV fell
clearly (0.1081 → 0.1057), but the **leaderboard did not improve** (0.12111,
marginally worse than 0.12071).

## 9. The key lesson: overfitting the validation procedure

The v3 result is the most instructive part of the project. There is a persistent
~0.013 gap between CV (~0.108) and LB (~0.121) on this dataset, because the test
set is drawn slightly differently from training and the public LB scores only
part of it. Cross-validation is therefore a *biased* estimate of leaderboard
performance.

When tuning optimizes hard against CV, it captures two things: real signal, and
the idiosyncratic noise of that particular validation split. The signal
generalizes; the noise does not. v3's extra 0.0024 of CV improvement was mostly
the latter, which is why it failed to transfer — and slightly hurt — on unseen
data.

The engineering decision: **when additional effort improves one imperfect signal
(CV) but not the other (LB), stop.** v2 was kept as the final model. Continuing
to tune would have meant optimizing a number rather than the underlying problem.

## 10. Validation and reproducibility

Every CV number is an out-of-fold 5-fold estimate — a more honest signal than a
single hold-out on a dataset this size — and every LB number is an actual Kaggle
submission. A fixed random seed makes the pipeline reproducible.

Genuine gains beyond v2 would require qualitatively different work (extensive
domain feature engineering, addressing the train/test distribution shift, or
external data), not more tuning — a high effort-to-reward path left out of scope.
