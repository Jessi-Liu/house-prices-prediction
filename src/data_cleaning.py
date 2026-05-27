"""
01 — Data cleaning.

Ported and tidied from the team's original R cleaning pipeline. The core
ideas are preserved deliberately because they reflect real domain reasoning
about the Ames housing data:

  1. Distinguish *meaningful* NAs (NA = "feature absent", e.g. no basement)
     from *true* missing values that need imputation.
  2. Impute true missing values using **training-set statistics only**, to
     avoid leaking test information into the fitted transformations.
  3. Run cross-feature logical consistency checks (e.g. a house with no
     basement should not report basement bathrooms).
  4. Cap implausible area outliers using domain ranges.

Run as a script to produce data/processed/{train,test}_clean.csv, or import
`clean_data` to use the function directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

# --- NA classification -------------------------------------------------------
# For these categoricals, NA genuinely means "this feature is absent".
MEANINGFUL_NA_CATEGORICAL = [
    # Basement
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    # Garage / fireplace
    "GarageType", "GarageFinish", "GarageQual", "GarageCond", "FireplaceQu",
    # Optional amenities
    "PoolQC", "Fence", "MiscFeature", "Alley",
]

# For these numerics, NA means "0 of this thing" (no basement -> 0 sqft, etc.).
MEANINGFUL_NA_NUMERIC = [
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath",
    "GarageYrBlt", "GarageCars", "GarageArea",
    "MasVnrArea",
]

# True missing categoricals -> impute with training-set mode.
MODE_IMPUTE_CATEGORICAL = [
    "Electrical", "MSZoning", "Utilities", "Exterior1st", "Exterior2nd",
    "KitchenQual", "Functional", "SaleType",
]

# Domain-reasonable area ranges (sq ft). Values outside are capped.
AREA_LIMITS = {
    "GrLivArea": (500, 8000),
    "LotArea": (1000, 100000),
    "TotalBsmtSF": (0, 5000),
    "GarageArea": (0, 2000),
    "MasVnrArea": (0, 2000),
}


def _fill_meaningful_nas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in MEANINGFUL_NA_CATEGORICAL:
        if col in df:
            df[col] = df[col].fillna("None")
    for col in MEANINGFUL_NA_NUMERIC:
        if col in df:
            df[col] = df[col].fillna(0)
    if "MasVnrType" in df:
        df["MasVnrType"] = df["MasVnrType"].fillna("None")
    return df


def _impute_true_missing(train: pd.DataFrame, test: pd.DataFrame):
    """Impute remaining missing values using TRAIN statistics only."""
    train, test = train.copy(), test.copy()

    # LotFrontage: median per neighborhood (learned from train), with an
    # overall-median fallback for neighborhoods unseen in train.
    if {"LotFrontage", "Neighborhood"}.issubset(train.columns):
        nbhd_median = train.groupby("Neighborhood")["LotFrontage"].median()
        overall_median = train["LotFrontage"].median()

        def fill_frontage(d):
            mapped = d["Neighborhood"].map(nbhd_median)
            d["LotFrontage"] = d["LotFrontage"].fillna(mapped).fillna(overall_median)
            return d

        train = fill_frontage(train)
        test = fill_frontage(test)

    # Numeric leftovers -> train median.
    for col in ["GarageCars", "GarageArea"]:
        if col in train:
            med = train[col].median()
            train[col] = train[col].fillna(med)
            test[col] = test[col].fillna(med)

    # Categorical leftovers -> train mode.
    for col in MODE_IMPUTE_CATEGORICAL:
        if col in train and (train[col].isna().any() or test[col].isna().any()):
            mode_val = train[col].mode(dropna=True)
            if len(mode_val):
                train[col] = train[col].fillna(mode_val[0])
                test[col] = test[col].fillna(mode_val[0])

    return train, test


def _consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Fix cross-feature logical contradictions."""
    df = df.copy()

    # No basement but basement bathrooms reported.
    if {"TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath"}.issubset(df.columns):
        bad = (df["TotalBsmtSF"] == 0) & (
            (df["BsmtFullBath"] > 0) | (df["BsmtHalfBath"] > 0)
        )
        df.loc[bad, ["BsmtFullBath", "BsmtHalfBath"]] = 0

    # Garage area 0 but positive car capacity.
    if {"GarageArea", "GarageCars"}.issubset(df.columns):
        bad = (df["GarageArea"] == 0) & (df["GarageCars"] > 0)
        df.loc[bad, "GarageCars"] = 0

    # Year sanity.
    if {"YearBuilt", "YearRemodAdd", "YrSold"}.issubset(df.columns):
        bad = df["YearRemodAdd"] < df["YearBuilt"]
        df.loc[bad, "YearRemodAdd"] = df.loc[bad, "YearBuilt"]
        bad = df["YearBuilt"] > df["YrSold"]
        df.loc[bad, "YearBuilt"] = df.loc[bad, "YrSold"]

    # Masonry veneer type/area agreement.
    if {"MasVnrType", "MasVnrArea"}.issubset(df.columns):
        bad = (df["MasVnrArea"] > 0) & (df["MasVnrType"] == "None")
        df.loc[bad, "MasVnrType"] = "BrkFace"
        bad = (df["MasVnrArea"] == 0) & (df["MasVnrType"] != "None")
        df.loc[bad, "MasVnrType"] = "None"

    return df


def _cap_area_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in AREA_LIMITS.items():
        if col in df:
            # Work in float to allow percentile-based caps, then leave as float.
            df[col] = df[col].astype(float)
            df.loc[(df[col] < lo) & (df[col] > 0), col] = lo
            high = df[col] > hi
            if high.any():
                p95 = df[col].quantile(0.95)
                df.loc[high, col] = float(min(hi, p95))
    return df


def clean_data(train: pd.DataFrame, test: pd.DataFrame):
    """Full cleaning pipeline. Returns (train_clean, test_clean)."""
    train = _fill_meaningful_nas(train)
    test = _fill_meaningful_nas(test)

    train, test = _impute_true_missing(train, test)

    train = _consistency_checks(train)
    test = _consistency_checks(test)

    train = _cap_area_outliers(train)
    test = _cap_area_outliers(test)

    # Final safety net: any straggler NAs.
    for df in (train, test):
        num = df.select_dtypes(include=[np.number]).columns
        cat = df.select_dtypes(exclude=[np.number]).columns
        df[num] = df[num].fillna(0)
        df[cat] = df[cat].fillna("None")

    return train, test


def main():
    train = pd.read_csv(config.TRAIN_RAW)
    test = pd.read_csv(config.TEST_RAW)
    print(f"Raw shapes  -> train {train.shape}, test {test.shape}")

    train_clean, test_clean = clean_data(train, test)

    assert train_clean.isna().sum().sum() == 0, "train still has NAs"
    assert test_clean.isna().sum().sum() == 0, "test still has NAs"

    train_clean.to_csv(config.TRAIN_PROCESSED, index=False)
    test_clean.to_csv(config.TEST_PROCESSED, index=False)
    print(f"Saved clean -> {config.TRAIN_PROCESSED.relative_to(config.ROOT)}")
    print(f"Saved clean -> {config.TEST_PROCESSED.relative_to(config.ROOT)}")
    print(f"Remaining NAs: train {train_clean.isna().sum().sum()}, "
          f"test {test_clean.isna().sum().sum()}")


if __name__ == "__main__":
    main()
