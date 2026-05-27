"""
02 — Feature engineering.

A SINGLE shared feature-engineering function used by every model. (In the
original project Lasso and XGBoost each re-implemented their own features,
which made results hard to compare; unifying them here removes that drift.)

Includes:
  - Ordinal encoding of quality/condition scales (Po..Ex -> 1..5).
  - Domain features: total square footage, house age, total bathrooms,
    quality * area interactions, porch/deck totals, binary "has X" flags.
  - Log1p transform of skewed area features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --- Ordinal mappings --------------------------------------------------------
QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUALITY_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
]
ORDINAL_MAPS = {
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "Functional": {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8},
    "LotShape": {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
    "LandSlope": {"Sev": 1, "Mod": 2, "Gtl": 3},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
}

# Skewed area features to log1p-transform.
SKEWED_FEATURES = ["LotArea", "GrLivArea", "TotalSF", "1stFlrSF"]


def _encode_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in QUALITY_COLS:
        if col in df:
            df[f"{col}_Ord"] = df[col].map(QUALITY_MAP).fillna(0).astype(int)
    for col, mapping in ORDINAL_MAPS.items():
        if col in df:
            default = max(mapping.values())  # benign default for true-missing
            df[f"{col}_Ord"] = df[col].map(mapping).fillna(default).astype(int)
    return df


def _add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def g(col, default=0):
        return df[col].fillna(default) if col in df else pd.Series(default, index=df.index)

    # Total / above-grade square footage.
    df["TotalSF"] = g("TotalBsmtSF") + g("1stFlrSF") + g("2ndFlrSF")
    df["AboveGradeSF"] = g("1stFlrSF") + g("2ndFlrSF")

    # Age features (clipped to be non-negative).
    if {"YrSold", "YearBuilt"}.issubset(df.columns):
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    if {"YrSold", "YearRemodAdd"}.issubset(df.columns):
        df["TimeSinceRemodel"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    if {"YearRemodAdd", "YearBuilt"}.issubset(df.columns):
        df["IsRemodeled"] = (df["YearRemodAdd"] > df["YearBuilt"]).astype(int)

    # Bathrooms (half-baths weighted 0.5).
    df["TotalBathrooms"] = (
        g("FullBath") + 0.5 * g("HalfBath")
        + g("BsmtFullBath") + 0.5 * g("BsmtHalfBath")
    )

    # Outdoor space.
    df["TotalPorchSF"] = (
        g("OpenPorchSF") + g("EnclosedPorch") + g("3SsnPorch")
        + g("ScreenPorch") + g("WoodDeckSF")
    )

    # Quality interactions (strong predictors in tree + linear models).
    if "OverallQual" in df:
        df["QualxGrLivArea"] = df["OverallQual"] * g("GrLivArea")
        df["QualxTotalSF"] = df["OverallQual"] * df["TotalSF"]
        if "OverallCond" in df:
            df["QualityIndex"] = df["OverallQual"] * df["OverallCond"]

    # Binary presence flags.
    df["HasBasement"] = (g("TotalBsmtSF") > 0).astype(int)
    df["Has2ndFloor"] = (g("2ndFlrSF") > 0).astype(int)
    df["HasGarage"] = (g("GarageArea") > 0).astype(int)
    df["HasFireplace"] = (g("Fireplaces") > 0).astype(int)
    df["HasPool"] = (g("PoolArea") > 0).astype(int)
    df["HasPorch"] = (df["TotalPorchSF"] > 0).astype(int)

    return df


def _log_transform_skewed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in SKEWED_FEATURES:
        if col in df:
            df[f"{col}_log"] = np.log1p(df[col])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = _encode_ordinals(df)
    df = _add_domain_features(df)
    df = _log_transform_skewed(df)
    return df
