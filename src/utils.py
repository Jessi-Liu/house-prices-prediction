"""
Shared utilities: matrix preparation, train/test alignment, and the metric.

The Kaggle competition is scored on RMSE of log(SalePrice); we follow the
same convention everywhere so CV scores are directly comparable to the
leaderboard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from data_cleaning import clean_data
from feature_engineering import engineer_features


def rmse_log(y_true, y_pred) -> float:
    """RMSE on the log scale. Inputs are assumed already log1p-transformed."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def load_clean_engineered():
    """Load raw -> clean -> engineer. Returns (train_fe, test_fe, y_log).

    Uses the processed CSVs if present, else builds them from raw on the fly,
    so the modeling scripts run standalone without a separate cleaning step.
    """
    if config.TRAIN_PROCESSED.exists() and config.TEST_PROCESSED.exists():
        train = pd.read_csv(config.TRAIN_PROCESSED)
        test = pd.read_csv(config.TEST_PROCESSED)
    else:
        train_raw = pd.read_csv(config.TRAIN_RAW)
        test_raw = pd.read_csv(config.TEST_RAW)
        train, test = clean_data(train_raw, test_raw)

    y_log = np.log1p(train[config.TARGET].values)
    train_fe = engineer_features(train.drop(columns=[config.TARGET]))
    test_fe = engineer_features(test)
    return train_fe, test_fe, y_log


def build_design_matrices(train_fe: pd.DataFrame, test_fe: pd.DataFrame):
    """One-hot encode categoricals and align train/test columns.

    Returns (X_train, X_test, test_ids) as numpy-friendly DataFrames with
    identical, ordered columns.
    """
    test_ids = test_fe[config.ID_COL].values

    drop = [c for c in (config.ID_COL,) if c in train_fe]
    train_x = train_fe.drop(columns=drop, errors="ignore")
    test_x = test_fe.drop(columns=drop, errors="ignore")

    combined = pd.concat([train_x, test_x], keys=["train", "test"])
    combined = pd.get_dummies(combined, drop_first=False)

    X_train = combined.xs("train").reset_index(drop=True)
    X_test = combined.xs("test").reset_index(drop=True)

    # Guarantee identical column order (get_dummies on the concat already
    # aligns them, but this makes the contract explicit).
    X_test = X_test[X_train.columns]
    return X_train, X_test, test_ids


def save_submission(test_ids, preds, filename: str):
    """preds are on the ORIGINAL price scale."""
    out = pd.DataFrame({config.ID_COL: test_ids, config.TARGET: preds})
    path = config.SUBMISSIONS / filename
    out.to_csv(path, index=False)
    print(f"Saved submission -> {path.relative_to(config.ROOT)}")
    return path
