"""
04 — Ensemble (blend).

The original project trained Lasso and XGBoost separately but never combined
them. A linear model and a tree model make different kinds of errors, so a
blend usually beats either alone. We find the optimal convex blend weight on
the out-of-fold predictions (no leakage — OOF preds were never trained on the
rows they score), then apply that weight to the test predictions.

Requires model_lasso.py and model_xgb.py to have been run first (they save
their OOF and test predictions to outputs/).
"""
from __future__ import annotations

import numpy as np

import config
from utils import load_clean_engineered, rmse_log, save_submission


def best_blend_weight(y_log, oof_a, oof_b):
    """Return w in [0,1] minimizing RMSE of w*a + (1-w)*b."""
    weights = np.linspace(0, 1, 101)
    scores = [rmse_log(y_log, w * oof_a + (1 - w) * oof_b) for w in weights]
    best = int(np.argmin(scores))
    return weights[best], scores[best]


def main():
    _, _, y_log = load_clean_engineered()

    oof_lasso = np.load(config.OUTPUTS / "oof_lasso.npy")
    oof_xgb = np.load(config.OUTPUTS / "oof_xgb.npy")
    test_lasso = np.load(config.OUTPUTS / "test_lasso_log.npy")
    test_xgb = np.load(config.OUTPUTS / "test_xgb_log.npy")

    rmse_lasso = rmse_log(y_log, oof_lasso)
    rmse_xgb = rmse_log(y_log, oof_xgb)
    w, blend_rmse = best_blend_weight(y_log, oof_lasso, oof_xgb)

    print(f"Lasso  OOF CV RMSE: {rmse_lasso:.5f}")
    print(f"XGB    OOF CV RMSE: {rmse_xgb:.5f}")
    print(f"Blend  OOF CV RMSE: {blend_rmse:.5f}  (weight: {w:.2f} Lasso / {1-w:.2f} XGB)")

    test_blend_log = w * test_lasso + (1 - w) * test_xgb
    test_ids = _recover_test_ids()
    save_submission(test_ids, np.expm1(test_blend_log), "submission_blend.csv")

    # Save a small results summary for the README.
    summary = (
        f"Lasso CV RMSE (log): {rmse_lasso:.5f}\n"
        f"XGBoost CV RMSE (log): {rmse_xgb:.5f}\n"
        f"Blend CV RMSE (log): {blend_rmse:.5f} (w={w:.2f})\n"
    )
    (config.OUTPUTS / "results_summary.txt").write_text(summary)
    print("\n" + summary)


def _recover_test_ids():
    import pandas as pd
    return pd.read_csv(config.TEST_RAW)[config.ID_COL].values


if __name__ == "__main__":
    main()
