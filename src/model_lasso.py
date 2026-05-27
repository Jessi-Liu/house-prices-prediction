"""
03a — Lasso regression.

A regularized linear baseline. Lasso is a good fit for this problem because
the one-hot + engineered feature space is wide and many features are weak;
the L1 penalty performs automatic feature selection. Features are
standardized inside a pipeline so the penalty is applied fairly.

Outputs: out-of-fold CV RMSE (log scale) and a test-set submission.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from utils import (
    build_design_matrices,
    load_clean_engineered,
    rmse_log,
    save_submission,
)


def build_model():
    # LassoCV selects alpha via internal CV; StandardScaler keeps the penalty fair.
    return make_pipeline(
        StandardScaler(),
        LassoCV(n_alphas=100, cv=5, random_state=config.SEED, max_iter=10000),
    )


def main():
    train_fe, test_fe, y_log = load_clean_engineered()
    X_train, X_test, test_ids = build_design_matrices(train_fe, test_fe)
    print(f"Design matrix: train {X_train.shape}, test {X_test.shape}")

    model = build_model()

    # Honest CV estimate via out-of-fold predictions.
    kf = KFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof = cross_val_predict(model, X_train, y_log, cv=kf, n_jobs=-1)
    cv = rmse_log(y_log, oof)
    print(f"Lasso OOF CV RMSE (log): {cv:.5f}")

    # Fit on all data and predict test.
    model.fit(X_train, y_log)
    chosen_alpha = model.named_steps["lassocv"].alpha_
    print(f"Selected alpha: {chosen_alpha:.6f}")

    preds = np.expm1(model.predict(X_test))
    save_submission(test_ids, preds, "submission_lasso.csv")

    # Persist OOF for the ensemble step.
    np.save(config.OUTPUTS / "oof_lasso.npy", oof)
    np.save(config.OUTPUTS / "test_lasso_log.npy", model.predict(X_test))
    return cv


if __name__ == "__main__":
    main()
