"""
03b — XGBoost regression.

A gradient-boosted tree model. Captures non-linearities and feature
interactions that the linear Lasso cannot. Hyperparameters are tuned with a
small randomized search over K-fold CV (mirroring the original project's
approach, reimplemented with scikit-learn's xgboost API).

Outputs: tuned CV RMSE (log scale), a feature-importance figure, a
predicted-vs-actual figure, and a test-set submission.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBRegressor

import config
from utils import (
    build_design_matrices,
    load_clean_engineered,
    rmse_log,
    save_submission,
)

N_TRIALS = 25

PARAM_SPACE = {
    "learning_rate": lambda r: r.uniform(0.02, 0.15),
    "max_depth": lambda r: int(r.integers(3, 8)),
    "subsample": lambda r: r.uniform(0.6, 1.0),
    "colsample_bytree": lambda r: r.uniform(0.6, 1.0),
    "min_child_weight": lambda r: int(r.choice([1, 2, 3, 5, 8])),
    "reg_lambda": lambda r: float(r.choice([0.5, 1, 2, 5])),
    "reg_alpha": lambda r: float(r.choice([0, 0.1, 0.5, 1])),
    "n_estimators": lambda r: int(r.choice([400, 600, 900, 1200])),
}


def sample_params(rng):
    return {k: f(rng) for k, f in PARAM_SPACE.items()}


def make_model(params):
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=config.SEED,
        n_jobs=-1,
        **params,
    )


def random_search(X, y):
    rng = np.random.default_rng(config.SEED)
    kf = KFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)

    best_rmse, best_params = np.inf, None
    for i in range(N_TRIALS):
        params = sample_params(rng)
        oof = cross_val_predict(make_model(params), X, y, cv=kf, n_jobs=-1)
        score = rmse_log(y, oof)
        if score < best_rmse:
            best_rmse, best_params = score, params
            print(f"  trial {i:2d}: new best CV RMSE {score:.5f}")
    return best_params, best_rmse


def plot_feature_importance(model, feature_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = pd.Series(model.feature_importances_, index=feature_names)
    top = imp.sort_values(ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_title("XGBoost — Top 20 Feature Importances (gain)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    path = config.FIGURES / "xgb_feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {path.relative_to(config.ROOT)}")


def plot_pred_vs_actual(y_log, oof_log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actual, pred = np.expm1(y_log), np.expm1(oof_log)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(actual, pred, alpha=0.4, s=18, color="#4C72B0")
    lims = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlabel("Actual SalePrice")
    ax.set_ylabel("Predicted SalePrice (OOF)")
    ax.set_title("XGBoost — Predicted vs Actual")
    fig.tight_layout()
    path = config.FIGURES / "xgb_pred_vs_actual.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {path.relative_to(config.ROOT)}")


def main():
    train_fe, test_fe, y_log = load_clean_engineered()
    X_train, X_test, test_ids = build_design_matrices(train_fe, test_fe)
    print(f"Design matrix: train {X_train.shape}, test {X_test.shape}")

    print(f"Random search ({N_TRIALS} trials, {config.N_FOLDS}-fold CV)...")
    best_params, best_rmse = random_search(X_train, y_log)
    print(f"Tuned XGBoost CV RMSE (log): {best_rmse:.5f}")
    print(f"Best params: {best_params}")

    # OOF for ensemble + plots.
    kf = KFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof_log = cross_val_predict(make_model(best_params), X_train, y_log, cv=kf, n_jobs=-1)

    final = make_model(best_params).fit(X_train, y_log)
    test_log = final.predict(X_test)

    plot_feature_importance(final, X_train.columns)
    plot_pred_vs_actual(y_log, oof_log)

    save_submission(test_ids, np.expm1(test_log), "submission_xgb.csv")
    np.save(config.OUTPUTS / "oof_xgb.npy", oof_log)
    np.save(config.OUTPUTS / "test_xgb_log.npy", test_log)
    return best_rmse


if __name__ == "__main__":
    main()
