"""
run_pipeline.py — execute the full project end to end.

    python src/run_pipeline.py

Steps: clean -> EDA figures -> Lasso -> XGBoost -> ensemble. Each step also
runs standalone (e.g. `python src/model_xgb.py`).
"""
import data_cleaning
import eda
import model_lasso
import model_xgb
import model_ensemble


def main():
    print("=" * 60, "\n[1/5] Data cleaning")
    data_cleaning.main()

    print("=" * 60, "\n[2/5] EDA figures")
    eda.main()

    print("=" * 60, "\n[3/5] Lasso")
    model_lasso.main()

    print("=" * 60, "\n[4/5] XGBoost")
    model_xgb.main()

    print("=" * 60, "\n[5/5] Ensemble")
    model_ensemble.main()

    print("=" * 60, "\nDone. See outputs/ for submissions and figures.")


if __name__ == "__main__":
    main()
