"""
00 — Exploratory data analysis (figure generation).

Produces two figures used in the report and README:
  - Target distribution before/after log transform (motivates log1p modeling).
  - Correlation of the strongest numeric predictors with SalePrice.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def plot_target_distribution(train):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    price = train[config.TARGET]

    axes[0].hist(price, bins=40, color="#C44E52", alpha=0.85)
    axes[0].set_title(f"SalePrice (raw)\nskew = {price.skew():.2f}")
    axes[0].set_xlabel("SalePrice")

    logp = np.log1p(price)
    axes[1].hist(logp, bins=40, color="#4C72B0", alpha=0.85)
    axes[1].set_title(f"log1p(SalePrice)\nskew = {logp.skew():.2f}")
    axes[1].set_xlabel("log1p(SalePrice)")

    fig.suptitle("Log transform normalizes the target", y=1.02, fontsize=12)
    fig.tight_layout()
    path = config.FIGURES / "target_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {path.relative_to(config.ROOT)}")


def plot_top_correlations(train, k=12):
    num = train.select_dtypes(include=[np.number])
    corr = num.corr()[config.TARGET].drop(config.TARGET)
    top = corr.abs().sort_values(ascending=True).tail(k)
    signed = corr[top.index]

    colors = ["#4C72B0" if v > 0 else "#C44E52" for v in signed.values]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(signed.index, signed.values, color=colors)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(f"Top {k} numeric correlations with SalePrice")
    ax.set_xlabel("Pearson correlation")
    fig.tight_layout()
    path = config.FIGURES / "top_correlations.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {path.relative_to(config.ROOT)}")


def main():
    train = pd.read_csv(config.TRAIN_RAW)
    plot_target_distribution(train)
    plot_top_correlations(train)


if __name__ == "__main__":
    main()
