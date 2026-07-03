"""Runnable quickstart demo for regdiag.

Fits a deliberately slightly-misspecified linear model on a toy dataset so the
diagnostic plots actually show something interesting, then walks through the
sklearn, statsmodels, and generic (black-box) code paths.

Run: python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

import regdiag


def make_toy_dataset(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    X = np.column_stack([x1, x2, x3])

    # true relationship has a mild quadratic term in x1 that a linear model
    # will miss, plus mild heteroscedasticity -- gives the diagnostic plots
    # something real to show.
    noise = rng.normal(scale=0.5 + 0.5 * np.abs(x1), size=n)
    y = 1.0 + 2.0 * x1 + 0.8 * x1**2 - 1.5 * x2 + 0.5 * x3 + noise
    return X, y


def main():
    X, y = make_toy_dataset()

    print("=== sklearn LinearRegression ===")
    model = LinearRegression().fit(X, y)
    diag = regdiag.diagnose(
        model, X, y, feature_names=["x1", "x2", "x3"], save="assets/diagnostics_demo.png"
    )
    print(diag.summary())

    print("\n=== generic (black-box) mode: RandomForestRegressor ===")
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
    rf_diag = regdiag.diagnose(rf, X, y, plot=False)
    print(rf_diag.summary())
    try:
        rf_diag.vif()
    except regdiag.NotLinearModelError as exc:
        print(f"\nAs expected, .vif() on a black-box model raises: {exc}")


if __name__ == "__main__":
    main()
