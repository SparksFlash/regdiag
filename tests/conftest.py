import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def linear_data(rng):
    n, p = 200, 3
    X = rng.normal(size=(n, p))
    true_coef = np.array([2.0, -1.5, 0.5])
    y = 1.0 + X @ true_coef + rng.normal(scale=1.0, size=n)
    return X, y


@pytest.fixture
def linear_data_with_outliers(linear_data):
    X, y = linear_data
    X = X.copy()
    y = y.copy()
    X[0] = X[0] * 10  # high-leverage point
    y[1] += 30  # large-residual outlier
    return X, y


@pytest.fixture
def collinear_data(rng):
    n = 50
    x1 = rng.normal(size=n)
    X = np.column_stack([x1, x1 * 2.0])  # perfectly collinear
    y = 1.0 + x1 + rng.normal(scale=0.1, size=n)
    return X, y


@pytest.fixture
def underdetermined_data(rng):
    n, p = 3, 5
    X = rng.normal(size=(n, p))
    y = rng.normal(size=n)
    return X, y


@pytest.fixture
def fitted_sklearn_linear(linear_data):
    from sklearn.linear_model import LinearRegression

    X, y = linear_data
    model = LinearRegression().fit(X, y)
    return model, X, y


@pytest.fixture
def fitted_sklearn_ridge(linear_data):
    from sklearn.linear_model import Ridge

    X, y = linear_data
    model = Ridge(alpha=1.0).fit(X, y)
    return model, X, y


@pytest.fixture
def fitted_statsmodels_ols(linear_data):
    sm_api = pytest.importorskip("statsmodels.api")
    X, y = linear_data
    X_const = sm_api.add_constant(X)
    model = sm_api.OLS(y, X_const).fit()
    return model, X, y


@pytest.fixture
def fitted_random_forest(linear_data):
    from sklearn.ensemble import RandomForestRegressor

    X, y = linear_data
    model = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    return model, X, y
