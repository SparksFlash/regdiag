import numpy as np
import pytest

from regdiag.stats import (
    breusch_pagan_test,
    compute_linear_diagnostics,
    hat_diagonal,
    variance_inflation_factors,
)

sm_api = pytest.importorskip("statsmodels.api")
sm_outliers = pytest.importorskip("statsmodels.stats.outliers_influence")
sm_diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")


def _fit_ols(X, y):
    X_const = sm_api.add_constant(X)
    return sm_api.OLS(y, X_const).fit(), X_const


def test_hat_diagonal_matches_statsmodels(linear_data):
    X, y = linear_data
    results, X_const = _fit_ols(X, y)
    expected = results.get_influence().hat_matrix_diag
    actual = hat_diagonal(X_const)
    np.testing.assert_allclose(actual, expected, atol=1e-8)


def test_cooks_distance_matches_statsmodels(linear_data_with_outliers):
    X, y = linear_data_with_outliers
    results, X_const = _fit_ols(X, y)
    influence = results.get_influence()
    expected_cooks, _ = influence.cooks_distance
    n_params = X_const.shape[1]
    diag = compute_linear_diagnostics(X_const, np.asarray(results.resid), n_params)
    np.testing.assert_allclose(diag.cooks_distance, expected_cooks, rtol=1e-4, atol=1e-8)


def test_studentized_residuals_matches_statsmodels(linear_data):
    X, y = linear_data
    results, X_const = _fit_ols(X, y)
    influence = results.get_influence()
    expected = influence.resid_studentized_external
    n_params = X_const.shape[1]
    diag = compute_linear_diagnostics(X_const, np.asarray(results.resid), n_params)
    np.testing.assert_allclose(diag.studentized_residuals, expected, rtol=1e-3, atol=1e-6)


def test_vif_matches_statsmodels(linear_data):
    X, y = linear_data
    _, X_const = _fit_ols(X, y)
    expected = [
        sm_outliers.variance_inflation_factor(X_const, i) for i in range(1, X_const.shape[1])
    ]
    actual = variance_inflation_factors(X_const, has_intercept=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-4)


def test_breusch_pagan_matches_statsmodels(linear_data):
    X, y = linear_data
    results, X_const = _fit_ols(X, y)
    lm_stat, lm_pvalue, _, _ = sm_diagnostic.het_breuschpagan(results.resid, X_const)
    result = breusch_pagan_test(np.asarray(results.resid), X_const)
    np.testing.assert_allclose(result.statistic, lm_stat, rtol=1e-6)
    np.testing.assert_allclose(result.p_value, lm_pvalue, rtol=1e-6)


def test_zero_residual_variance_raises():
    from regdiag.exceptions import ZeroResidualVarianceError

    n = 20
    X = np.column_stack([np.ones(n), np.arange(n, dtype=float)])
    y = X @ np.array([1.0, 2.0])  # perfect fit, zero residuals
    with pytest.raises(ZeroResidualVarianceError):
        compute_linear_diagnostics(X, y - X @ np.array([1.0, 2.0]), n_params=2)
