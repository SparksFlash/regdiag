import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from regdiag import diagnose
from regdiag.exceptions import InsufficientDataError, SingularDesignMatrixError


def test_collinear_raises(collinear_data):
    model = LinearRegression().fit(*collinear_data)
    with pytest.raises(SingularDesignMatrixError):
        diagnose(model, *collinear_data, plot=False)


def test_underdetermined_raises(underdetermined_data):
    model = LinearRegression().fit(*underdetermined_data)
    with pytest.raises(InsufficientDataError):
        diagnose(model, *underdetermined_data, plot=False)


def test_statsmodels_wls_not_supported(linear_data):
    sm_api = pytest.importorskip("statsmodels.api")
    X, y = linear_data
    X_const = sm_api.add_constant(X)
    weights = np.ones(len(y))
    results = sm_api.WLS(y, X_const, weights=weights).fit()
    with pytest.raises(NotImplementedError):
        diagnose(results, X, y, plot=False)


def test_no_intercept_sklearn_model(linear_data):
    X, y = linear_data
    model = LinearRegression(fit_intercept=False).fit(X, y)
    d = diagnose(model, X, y, plot=False)
    assert d.mode == "linear"
    assert d._adapter.has_intercept is False


def test_generic_mode_with_plain_object_exposing_predict(linear_data):
    X, y = linear_data

    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X))

    d = diagnose(DummyModel(), X, y, plot=False)
    assert d.mode == "generic"
