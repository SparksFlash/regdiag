import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from regdiag.adapters import (
    GenericPredictAdapter,
    SklearnLinearAdapter,
    StatsmodelsOLSAdapter,
    get_adapter,
)
from regdiag.exceptions import InsufficientDataError, SingularDesignMatrixError


def test_get_adapter_sklearn_linear(fitted_sklearn_linear):
    model, X, y = fitted_sklearn_linear
    adapter = get_adapter(model, X, y)
    assert isinstance(adapter, SklearnLinearAdapter)
    assert adapter.is_linear


def test_get_adapter_statsmodels(fitted_statsmodels_ols):
    model, X, y = fitted_statsmodels_ols
    adapter = get_adapter(model, X, y)
    assert isinstance(adapter, StatsmodelsOLSAdapter)
    assert adapter.is_linear


def test_get_adapter_generic(fitted_random_forest):
    model, X, y = fitted_random_forest
    adapter = get_adapter(model, X, y)
    assert isinstance(adapter, GenericPredictAdapter)
    assert not adapter.is_linear


def test_get_adapter_rejects_unrecognized_object():
    class NotAModel:
        pass

    with pytest.raises(TypeError):
        get_adapter(NotAModel(), np.zeros((10, 2)), np.zeros(10))


def test_singular_design_matrix_detected(collinear_data):
    model = LinearRegression().fit(*collinear_data)
    with pytest.raises(SingularDesignMatrixError):
        get_adapter(model, *collinear_data)


def test_insufficient_data_detected(underdetermined_data):
    model = LinearRegression().fit(*underdetermined_data)
    with pytest.raises(InsufficientDataError):
        get_adapter(model, *underdetermined_data)


def test_ridge_adapter_routes_as_linear(fitted_sklearn_ridge):
    model, X, y = fitted_sklearn_ridge
    adapter = get_adapter(model, X, y)
    assert isinstance(adapter, SklearnLinearAdapter)
