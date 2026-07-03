"""Model-type detection and dispatch.

Detection is entirely duck-typed (module-name prefixes, attribute checks) so
that neither statsmodels nor scikit-learn needs to be imported here just to
route a model to the right adapter -- statsmodels stays a fully optional
dependency at runtime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .exceptions import InsufficientDataError, NotLinearModelError, SingularDesignMatrixError


def _validate_design(design: np.ndarray) -> None:
    n, p = design.shape
    if n <= p:
        raise InsufficientDataError(
            "Need more observations than parameters to compute leverage/Cook's "
            f"distance (got n={n} observations, p={p} parameters including intercept)."
        )
    rank = np.linalg.matrix_rank(design)
    if rank < p:
        raise SingularDesignMatrixError(
            f"Design matrix is rank-deficient (rank={rank}, expected {p} columns). "
            "This usually means two or more predictor columns are perfectly "
            "collinear (e.g. a dummy-variable trap). Drop a redundant column."
        )


def _has_constant_column(design: np.ndarray) -> bool:
    return bool(np.any(np.ptp(design, axis=0) < 1e-12))


class BaseAdapter(ABC):
    is_linear: bool = False
    has_intercept: bool = False

    def __init__(self, model, X, y):
        self.model = model
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float).ravel()

    @abstractmethod
    def fitted_values(self) -> np.ndarray: ...

    def n_params(self) -> int:
        raise NotLinearModelError(
            f"{type(self).__name__} does not expose a design matrix / parameter "
            "count (the underlying model is not a recognized linear estimator)."
        )

    def design_matrix(self):
        return None


class StatsmodelsOLSAdapter(BaseAdapter):
    """Adapter for statsmodels RegressionResultsWrapper objects (OLS only in v1)."""

    is_linear = True

    def __init__(self, model, X, y):
        super().__init__(model, X, y)
        model_class_name = type(model.model).__name__
        if model_class_name != "OLS":
            raise NotImplementedError(
                f"regdiag v1 only supports statsmodels OLS results; got "
                f"{model_class_name}. WLS/GLS support is not yet implemented."
            )
        self._design = np.asarray(model.model.exog, dtype=float)
        _validate_design(self._design)
        self.has_intercept = _has_constant_column(self._design)

    def fitted_values(self) -> np.ndarray:
        return np.asarray(self.model.fittedvalues, dtype=float)

    def n_params(self) -> int:
        return self._design.shape[1]

    def design_matrix(self) -> np.ndarray:
        return self._design


class SklearnLinearAdapter(BaseAdapter):
    """Adapter for any sklearn-style estimator exposing .coef_/.intercept_/.predict()."""

    is_linear = True

    def __init__(self, model, X, y):
        super().__init__(model, X, y)
        self.has_intercept = bool(getattr(model, "fit_intercept", True))
        if self.has_intercept:
            ones = np.ones((self.X.shape[0], 1))
            self._design = np.hstack([ones, self.X])
        else:
            self._design = self.X
        _validate_design(self._design)

    def fitted_values(self) -> np.ndarray:
        return np.asarray(self.model.predict(self.X), dtype=float).ravel()

    def n_params(self) -> int:
        return self._design.shape[1]

    def design_matrix(self) -> np.ndarray:
        return self._design


class GenericPredictAdapter(BaseAdapter):
    """Fallback adapter for any black-box regressor exposing only .predict()."""

    is_linear = False

    def fitted_values(self) -> np.ndarray:
        return np.asarray(self.model.predict(self.X), dtype=float).ravel()


def get_adapter(model, X, y) -> BaseAdapter:
    module_root = type(model).__module__.split(".")[0]

    if module_root == "statsmodels" or (hasattr(model, "resid") and hasattr(model, "model")):
        return StatsmodelsOLSAdapter(model, X, y)

    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        return SklearnLinearAdapter(model, X, y)

    if hasattr(model, "predict") and callable(model.predict):
        return GenericPredictAdapter(model, X, y)

    raise TypeError(
        f"{type(model)!r} exposes neither a statsmodels results API, "
        "sklearn-style .coef_/.intercept_, nor .predict() -- cannot diagnose."
    )
