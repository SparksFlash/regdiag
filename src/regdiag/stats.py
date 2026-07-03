"""Pure numpy/scipy statistical computations for regression diagnostics.

statsmodels is never imported here — every formula is hand-rolled so the
core package has no runtime dependency on it. The test suite cross-checks
these implementations against statsmodels' own (dev-only) to validate
correctness.
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats

from .exceptions import ZeroResidualVarianceError

BPResult = namedtuple("BPResult", ["statistic", "p_value"])


def hat_diagonal(design_matrix: np.ndarray) -> np.ndarray:
    """Diagonal of the hat matrix H = X(X'X)^-1 X', via QR (never forms the full n x n matrix)."""
    q, _ = np.linalg.qr(design_matrix)
    return np.sum(q**2, axis=1)


@dataclass
class LinearDiagnostics:
    leverage: np.ndarray
    standardized_residuals: np.ndarray
    studentized_residuals: np.ndarray
    cooks_distance: np.ndarray
    mse: float


def compute_linear_diagnostics(
    design_matrix: np.ndarray, residuals: np.ndarray, n_params: int
) -> LinearDiagnostics:
    """Compute leverage, (internally) standardized residuals, (externally) studentized
    residuals, and Cook's distance for a linear (OLS-style) model.
    """
    n = design_matrix.shape[0]
    dof = n - n_params
    ss_res = float(np.sum(residuals**2))
    mse = ss_res / dof
    if mse < 1e-12:
        raise ZeroResidualVarianceError(
            "Residual variance is numerically zero (a perfect/degenerate fit); "
            "leverage-based diagnostics are undefined."
        )

    h = hat_diagonal(design_matrix)
    h_clipped = np.clip(h, 0.0, 1 - 1e-12)

    standardized = residuals / np.sqrt(mse * (1 - h_clipped))

    with np.errstate(invalid="ignore", divide="ignore"):
        studentized = standardized * np.sqrt(
            (dof - 1) / np.clip(dof - standardized**2, 1e-12, None)
        )

    cooks_d = (residuals**2 / (n_params * mse)) * (h_clipped / (1 - h_clipped) ** 2)

    return LinearDiagnostics(
        leverage=h,
        standardized_residuals=standardized,
        studentized_residuals=studentized,
        cooks_distance=cooks_d,
        mse=mse,
    )


def variance_inflation_factors(
    design_matrix: np.ndarray, has_intercept: bool = True
) -> np.ndarray:
    """VIF for each non-intercept column, computed via auxiliary OLS regressions
    (np.linalg.lstsq) rather than statsmodels — VIF_j = 1 / (1 - R_j^2).
    """
    start = 1 if has_intercept else 0
    predictors = design_matrix[:, start:]
    n_predictors = predictors.shape[1]
    vifs = np.empty(n_predictors)
    for j in range(n_predictors):
        target = predictors[:, j]
        other_idx = [k for k in range(n_predictors) if k != j]
        aux = predictors[:, other_idx]
        aux = np.hstack([np.ones((aux.shape[0], 1)), aux])
        coef, _, _, _ = np.linalg.lstsq(aux, target, rcond=None)
        pred = aux @ coef
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - target.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        vifs[j] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return vifs


def breusch_pagan_test(residuals: np.ndarray, design_matrix: np.ndarray) -> BPResult:
    """Breusch-Pagan test for heteroscedasticity via an auxiliary OLS regression of
    squared residuals on the design matrix — LM = n * R^2, chi-square distributed.
    """
    n, p = design_matrix.shape
    e2 = residuals**2
    coef, _, _, _ = np.linalg.lstsq(design_matrix, e2, rcond=None)
    pred = design_matrix @ coef
    ss_res = np.sum((e2 - pred) ** 2)
    ss_tot = np.sum((e2 - e2.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    lm_stat = n * r2
    df = max(p - 1, 1)
    p_value = scipy_stats.chi2.sf(lm_stat, df)
    return BPResult(statistic=lm_stat, p_value=p_value)


def theoretical_normal_quantiles(n: int) -> np.ndarray:
    """Blom's plotting positions for a normal Q-Q plot."""
    positions = (np.arange(1, n + 1) - 3 / 8) / (n + 1 / 4)
    return scipy_stats.norm.ppf(positions)
