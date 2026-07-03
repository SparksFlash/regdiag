"""Public API: RegressionDiagnostics class and the diagnose() convenience function."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from . import plots as _plots
from .adapters import get_adapter
from .exceptions import NotLinearModelError
from .stats import (
    BPResult,
    breusch_pagan_test,
    compute_linear_diagnostics,
    variance_inflation_factors,
)


class RegressionDiagnostics:
    """Computes and visualizes regression diagnostics for a fitted model.

    Works with statsmodels OLS results and any scikit-learn-style linear
    estimator (``.coef_``/``.intercept_``) in "linear" mode -- producing the
    classic R ``plot(lm)`` 4-panel figure plus VIF/Breusch-Pagan. Any other
    object exposing only ``.predict()`` falls back to "generic" mode: a
    3-panel residual analysis that never fabricates leverage/Cook's-distance
    statistics that aren't well-defined for black-box models.
    """

    def __init__(self, model, X, y, *, feature_names: Sequence[str] | None = None):
        self.model = model
        self._adapter = get_adapter(model, X, y)
        self.X = self._adapter.X
        self.y = self._adapter.y
        self.feature_names = self._resolve_feature_names(X, feature_names)
        self.mode: Literal["linear", "generic"] = (
            "linear" if self._adapter.is_linear else "generic"
        )

        self._fitted_values = self._adapter.fitted_values()
        self._residuals = self.y - self._fitted_values

        if self.mode == "linear":
            self._design = self._adapter.design_matrix()
            self._n_params = self._adapter.n_params()
            self._linear_diag = compute_linear_diagnostics(
                self._design, self._residuals, self._n_params
            )
        else:
            self._design = None
            self._n_params = None
            self._linear_diag = None

    @staticmethod
    def _resolve_feature_names(X, feature_names):
        if feature_names is not None:
            return list(feature_names)
        columns = getattr(X, "columns", None)
        if columns is not None:
            return list(columns)
        n_features = np.asarray(X).shape[1]
        return [f"x{i}" for i in range(n_features)]

    @property
    def adapter_name(self) -> str:
        return type(self._adapter).__name__

    @property
    def residuals(self) -> np.ndarray:
        return self._residuals

    @property
    def fitted_values(self) -> np.ndarray:
        return self._fitted_values

    @property
    def leverage(self):
        return self._linear_diag.leverage if self._linear_diag else None

    @property
    def cooks_distance(self):
        return self._linear_diag.cooks_distance if self._linear_diag else None

    @property
    def studentized_residuals(self):
        return self._linear_diag.studentized_residuals if self._linear_diag else None

    def _require_linear(self, what: str) -> None:
        if self.mode != "linear":
            raise NotLinearModelError(
                f"{what} requires a linear model (statsmodels OLS or an sklearn "
                f"estimator exposing .coef_/.intercept_). {type(self.model).__name__} "
                "only exposes .predict(), so leverage/Cook's-distance-based statistics "
                "are not well-defined and regdiag will not fabricate them. Use "
                "residual_histogram()/actual_vs_predicted() instead."
            )

    def breusch_pagan(self) -> BPResult:
        self._require_linear("breusch_pagan()")
        return breusch_pagan_test(self._residuals, self._design)

    def vif(self) -> dict:
        self._require_linear("vif()")
        vifs = variance_inflation_factors(self._design, has_intercept=self._adapter.has_intercept)
        return dict(zip(self.feature_names, vifs))

    def residuals_vs_fitted(self, ax=None, annotate=True, n_annotate=3):
        return _plots.residuals_vs_fitted(
            self._fitted_values, self._residuals, ax=ax, annotate=annotate, n_annotate=n_annotate
        )

    def qq_plot(self, ax=None, annotate=True, n_annotate=3):
        self._require_linear("qq_plot()")
        return _plots.qq_plot(
            self._linear_diag.standardized_residuals,
            ax=ax,
            annotate=annotate,
            n_annotate=n_annotate,
        )

    def scale_location(self, ax=None, annotate=True, n_annotate=3):
        self._require_linear("scale_location()")
        return _plots.scale_location(
            self._fitted_values,
            self._linear_diag.standardized_residuals,
            ax=ax,
            annotate=annotate,
            n_annotate=n_annotate,
        )

    def residuals_vs_leverage(self, ax=None, annotate=True, n_annotate=3):
        self._require_linear("residuals_vs_leverage()")
        return _plots.residuals_vs_leverage(
            self._linear_diag.leverage,
            self._linear_diag.standardized_residuals,
            self._n_params,
            ax=ax,
            annotate=annotate,
            n_annotate=n_annotate,
        )

    def residual_histogram(self, ax=None):
        return _plots.residual_histogram(self._residuals, ax=ax)

    def actual_vs_predicted(self, ax=None):
        return _plots.actual_vs_predicted(self.y, self._fitted_values, ax=ax)

    def plot(self, *, figsize=(10, 8), annotate=True, n_annotate=3, save: str | Path | None = None):
        if self.mode == "linear":
            fig, axes = plt.subplots(2, 2, figsize=figsize)
            self.residuals_vs_fitted(ax=axes[0, 0], annotate=annotate, n_annotate=n_annotate)
            self.qq_plot(ax=axes[0, 1], annotate=annotate, n_annotate=n_annotate)
            self.scale_location(ax=axes[1, 0], annotate=annotate, n_annotate=n_annotate)
            self.residuals_vs_leverage(ax=axes[1, 1], annotate=annotate, n_annotate=n_annotate)
            fig.suptitle(f"Regression diagnostics ({self.adapter_name})")
        else:
            fig, axes = plt.subplots(1, 3, figsize=(figsize[0] * 1.3, figsize[1] / 1.6))
            self.residuals_vs_fitted(ax=axes[0], annotate=annotate, n_annotate=n_annotate)
            self.residual_histogram(ax=axes[1])
            self.actual_vs_predicted(ax=axes[2])
            fig.suptitle(
                "Generic residual analysis - leverage/Cook's distance not "
                "statistically valid for this model type"
            )
        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=150, bbox_inches="tight")
        return fig

    def summary(self) -> str:
        lines = [
            f"regdiag summary - mode={self.mode}, adapter={self.adapter_name}",
            f"n_observations={len(self.y)}",
        ]
        if self.mode == "linear":
            lines.append(f"n_params={self._n_params}")
            bp = self.breusch_pagan()
            lines.append(
                f"Breusch-Pagan (heteroscedasticity): statistic={bp.statistic:.4f}, "
                f"p_value={bp.p_value:.4f}"
            )
            lines.append("VIF (multicollinearity):")
            for name, v in self.vif().items():
                lines.append(f"  {name}: {v:.3f}")
            top = np.argsort(self.cooks_distance)[::-1][:3]
            lines.append(
                f"Top Cook's distance observations (by index): {list(map(int, top))}"
            )
        else:
            lines.append(
                "Generic mode - leverage/Cook's-D/VIF/Breusch-Pagan are not computed "
                "for black-box models."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"<RegressionDiagnostics mode={self.mode!r} "
            f"adapter={self.adapter_name!r} n={len(self.y)}>"
        )


def diagnose(
    model,
    X,
    y,
    *,
    feature_names: Sequence[str] | None = None,
    plot: bool = True,
    figsize: tuple[float, float] = (10, 8),
    annotate: bool = True,
    n_annotate: int = 3,
    save: str | Path | None = None,
) -> RegressionDiagnostics:
    """One-liner: fit-agnostic diagnostics + panel plot. Mirrors R's ``plot(lm_model)``."""
    diagnostics = RegressionDiagnostics(model, X, y, feature_names=feature_names)
    if plot:
        diagnostics.plot(figsize=figsize, annotate=annotate, n_annotate=n_annotate, save=save)
    return diagnostics
