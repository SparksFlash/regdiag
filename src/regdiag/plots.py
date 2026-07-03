"""Low-level matplotlib panel functions. Each takes/returns a matplotlib Axes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .stats import theoretical_normal_quantiles


def _annotate_extremes(ax, x, y, rank_by, n, labels=None):
    if n <= 0:
        return
    n = min(n, len(rank_by))
    idx = np.argsort(np.abs(rank_by))[::-1][:n]
    for i in idx:
        label = labels[i] if labels is not None else str(i)
        ax.annotate(str(label), (x[i], y[i]), fontsize=8, xytext=(3, 3), textcoords="offset points")


def residuals_vs_fitted(fitted, residuals, ax=None, annotate=True, n_annotate=3, point_labels=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(fitted, residuals, alpha=0.6, edgecolor="k", linewidth=0.3)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)

    if len(fitted) >= 5:
        order = np.argsort(fitted)
        sorted_fitted = fitted[order]
        sorted_resid = residuals[order]
        window = max(3, len(fitted) // 10)
        smoothed = np.convolve(sorted_resid, np.ones(window) / window, mode="valid")
        offset = (window - 1) // 2
        ax.plot(
            sorted_fitted[offset : offset + len(smoothed)], smoothed, color="red", linewidth=1.2
        )

    if annotate:
        _annotate_extremes(ax, fitted, residuals, residuals, n_annotate, point_labels)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Fitted")
    return ax


def qq_plot(standardized_residuals, ax=None, annotate=True, n_annotate=3, point_labels=None):
    if ax is None:
        _, ax = plt.subplots()
    n = len(standardized_residuals)
    order = np.argsort(standardized_residuals)
    sorted_resid = standardized_residuals[order]
    theoretical = theoretical_normal_quantiles(n)

    ax.scatter(theoretical, sorted_resid, alpha=0.6, edgecolor="k", linewidth=0.3)
    lo, hi = theoretical.min(), theoretical.max()
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1)

    if annotate:
        labels_sorted = None if point_labels is None else [point_labels[i] for i in order]
        _annotate_extremes(ax, theoretical, sorted_resid, sorted_resid, n_annotate, labels_sorted)
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Standardized residuals")
    ax.set_title("Normal Q-Q")
    return ax


def scale_location(
    fitted, standardized_residuals, ax=None, annotate=True, n_annotate=3, point_labels=None
):
    if ax is None:
        _, ax = plt.subplots()
    y = np.sqrt(np.abs(standardized_residuals))
    ax.scatter(fitted, y, alpha=0.6, edgecolor="k", linewidth=0.3)
    if annotate:
        _annotate_extremes(ax, fitted, y, standardized_residuals, n_annotate, point_labels)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel(r"$\sqrt{|\mathrm{Standardized\ residuals}|}$")
    ax.set_title("Scale-Location")
    return ax


def residuals_vs_leverage(
    leverage,
    standardized_residuals,
    n_params,
    ax=None,
    annotate=True,
    n_annotate=3,
    point_labels=None,
):
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(leverage, standardized_residuals, alpha=0.6, edgecolor="k", linewidth=0.3)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)

    h_max = max(float(leverage.max()) * 1.05, 1e-3)
    h_grid = np.linspace(1e-4, min(h_max, 0.999), 200)
    for cooks_threshold, style in [(0.5, ":"), (1.0, "--")]:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.sqrt(cooks_threshold * n_params * (1 - h_grid) ** 2 / h_grid)
        label = f"Cook's D={cooks_threshold}"
        ax.plot(h_grid, r, color="red", linestyle=style, linewidth=1, label=label)
        ax.plot(h_grid, -r, color="red", linestyle=style, linewidth=1)

    if annotate:
        with np.errstate(invalid="ignore", divide="ignore"):
            cooks_d = (standardized_residuals**2 / n_params) * (leverage / (1 - leverage) ** 2)
        _annotate_extremes(ax, leverage, standardized_residuals, cooks_d, n_annotate, point_labels)

    ax.set_xlabel("Leverage")
    ax.set_ylabel("Standardized residuals")
    ax.set_title("Residuals vs Leverage")
    ax.legend(fontsize=7, loc="best")
    return ax


def residual_histogram(residuals, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.hist(residuals, bins="auto", alpha=0.75, edgecolor="k", linewidth=0.3)
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Count")
    ax.set_title("Residual distribution")
    return ax


def actual_vs_predicted(actual, predicted, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(actual, predicted, alpha=0.6, edgecolor="k", linewidth=0.3)
    lo = min(actual.min(), predicted.min())
    hi = max(actual.max(), predicted.max())
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    return ax
