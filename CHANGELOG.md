# Changelog

## [0.1.2]

- Fix author email in package metadata.

## [0.1.1]

- Fix README hero image not rendering on PyPI (relative path doesn't resolve
  there; switched to an absolute GitHub raw URL).

## [0.1.0]

Initial release.

- `diagnose(model, X, y)` / `RegressionDiagnostics` public API.
- Linear mode (statsmodels OLS, sklearn linear estimators): Residuals vs Fitted,
  Normal Q-Q, Scale-Location, Residuals vs Leverage (with Cook's distance contours).
- Generic mode fallback for black-box regressors (e.g. RandomForest, XGBoost):
  Residuals vs Fitted, Residual Distribution, Actual vs Predicted — never fabricates
  leverage/Cook's-distance statistics that aren't valid outside linear models.
- Breusch-Pagan heteroscedasticity test and VIF multicollinearity check, computed
  with plain numpy/scipy (no statsmodels required at runtime).
- `statsmodels` is an optional extra (`pip install regdiag[statsmodels]`).
