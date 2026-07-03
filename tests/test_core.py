import pytest

from regdiag import RegressionDiagnostics, diagnose
from regdiag.exceptions import NotLinearModelError


def test_diagnose_linear_sklearn(fitted_sklearn_linear):
    model, X, y = fitted_sklearn_linear
    d = diagnose(model, X, y, plot=False)
    assert d.mode == "linear"
    assert d.leverage is not None
    assert d.cooks_distance is not None
    assert d.residuals.shape == (len(y),)
    bp = d.breusch_pagan()
    assert bp.p_value >= 0
    vifs = d.vif()
    assert set(vifs.keys()) == set(d.feature_names)


def test_diagnose_statsmodels(fitted_statsmodels_ols):
    model, X, y = fitted_statsmodels_ols
    d = diagnose(model, X, y, plot=False)
    assert d.mode == "linear"
    assert d.adapter_name == "StatsmodelsOLSAdapter"


def test_diagnose_generic_raises_on_linear_only(fitted_random_forest):
    model, X, y = fitted_random_forest
    d = diagnose(model, X, y, plot=False)
    assert d.mode == "generic"
    assert d.leverage is None
    with pytest.raises(NotLinearModelError):
        d.vif()
    with pytest.raises(NotLinearModelError):
        d.breusch_pagan()
    with pytest.raises(NotLinearModelError):
        d.qq_plot()
    with pytest.raises(NotLinearModelError):
        d.residuals_vs_leverage()


def test_feature_names_from_dataframe(fitted_sklearn_linear):
    pd = pytest.importorskip("pandas")
    from sklearn.linear_model import LinearRegression

    model, X, y = fitted_sklearn_linear
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
    model2 = LinearRegression().fit(df, y)
    d = RegressionDiagnostics(model2, df, y)
    assert d.feature_names == list(df.columns)


def test_summary_returns_string(fitted_sklearn_linear):
    model, X, y = fitted_sklearn_linear
    d = diagnose(model, X, y, plot=False)
    s = d.summary()
    assert isinstance(s, str)
    assert "Breusch-Pagan" in s


def test_repr(fitted_sklearn_linear):
    model, X, y = fitted_sklearn_linear
    d = diagnose(model, X, y, plot=False)
    assert "RegressionDiagnostics" in repr(d)
