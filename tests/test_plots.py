from regdiag import diagnose


def test_plot_linear_has_four_panels(fitted_sklearn_linear, tmp_path):
    model, X, y = fitted_sklearn_linear
    d = diagnose(model, X, y, plot=False)
    out_file = tmp_path / "out.png"
    fig = d.plot(save=out_file)
    assert len(fig.axes) == 4
    assert out_file.exists()


def test_plot_generic_has_three_panels(fitted_random_forest):
    model, X, y = fitted_random_forest
    d = diagnose(model, X, y, plot=False)
    fig = d.plot()
    assert len(fig.axes) == 3


def test_individual_panel_methods_return_axes(fitted_sklearn_linear):
    model, X, y = fitted_sklearn_linear
    d = diagnose(model, X, y, plot=False)
    assert d.residuals_vs_fitted().get_title() == "Residuals vs Fitted"
    assert d.qq_plot().get_title() == "Normal Q-Q"
    assert d.scale_location().get_title() == "Scale-Location"
    assert d.residuals_vs_leverage().get_title() == "Residuals vs Leverage"


def test_generic_panel_methods_return_axes(fitted_random_forest):
    model, X, y = fitted_random_forest
    d = diagnose(model, X, y, plot=False)
    assert d.residual_histogram().get_title() == "Residual distribution"
    assert d.actual_vs_predicted().get_title() == "Actual vs Predicted"
