class RegDiagError(Exception):
    """Base exception for all regdiag errors."""


class NotLinearModelError(RegDiagError):
    """Raised when a linear-only statistic/plot is requested for a generic (black-box) model."""


class SingularDesignMatrixError(RegDiagError):
    """Raised when the design matrix is rank-deficient (collinear columns)."""


class InsufficientDataError(RegDiagError):
    """Raised when there are not enough observations relative to parameters (n <= p)."""


class ZeroResidualVarianceError(RegDiagError):
    """Raised when residuals have numerically zero variance (a degenerate perfect fit)."""
