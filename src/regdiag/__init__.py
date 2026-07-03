from .core import RegressionDiagnostics, diagnose
from .exceptions import (
    InsufficientDataError,
    NotLinearModelError,
    RegDiagError,
    SingularDesignMatrixError,
    ZeroResidualVarianceError,
)

__version__ = "0.1.0"

__all__ = [
    "RegressionDiagnostics",
    "diagnose",
    "RegDiagError",
    "NotLinearModelError",
    "SingularDesignMatrixError",
    "InsufficientDataError",
    "ZeroResidualVarianceError",
    "__version__",
]
