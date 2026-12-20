"""Adaptive Eq. (2), p.39338. Two real channels do not define a complex phase."""
import numpy as np
from .validation import finite_array, positive_scalar
from .exceptions import UnresolvedSpecificationError


def gaussian(x, m, sigma):
    x = finite_array(x, "x")
    m = float(m)
    if not np.isfinite(m):
        raise ValueError("m must be finite")
    sigma = positive_scalar(sigma, "sigma")
    with np.errstate(over="ignore"):
        return np.exp(-0.5 * ((x - m) / sigma) ** 2)


def complex_membership(amplitude_membership, hod_membership):
    raise UnresolvedSpecificationError("complex phase mapping", ["A03"])
