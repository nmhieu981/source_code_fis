"""[27] Eqs.(13),(14), p.4530: separate amplitude and HoD triangles."""
import numpy as np
from ..validation import finite_array


def defuzzify(boundaries, coefficients):
    bounds = finite_array(boundaries, "boundaries", 2)
    weights = finite_array(coefficients, "defuzzification coefficients")
    if bounds.shape[1] != 3:
        raise ValueError("boundaries must be [rules,3]")
    if weights.shape == (3,):
        weights = np.broadcast_to(weights,bounds.shape)
    if weights.shape != bounds.shape or np.any(weights < 0):
        raise ValueError("nonnegative coefficients [3] or [rules,3] required")
    sums = weights.sum(axis=1)
    if np.any(sums == 0):
        raise ValueError("zero denominator in defuzzification")
    return np.sum(weights*bounds,axis=1)/sums
