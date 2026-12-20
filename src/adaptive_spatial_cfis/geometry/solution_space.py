import numpy as np
from ..validation import finite_array, same_shape


def solution_space(amplitude_membership, hod_membership):
    """Adaptive Eq.(3): [3,2] bounds of Omega, NOT a rule domain."""
    a = finite_array(amplitude_membership, "amplitude membership", 2)
    h = finite_array(hod_membership, "HoD membership", 2)
    same_shape(a, h)
    if any(np.any((x < 0) | (x > 1)) for x in (a, h)):
        raise ValueError("memberships must be in [0,1]")
    return np.array([[a.min(), a.max()], [h.min(), h.max()], [0., 1.]])
