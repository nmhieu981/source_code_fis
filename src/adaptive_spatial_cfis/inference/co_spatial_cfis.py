"""Executable contraction of [27] Eqs.(12)-(18), with firing supplied as evidence."""
from ..validation import finite_array
from .interpolation import interpolate
from .defuzzification import defuzzify
from .dependency import combine_channels


def infer_from_firing(current, firing, beta, real_boundaries, hod_boundaries, h, h_prime, gamma):
    """Numerical inference kernel, not an end-to-end trained model or forecast API."""
    firing = finite_array(firing, "firing", 2)
    if firing.shape[1] != len(real_boundaries) or len(real_boundaries) != len(hod_boundaries):
        raise ValueError("one firing column per rule is required")
    w = interpolate(firing,beta)
    da,dh = defuzzify(real_boundaries,h),defuzzify(hod_boundaries,h_prime)
    return {"interpolation":w,"def_amplitude":da,"def_hod":dh,
            **combine_channels(current,w,da,dh,gamma)}
