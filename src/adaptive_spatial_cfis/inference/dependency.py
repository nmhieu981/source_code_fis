"""[27] Eqs.(15)-(18), p.4530; W_i is shared across the sum over j."""
import numpy as np
from ..validation import finite_array, same_shape


def combine_channels(current, interpolation, def_amplitude, def_hod, gamma):
    x = finite_array(current, "current", 1)
    w = finite_array(interpolation, "interpolation", 1)
    da = finite_array(def_amplitude, "amplitude defuzzification", 1)
    dh = finite_array(def_hod, "HoD defuzzification", 1)
    same_shape(x,w)
    same_shape(da,dh)
    gamma = float(gamma)
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0,1]")
    real = w * da.mean()
    difference = w * dh.mean()
    phase_prediction = x*(1+difference)
    return {"real":real,"difference":difference,"phase_prediction":phase_prediction,
            "combined":gamma*real+(1-gamma)*phase_prediction}
