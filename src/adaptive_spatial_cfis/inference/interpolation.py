"""[27] Eq.(12), p.4530; Appendix B p.4545 confirms the R+1 bias."""
import numpy as np
from ..validation import finite_array


def interpolate(firing, beta):
    w = finite_array(firing, "firing", 2)
    beta = finite_array(beta, "beta")
    if np.any((w < 0) | (w > 1)) or np.any((beta < 0) | (beta > 1)):
        raise ValueError("firing and beta must be in [0,1]")
    if beta.shape == (w.shape[1]+1,):
        beta = np.broadcast_to(beta, (len(w),len(beta)))
    if beta.shape != (len(w),w.shape[1]+1):
        raise ValueError("beta must be [R+1] or [pixels,R+1]")
    denominator = beta.sum(axis=1)
    if np.any(denominator == 0):
        raise ValueError("zero sum of rule coefficients")
    return (np.sum(beta[:,:-1]*w,axis=1)+beta[:,-1])/denominator
