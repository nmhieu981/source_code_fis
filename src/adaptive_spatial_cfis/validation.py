"""Technical contracts, not extra transformations of paper inputs."""
import numpy as np


def finite_array(value, name="array", ndim=None, allow_empty=False):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "biuf":
        raise ValueError(f"{name}: expected real numeric data")
    result = np.asarray(value, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim} dimensions, got {result.shape}")
    if not allow_empty and result.size == 0:
        raise ValueError(f"{name}: empty input")
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: NaN/Inf are not permitted")
    return result


def same_shape(*arrays):
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("array shapes must match exactly; broadcasting is not permitted")


def positive_scalar(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0")
    return value
