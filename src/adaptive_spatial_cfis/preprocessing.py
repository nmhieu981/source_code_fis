"""Adaptive Eqs. (1),(20), example Step 1.3. No implicit HoD policy."""
from .validation import finite_array, same_shape
from .types import ImageFeatures
from .membership import gaussian
import numpy as np

RGB_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def rgb_to_gray(rgb):
    """Eq. (20), p.39340; float output, no unspecified integer rounding."""
    rgb = finite_array(rgb, "RGB", 3)
    if rgb.shape[-1] != 3 or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError("expected H x W x 3 RGB with range [0,255]")
    return rgb @ RGB_WEIGHTS


def normalize_amplitude(gray):
    """Example p.39341: divide by 255, without clipping."""
    gray = finite_array(gray, "gray")
    if np.any((gray < 0) | (gray > 255)):
        raise ValueError("amplitude must be in [0,255]")
    return gray / 255.0


def hod_signed(previous, current):
    """Literal Eq. (1); cast BEFORE subtraction (A01)."""
    previous = finite_array(previous, "previous", 2)
    current = finite_array(current, "current", 2)
    same_shape(previous, current)
    return current - previous


def hod_absolute(previous, current):
    """Table interpretation for audit A01; not the signed printed equation."""
    return np.abs(hod_signed(previous, current))


def make_features(pair, parameters, *, hod_policy, hod_scale_policy):
    """Independent feature kernel; policies are mandatory explicit arguments."""
    if pair.scale != 255:
        raise ValueError("example feature kernel requires scale=255")
    policies = {"signed": hod_signed, "absolute": hod_absolute}
    if hod_policy not in policies or hod_scale_policy != "divide_255":
        raise ValueError("explicit signed/absolute and divide_255 policies required")
    amplitude = normalize_amplitude(pair.current_gray)
    hod = policies[hod_policy](pair.previous_gray, pair.current_gray) / 255
    return ImageFeatures(amplitude, hod, gaussian(amplitude, parameters.m_i, parameters.sigma_i),
                         gaussian(hod, parameters.m_hod, parameters.sigma_hod),
                         pair.current_timestamp, pair.current_id, hod_policy)
