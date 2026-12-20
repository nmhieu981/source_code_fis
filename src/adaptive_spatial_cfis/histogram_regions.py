"""Preserve explicit labels; automatic paper histogram policy remains unknown (A05)."""
import numpy as np
from .exceptions import UnresolvedSpecificationError


def coordinates_by_region(labels):
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.size == 0 or labels.dtype.kind not in "iu" or (labels < 0).any():
        raise ValueError("labels must be a nonempty 2D nonnegative integer matrix")
    return {int(label): np.argwhere(labels == label) for label in np.unique(labels)}


def generate_histogram_regions(features):
    raise UnresolvedSpecificationError("automatic histogram regions", ["A05"])
