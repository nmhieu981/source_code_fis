"""Adaptive p.39339 search; Eqs.(4)-(7) weighted subset kernels."""
import numpy as np
from .validation import finite_array, same_shape
from .exceptions import UnresolvedSpecificationError


def ternary_search(sorted_values, key):
    """Deterministic matching index or -1. Duplicates need not return first index.

    Normalize midFirst/midSecond aliases to midLeft/midRight; integer division.
    This is key lookup, NOT a method for selecting a rule's center key.
    """
    x = finite_array(sorted_values, "sorted_values", 1, allow_empty=True)
    if not np.isfinite(key) or np.any(np.diff(x) < 0):
        raise ValueError("finite key and sorted ascending array required")
    start, end = 0, len(x) - 1
    while start <= end:
        left, right = (2 * start + end) // 3, (start + 2 * end) // 3
        if x[left] == key:
            return left
        if x[right] == key:
            return right
        if key < x[left]:
            end = left - 1
        elif key > x[right]:
            start = right + 1
        else:
            start, end = left + 1, right - 1
    return -1


def weighted_subset_mean(values, weights, threshold, *, side):
    """Eqs.(4)-(7). Representation and threshold (b or b') supplied by caller."""
    values = finite_array(values, "values", 1)
    weights = finite_array(weights, "weights", 1)
    same_shape(values, weights)
    if not np.isfinite(threshold) or np.any((weights < 0) | (weights > 1)):
        raise ValueError("finite threshold and memberships in [0,1] required")
    if side not in ("left", "right"):
        raise ValueError("side must be left (<=) or right (>=)")
    mask = values <= threshold if side == "left" else values >= threshold
    denominator = weights[mask].sum()
    if not mask.any() or denominator <= 0:
        raise ValueError("weighted subset is empty or has zero total membership")
    return float(np.dot(values[mask], weights[mask]) / denominator)


def explicit_boundaries(amplitude, hod, weights, *, amplitude_threshold, hod_threshold):
    """Return a,c,a',c'; explicit thresholds avoid silently repairing b/b' notation."""
    same_shape(np.asarray(amplitude), np.asarray(hod), np.asarray(weights))
    return tuple(weighted_subset_mean(v, weights, t, side=s) for v, t, s in
                 ((amplitude, amplitude_threshold, "left"), (amplitude, amplitude_threshold, "right"),
                  (hod, hod_threshold, "left"), (hod, hod_threshold, "right")))


def generate_rules(features):
    raise UnresolvedSpecificationError("Adaptive histogram rule generator", ["A04", "A05", "A12", "B02"])


def reference27_scaled_boundaries(amplitude, hod, weights, centers, alpha, *, hod_threshold):
    """[27] Eqs.(6)-(11), explicit centers/alpha and unresolved HoD threshold.

    Returns (a,b,c,a_prime,b_prime,c_prime), never sorts or clips.
    """
    centers = finite_array(centers, "centers", 1)
    alpha = finite_array(alpha, "alpha", 1)
    if centers.shape != (2,) or alpha.shape != (6,):
        raise ValueError("centers [real,HoD] and six alpha values required")
    b,bp = alpha[1]*centers[0],alpha[4]*centers[1]
    a,c,ap,cp = explicit_boundaries(amplitude,hod,weights,amplitude_threshold=b,hod_threshold=hod_threshold)
    return (alpha[0]*a,b,alpha[2]*c,alpha[3]*ap,bp,alpha[5]*cp)


def rules_from_explicit_regions(amplitude, hod, labels, memberships, center_keys, *,
                                source_image, coordinate_evidence, hod_threshold_policy):
    """Adaptive Eqs.(4)-(7), pp.39338-39339 with externally established inputs.

    No weighted-median keys, Gaussian-product U, fixed bins, boundary widening
    or automatic axis mapping. Keys must occur in their supplied coordinate
    arrays for the printed ternary lookup. The general label/U/key policy
    remains A04/A05; caller provenance is retained, not certified by this API.
    """
    from .histogram_regions import coordinates_by_region
    from .types import SpatialRule, Evidence
    x,h,u = [finite_array(v,n,2) for v,n in
             ((amplitude,'amplitude coordinates'),(hod,'HoD coordinates'),(memberships,'U'))]
    same_shape(x,h,u,np.asarray(labels))
    if np.any((u < 0)|(u > 1)) or not source_image or not coordinate_evidence:
        raise ValueError('U in [0,1], source image and coordinate evidence required')
    if hod_threshold_policy not in ('literal_b','separate_b_prime'):
        raise ValueError('explicit literal_b/separate_b_prime policy required (B02)')
    regions = coordinates_by_region(labels)
    if set(center_keys) != set(regions):
        raise ValueError('one externally supplied center-key pair per region required')
    rules = []
    for region, coordinates in regions.items():
        rows,cols = coordinates.T
        values,changes,weights = x[rows,cols],h[rows,cols],u[rows,cols]
        keys = finite_array(center_keys[region],'center keys',1)
        if keys.shape != (2,):
            raise ValueError('center keys must be (b,b_prime)')
        b,bp = keys
        if ternary_search(np.sort(values),b) < 0 or ternary_search(np.sort(changes),bp) < 0:
            raise ValueError('supplied key not found by ternary search; refusing invented center')
        threshold = b if hod_threshold_policy == 'literal_b' else bp
        a,c,ap,cp = explicit_boundaries(values,changes,weights,amplitude_threshold=b,hod_threshold=threshold)
        if not (a < b < c and ap < bp < cp):
            raise UnresolvedSpecificationError('degenerate or conflicting generated rule; no minimum-width expansion', ['A12','B02'])
        rules.append(SpatialRule(a,b,c,ap,bp,cp,f'{source_image}:region:{region}',source_image,
            (region,),tuple(tuple(map(int,p)) for p in coordinates),
            Evidence('conflicting','Adaptive Eqs.(4)-(7); A04/A05/B02',
                     f'{coordinate_evidence}; explicit labels/U/keys; HoD threshold={hod_threshold_policy}')))
    return tuple(rules)
