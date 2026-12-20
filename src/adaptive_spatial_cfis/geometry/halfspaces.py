"""Eqs.(14)-(17), A06: corrected reference geometry, not literal paper parity."""
import numpy as np
from ..validation import finite_array


def plane_from_points(a, b, c, interior):
    points = finite_array([a, b, c, interior], "plane points", 2)
    if points.shape != (4, 3):
        raise ValueError("3D points required")
    a, b, c, interior = points
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n)
    if length == 0:
        raise ValueError("collinear face points")
    n = n / length
    d = -np.dot(n, a)
    position = np.dot(n, interior) + d
    if abs(position) <= 1e-14:
        raise ValueError("interior point must be strictly inside, not on face")
    if position > 0:
        n, d = -n, -d
    return np.r_[n, d]


def contains(planes, points, tolerance=1e-10):
    """Outward unit normals; tolerance has the same units as coordinates."""
    planes = finite_array(planes, "planes", 2)
    points = finite_array(points, "points", 2, allow_empty=True)
    if planes.shape[1] != 4 or points.shape[1] != 3:
        raise ValueError("expected planes [F,4] and points [N,3]")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if not np.allclose(np.linalg.norm(planes[:, :3], axis=1), 1., atol=1e-12, rtol=1e-12):
        raise ValueError("unit normals required")
    return np.all(points @ planes[:, :3].T + planes[:, 3] <= tolerance, axis=1)


def contains_scalar(planes, point, tolerance=1e-10):
    """Independent readable reference membership loop."""
    x, y, z = map(float, point)
    return all(a*x + b*y + c*z + d <= tolerance for a, b, c, d in planes)


def literal_inward_diagnostic(outward_planes, points):
    """Eq.(17) using inward normals, deliberately omitting d. Audit only."""
    return np.all(np.asarray(points) @ (-np.asarray(outward_planes)[:, :3]).T >= 0, axis=1)
