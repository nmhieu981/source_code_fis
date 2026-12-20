"""Point counts against F03 ABCD domains; explicit A06 unit-plane tolerance.

Counts are observations, not voxel counts, support accumulated during training,
or a volume estimate. Repeated coordinates represent different pixels.

Two named counting policies:
- base_projection (default since 2026-11-09, user request): a pixel has only
  (HoD, amplitude); it belongs to a rule domain iff the vertical line through it
  meets the closed 3D domain, i.e. its point lies in the domain's projection on
  the z=0 plane. No z is invented for the pixel.
- height_slice: every pixel is placed at one user-chosen z and tested in 3D.
"""
import numpy as np
from scipy.spatial import ConvexHull
from .validation import finite_array


def classify_points(shape, points, *, tolerance=1e-10, chunk_size=32768):
    """A06: inside iff all n.x+d<=tol; strict iff all n.x+d < -tol.

    Return -1 outside, 0 boundary band, 1 strictly inside. The boundary band
    is defined by outward UNIT planes, in the coordinate units of the domain.
    """
    points = finite_array(points,'points',2,allow_empty=True)
    planes = finite_array(shape.planes,'planes',2)
    if points.shape[1] != 3 or planes.shape[1] != 4:
        raise ValueError('points [N,3] and planes [F,4] required')
    if not np.isfinite(tolerance) or tolerance < 0 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('nonnegative finite tolerance and positive chunk_size required')
    if not np.allclose(np.linalg.norm(planes[:,:3],axis=1),1,atol=1e-12,rtol=1e-12):
        raise ValueError('unit planes required')
    result = np.empty(len(points),dtype=np.int8)
    for start in range(0,len(points),chunk_size):
        residual = points[start:start+chunk_size]@planes[:,:3].T+planes[:,3]
        maximum = residual.max(axis=1)
        result[start:start+len(maximum)] = np.where(maximum > tolerance,-1,np.where(maximum < -tolerance,1,0))
    return result


def classify_projection(shape, xy, *, tolerance=1e-10, chunk_size=32768):
    """base_projection policy: vertical-line test against the closed domain.

    The vertical line through (x,y) meets a closed convex polyhedron iff (x,y)
    lies in the convex hull of its vertices with z dropped. For ABCD rules
    (a<=b<=c<=d, a'<=b'<=c'<=d') that hull is the base rectangle [a',d']x[a,d],
    so label>=0 coincides with min(mu_amplitude,mu_HoD)>0 except on the base edge.
    xy=[N,2] in domain coordinates (x=HoD, y=amplitude). Return -1 outside,
    0 within tolerance of the projected edge, 1 strictly inside; tolerance is in
    the same units, measured with unit edge normals (A06 convention).
    """
    xy = finite_array(xy,'xy',2,allow_empty=True)
    vertices = finite_array(shape.vertices,'vertices',2)
    if xy.shape[1] != 2 or vertices.shape[1] != 3:
        raise ValueError('xy [N,2] and 3D vertices required')
    if not np.isfinite(tolerance) or tolerance < 0 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('nonnegative finite tolerance and positive chunk_size required')
    hull = ConvexHull(vertices[:,:2])  # Positive area for any nonzero-volume domain.
    edges = hull.equations
    norms = np.linalg.norm(edges[:,:2],axis=1)
    if not np.allclose(norms,1,atol=1e-12,rtol=1e-12):
        raise ValueError('unit edge normals required')
    result = np.empty(len(xy),dtype=np.int8)
    for start in range(0,len(xy),chunk_size):
        residual = xy[start:start+chunk_size]@edges[:,:2].T+edges[:,2]
        maximum = residual.max(axis=1)
        result[start:start+len(maximum)] = np.where(maximum > tolerance,-1,np.where(maximum < -tolerance,1,0))
    return result


def count_points(labels):
    """Disjoint counts of classify_points labels; no deduplication of pixels."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels,[-1,0,1]).all():
        raise ValueError('classification labels must be a vector in {-1,0,1}')
    return dict(total=len(labels),inside_including_boundary=int(np.count_nonzero(labels>=0)),
                strictly_inside=int(np.count_nonzero(labels==1)),boundary=int(np.count_nonzero(labels==0)),
                outside=int(np.count_nonzero(labels==-1)))
