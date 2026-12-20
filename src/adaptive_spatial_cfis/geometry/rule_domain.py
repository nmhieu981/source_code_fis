from dataclasses import dataclass
from collections import Counter
import numpy as np
from .halfspaces import plane_from_points, contains
from ..validation import finite_array
from ..exceptions import UnresolvedSpecificationError


@dataclass(frozen=True)
class RuleDomain:
    vertices: np.ndarray
    faces: tuple[tuple[int, ...], ...]
    planes: np.ndarray
    bounds: np.ndarray
    evidence: str
    orientation: str = "outward_unit_normal: n.x+d <= tolerance"


def convex_polyhedron(vertices, faces, *, interior, evidence):
    """Explicit convex closed polyhedron; no inferred rule shape or convexification."""
    v = finite_array(vertices, "vertices", 2).copy()
    interior = finite_array(interior, "interior", 1)
    if v.shape[1] != 3 or len(v) < 4 or interior.shape != (3,) or not evidence:
        raise ValueError("at least four 3D vertices, interior and evidence required")
    if np.linalg.matrix_rank(v - v[0]) < 3:
        raise ValueError("degenerate zero-volume domain")
    faces = tuple(tuple(f) for f in faces)
    edges = Counter()
    planes = []
    for face in faces:
        if len(set(face)) != len(face) or len(face) < 3 or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(v) for i in face):
            raise ValueError("invalid face vertex indices")
        plane = plane_from_points(*v[list(face[:3])], interior)
        if not np.all(np.abs(v[list(face)] @ plane[:3] + plane[3]) <= 1e-10):
            raise ValueError("nonplanar face")
        if not contains(np.array([plane]), v).all():
            raise ValueError("domain is nonconvex or face does not support all vertices")
        planes.append(plane)
        for a, b in zip(face, face[1:] + face[:1]):
            edges[tuple(sorted((a, b)))] += 1
    if not edges or any(count != 2 for count in edges.values()):
        raise ValueError("faces must form a closed manifold; each edge belongs to two faces")
    if set(i for f in faces for i in f) != set(range(len(v))):
        raise ValueError("unused vertices")
    planes = np.array(planes)
    bounds = np.column_stack([v.min(axis=0), v.max(axis=0)])
    for array in (v, planes, bounds):
        array.setflags(write=False)
    return RuleDomain(v, faces, planes, bounds, evidence)


def box_domain(lower, upper):
    """Analytic fixture only; never substitute this for a paper rule domain."""
    lower, upper = finite_array(lower), finite_array(upper)
    if lower.shape != (3,) or upper.shape != (3,) or np.any(upper <= lower):
        raise ValueError("box bounds require upper > lower in each dimension")
    v = np.array([[lower[0],lower[1],lower[2]], [upper[0],lower[1],lower[2]],
                  [upper[0],upper[1],lower[2]], [lower[0],upper[1],lower[2]],
                  [lower[0],lower[1],upper[2]], [upper[0],lower[1],upper[2]],
                  [upper[0],upper[1],upper[2]], [lower[0],upper[1],upper[2]]])
    return convex_polyhedron(v, [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],
                             interior=(lower+upper)/2, evidence="analytic box fixture, not paper rule")


def reference27_domain(rule):
    """[27] p.4544: base A,A',C',B,C and apex B'; x=phase,y=amplitude.

    Coordinate list and base connectivity explicit in Appendix B. Mathematical
    halfspaces correct A06. This does not establish Adaptive Gaussian-axis mapping.
    """
    a,b,c,ap,bp,cp = rule.parameters
    if not (0 < a < b < c and 0 < ap < bp < cp):
        raise ValueError("reference27 domain requires positive ordered boundaries")
    v = np.array([[0,a,0],[ap,0,0],[cp,0,0],[bp,b,0],[0,c,0],[bp,b,1.]])
    return convex_polyhedron(v, [(0,1,2,3,4),(0,1,5),(1,2,5),(2,3,5),(3,4,5),(4,0,5)],
                             interior=v.mean(axis=0), evidence="[27] Appendix B p.4544; explicit base and apex; A06 corrected halfspaces")


def adaptive_rule_domain(rule):
    raise UnresolvedSpecificationError("Adaptive rule to Gaussian-axis domain mapping", ["A11", "A12", "B03"])
