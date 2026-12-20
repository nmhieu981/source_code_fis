"""Adaptive Eqs.(12)-(13),(18)-(19), p.39339-39340: checked shared grid.

The reference volume is explicit because printed S*h conflicts with the
pyramid geometry. Halving theta is a documented numerical search strategy,
not a claim that the paper specifies this search algorithm.
"""
from dataclasses import dataclass
import math
import numpy as np
from .voxel import VoxelGrid
from .overlap import voxel_overlap
from ..validation import finite_array, positive_scalar


class VolumeAccuracyError(RuntimeError):
    def __init__(self, reason, history):
        self.history = history
        super().__init__(reason)


def polyhedron_volume(domain):
    """Readable tetrahedral volume of the explicit convex closed domain.

    Mathematical reference for Eq.(13); for [27]'s pyramid this is S*h/3,
    not the printed Adaptive S*h. Retains that conflict (A11).
    """
    center = domain.vertices.mean(axis=0)
    pieces = []
    for face in domain.faces:
        a = domain.vertices[face[0]]-center
        for j in range(1,len(face)-1):
            b,c = domain.vertices[list(face[j:j+2])]-center
            pieces.append(abs(float(np.dot(a,np.cross(b,c))))/6)
    return math.fsum(pieces)


@dataclass(frozen=True)
class CertifiedOverlap:
    overlap: object
    grid: VoxelGrid
    history: tuple
    reference_volume_evidence: str
    epsilon: float


def certified_overlap(p, q, omega, *, reference_volumes, reference_volume_evidence,
                      initial_theta, epsilon, max_refinements, max_voxels, chunk_size):
    """Return ONLY when BOTH volumes meet abs(1-Vactual/Vtheta)<=epsilon.

    All estimates share the same caller-supplied Omega and grid. Refuse an
    Omega that truncates either domain. Do not enlarge/swap Gaussian axes.
    Budget exhaustion returns an error with a trace, never an uncertified
    overlap. Source requires epsilon<5%; tolerances are supplied explicitly.
    """
    actual = finite_array(reference_volumes, 'reference volumes', 1)
    if actual.shape != (2,) or np.any(actual <= 0) or not reference_volume_evidence:
        raise ValueError('two positive reference volumes and their evidence required')
    if not np.isfinite(epsilon) or not 0 < epsilon < .05:
        raise ValueError('Adaptive Eq.(13) requires 0 < epsilon < .05')
    if type(max_refinements) is not int or max_refinements < 0 or type(max_voxels) is not int or max_voxels < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('explicit valid refinement and voxel budgets required')
    initial_theta = positive_scalar(initial_theta,'initial_theta')
    history = []
    for attempt in range(max_refinements+1):
        theta = initial_theta/(2**attempt)
        grid = VoxelGrid.from_bounds(omega,theta)
        if grid.size > max_voxels:
            raise VolumeAccuracyError('voxel budget exhausted before Eq.(13) was satisfied', history)
        result = voxel_overlap(p,q,grid,max_voxels_per_chunk=chunk_size)
        estimates = (result.volume_p,result.volume_q)
        errors = [abs(1-a/v) if v > 0 else None for a,v in zip(actual,estimates)]
        history.append(dict(theta=theta,grid_signature=grid.signature,cells=grid.size,
                            volume_p=result.volume_p,volume_q=result.volume_q,
                            errors=errors))
        if all(e is not None and e <= epsilon for e in errors):
            return CertifiedOverlap(result,grid,tuple(history),reference_volume_evidence,float(epsilon))
    raise VolumeAccuracyError('refinement limit reached before Eq.(13) was satisfied', history)
