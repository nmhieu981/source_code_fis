"""Adaptive Eqs.(11),(18),(19); consistent center estimator for all three volumes."""
from dataclasses import dataclass
import math
import numpy as np
from .halfspaces import contains, contains_scalar


@dataclass(frozen=True)
class OverlapResult:
    volume_p: float
    volume_q: float
    intersection: float
    r_p: float | None
    r_q: float | None
    grid_signature: str
    degenerate: bool
    estimator: str = "shared_grid_center_actual_cell_volume"


def _validate_coverage(p, q, grid):
    bounds = np.array([[e[0],e[-1]] for e in grid.edges])
    for domain in (p,q):
        if np.any(domain.bounds[:,0] < bounds[:,0]-1e-12) or np.any(domain.bounds[:,1] > bounds[:,1]+1e-12):
            raise ValueError("shared grid must cover both domains; refusing truncated volume ratios")


def _result(vp,vq,inter,grid):
    return OverlapResult(vp,vq,inter,inter/vp if vp else None,inter/vq if vq else None,
                         grid.signature, vp == 0 or vq == 0)


def overlap_scalar(p,q,grid):
    _validate_coverage(p,q,grid)
    vp,vq,inter = [],[],[]
    for center, volume in grid.scalar_cells():
        inp,inq = contains_scalar(p.planes,center), contains_scalar(q.planes,center)
        if inp: vp.append(volume)
        if inq: vq.append(volume)
        if inp and inq: inter.append(volume)
    return _result(math.fsum(vp),math.fsum(vq),math.fsum(inter),grid)


def voxel_overlap(p,q,grid,*,max_voxels_per_chunk=100_000):
    _validate_coverage(p,q,grid)
    vp,vq,inter = [],[],[]
    for centers, volumes in grid.chunks(max_voxels_per_chunk):
        inp,inq = contains(p.planes,centers),contains(q.planes,centers)
        vp.append(float(volumes[inp].sum()))
        vq.append(float(volumes[inq].sum()))
        inter.append(float(volumes[inp & inq].sum()))
    return _result(math.fsum(vp),math.fsum(vq),math.fsum(inter),grid)
