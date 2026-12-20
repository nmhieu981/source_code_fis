"""Adaptive Eqs.(12),(19); common grid and clipped final cell widths."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import math
import numpy as np
from ..validation import finite_array, positive_scalar


@dataclass(frozen=True)
class VoxelGrid:
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    theta: float

    @classmethod
    def from_bounds(cls, bounds, theta):
        bounds = finite_array(bounds, "bounds", 2)
        theta = positive_scalar(theta, "theta")
        if bounds.shape != (3,2) or np.any(bounds[:,1] < bounds[:,0]):
            raise ValueError("bounds must be [3,2] with max >= min")
        edges = []
        for low, high in bounds:
            n = int(np.ceil((high-low)/theta))
            if n > 10_000_000:
                raise ValueError("axis would exceed ten million cells; increase theta")
            edge = low + theta*np.arange(n+1, dtype=np.float64)
            edge = edge[edge < high]
            edge = np.r_[edge, high]
            edge.setflags(write=False)
            edges.append(edge)
        return cls(tuple(edges), theta)

    def __post_init__(self):
        positive_scalar(self.theta, "theta")
        if len(self.edges) != 3:
            raise ValueError("three axes required")
        copied = []
        for edge in self.edges:
            edge = finite_array(edge, "edges", 1).copy()
            if np.any(np.diff(edge) <= 0):
                raise ValueError("edges must be strictly increasing")
            edge.setflags(write=False)
            copied.append(edge)
        object.__setattr__(self, "edges", tuple(copied))

    @property
    def origin(self):
        return tuple(e[0] for e in self.edges)

    @property
    def shape(self):
        return tuple(len(e)-1 for e in self.edges)

    @property
    def size(self):
        return math.prod(self.shape)  # Python integers cannot overflow the budget check.

    @property
    def signature(self):
        h = sha256()
        for edge in self.edges:
            h.update(len(edge).to_bytes(8, "little"))
            h.update(edge.astype("<f8").tobytes())
        h.update(b"center_actual_width_v1")
        return h.hexdigest()

    def scalar_cells(self):
        """Readable independent iterator, preceding the vectorized implementation."""
        for indices in product(*(range(n) for n in self.shape)):
            centers, volume = [], 1.
            for axis, index in enumerate(indices):
                left,right = self.edges[axis][index:index+2]
                centers.append((left+right)/2)
                volume *= right-left
            yield centers, volume

    def chunks(self, max_voxels=100_000):
        if not isinstance(max_voxels, int) or max_voxels <= 0:
            raise ValueError("max_voxels must be a positive integer")
        for start in range(0, self.size, max_voxels):
            idx = np.unravel_index(np.arange(start, min(start+max_voxels, self.size)), self.shape)
            centers = np.empty((len(idx[0]), 3))
            volumes = np.ones(len(idx[0]))
            for axis in range(3):
                left, right = self.edges[axis][idx[axis]], self.edges[axis][idx[axis]+1]
                centers[:,axis] = (left+right)/2
                volumes *= right-left
            yield centers, volumes
