"""Explicit research data contracts. Arrays preserve row/column coordinates."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
import numpy as np
from .validation import finite_array, same_shape, positive_scalar

Status = Literal["verified", "conflicting", "missing", "assumed"]


@dataclass(frozen=True)
class Evidence:
    status: Status
    source: str
    note: str = ""


@dataclass
class ImagePair:
    previous_gray: np.ndarray
    current_gray: np.ndarray
    previous_timestamp: datetime
    current_timestamp: datetime
    previous_id: str
    current_id: str
    scale: float = 255.0

    def __post_init__(self):
        self.previous_gray = finite_array(self.previous_gray, "previous_gray", 2)
        self.current_gray = finite_array(self.current_gray, "current_gray", 2)
        same_shape(self.previous_gray, self.current_gray)
        if any(t.tzinfo is None or t.utcoffset() is None for t in (self.previous_timestamp, self.current_timestamp)):
            raise ValueError("timestamps must include timezone")
        if self.previous_timestamp >= self.current_timestamp:
            raise ValueError("timestamps must be strictly increasing")
        positive_scalar(self.scale, "scale")
        for array in (self.previous_gray, self.current_gray):
            if np.any((array < 0) | (array > self.scale)):
                raise ValueError("gray image outside declared scale")


@dataclass(frozen=True)
class GaussianParameters:
    m_i: float
    sigma_i: float
    m_hod: float
    sigma_hod: float
    estimation_evidence: str
    ddof: int | None = None

    def __post_init__(self):
        finite_array([self.m_i, self.m_hod], "means")
        positive_scalar(self.sigma_i, "sigma_i")
        positive_scalar(self.sigma_hod, "sigma_hod")
        if not self.estimation_evidence:
            raise ValueError("Gaussian parameter provenance is required")


@dataclass
class ImageFeatures:
    amplitude: np.ndarray
    hod: np.ndarray
    amplitude_membership: np.ndarray
    hod_membership: np.ndarray
    cutoff: datetime
    source_image: str
    hod_policy: str

    def __post_init__(self):
        arrays = [finite_array(getattr(self, name), name, 2) for name in
                  ("amplitude", "hod", "amplitude_membership", "hod_membership")]
        same_shape(*arrays)


@dataclass(frozen=True)
class SpatialRule:
    a: float
    b: float
    c: float
    a_prime: float
    b_prime: float
    c_prime: float
    rule_id: str
    source_image: str
    region_ids: tuple[int, ...]
    pixel_coordinates: tuple[tuple[int, int], ...]
    evidence: Evidence
    inference_parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        finite_array(self.parameters, "rule parameters")
        if not self.rule_id:
            raise ValueError("stable rule_id required")
        if len(set(self.pixel_coordinates)) != len(self.pixel_coordinates):
            raise ValueError("duplicate pixel coordinates")
        if any(len(x) != 2 or any(not isinstance(v, int) or v < 0 for v in x) for x in self.pixel_coordinates):
            raise ValueError("coordinates must be nonnegative integer (row, column)")

    @property
    def parameters(self):
        return (self.a, self.b, self.c, self.a_prime, self.b_prime, self.c_prime)


@dataclass(frozen=True)
class ReviewDecision:
    action: Literal["keep_both", "merge", "drop_p", "drop_q", "unresolved"]
    reason: str
    evidence: str
    ambiguity_ids: tuple[str, ...] = ()


@dataclass
class RuleBase:
    version: int = 0
    rules: tuple[SpatialRule, ...] = ()
    model_parameters: dict = field(default_factory=dict)
    preprocessing_state: dict = field(default_factory=dict)
    geometry_policy: str | None = None
    lineage: list = field(default_factory=list)
    cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        ids = [r.rule_id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate rule IDs")


@dataclass(frozen=True)
class PredictionResult:
    image: np.ndarray
    scale: float
    horizon: int
    protocol: str
    cutoff: datetime
    target_timestamp: datetime
    rulebase_version: int
    diagnostics: dict = field(default_factory=dict)
