"""What collaborators supply once, before a mission (interfaces.md §1.1, §1.2).

Each type checks its own values when constructed, so a bad input fails at the boundary rather
than deep in a planner. Nothing here turns them into the planners' maps yet: that is the
builder's job (TODO.md §1, §3; the rules are in parameters.md, *Occlusion model*).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Union

import numpy as np

from marsupial_search.core import N_LAYERS, GridSpec, Layer, OcclusionType, SightingScores, TraversabilityGraph

_TOL = 1e-9


def _unit(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


def _field(name: str, a, shape: tuple[int, int], dtype=float) -> np.ndarray:
    """``a`` as an array of ``shape``, finite."""
    a = np.asarray(a, dtype=dtype)
    if a.shape != tuple(shape):
        raise ValueError(f"{name} has shape {a.shape}, expected {tuple(shape)}")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError(f"{name} has non-finite values")
    return a


@dataclass(frozen=True)
class VisibilitySplit:
    """Where a target in among an occluder can be seen from at all, summing to 1: from the ground
    only (under trees, at street level), from the air only (on a roof), or from both."""

    ground: float
    air: float
    both: float

    def __post_init__(self):
        for name in ("ground", "air", "both"):
            object.__setattr__(self, name, _unit(name, getattr(self, name)))
        total = self.ground + self.air + self.both
        if abs(total - 1.0) > _TOL:
            raise ValueError(f"visibility split (ground {self.ground}, air {self.air}, both {self.both}) "
                             f"sums to {total}, not 1")

    def layers(self) -> np.ndarray:
        """The split as layer shares, shape (N_LAYERS,): both -> SHARED, air -> AERIAL, ground -> GROUND."""
        out = np.zeros(N_LAYERS)
        out[Layer.SHARED], out[Layer.AERIAL], out[Layer.GROUND] = self.both, self.air, self.ground
        return out


GROUND_ONLY = VisibilitySplit(ground=1.0, air=0.0, both=0.0)


@dataclass(frozen=True)
class TargetClassSpec:
    """How a target class shows to the sensors: a per-look factor from each viewpoint (a person
    is harder to make out from the air than a car), and the visibility split per occluder type."""

    name: str
    air_p: float
    ground_p: float
    split: Mapping[OcclusionType, VisibilitySplit]

    def __post_init__(self):
        object.__setattr__(self, "air_p", _unit("air_p", self.air_p))
        object.__setattr__(self, "ground_p", _unit("ground_p", self.ground_p))
        split = {OcclusionType(k): v for k, v in dict(self.split).items()}
        missing = [t.name.lower() for t in OcclusionType if t not in split]
        if missing:
            raise ValueError(f"target class {self.name!r}: no visibility split for {missing}")
        bad = [k.name.lower() for k, v in split.items() if not isinstance(v, VisibilitySplit)]
        if bad:
            raise TypeError(f"target class {self.name!r}: split for {bad} is not a VisibilitySplit")
        object.__setattr__(self, "split", split)


def _target_class(name: str, air_p: float, building: VisibilitySplit) -> TargetClassSpec:
    return TargetClassSpec(name, air_p=air_p, ground_p=1.0, split={
        OcclusionType.TREE: GROUND_ONLY, OcclusionType.BUILDING: building, OcclusionType.OTHER: GROUND_ONLY})


# The defaults (TODO.md §2, interfaces.md §1.1). tests/test_occlusion_equivalence.py checks that
# they reproduce the simulator's target classes before they moved here (commit c575387).
TARGET_CLASSES: dict[str, TargetClassSpec] = {
    "car": _target_class("car", 1.0, GROUND_ONLY),  # on the street
    "hiker": _target_class("hiker", 0.8, VisibilitySplit(ground=0.8, air=0.2, both=0.0)),  # 20 % on roofs
    "building": _target_class("building", 1.0, VisibilitySplit(ground=0.0, air=0.0, both=1.0)),
}


@dataclass(frozen=True)
class OcclusionMap:
    """Per cell, the occlusion degree ``o`` in [0, 1] and the occluder type (one per cell; its
    meaning by type: :class:`~marsupial_search.core.OcclusionType`). Not specific to a target
    class or robot."""

    degree: np.ndarray  # (H, W) float in [0, 1]
    occlusion_type: np.ndarray  # (H, W) OcclusionType values

    def __post_init__(self):
        degree = np.asarray(self.degree, dtype=float)
        if degree.ndim != 2:
            raise ValueError(f"degree must be (H, W), got shape {degree.shape}")
        degree = _field("degree", degree, degree.shape)
        if ((degree < 0) | (degree > 1)).any():
            raise ValueError(f"degree must be in [0, 1], got values in [{degree.min()}, {degree.max()}]")
        kind = np.asarray(self.occlusion_type)
        if kind.dtype.kind not in "iu":
            raise ValueError(f"occlusion_type must hold OcclusionType values (ints), got dtype {kind.dtype}")
        kind = _field("occlusion_type", kind, degree.shape, dtype=kind.dtype)
        unknown = np.setdiff1d(np.unique(kind), [int(t) for t in OcclusionType])  # (before narrowing the type)
        if len(unknown):
            raise ValueError(f"occlusion_type has unknown values {unknown.tolist()}; "
                             f"expected {[f'{int(t)} ({t.name.lower()})' for t in OcclusionType]}")
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "occlusion_type", kind.astype(np.int8))

    @property
    def shape(self) -> tuple[int, int]:
        return self.degree.shape

    @classmethod
    def open(cls, shape: tuple[int, int]) -> "OcclusionMap":
        """No occlusion anywhere: open ground (``TREE`` with degree 0)."""
        return cls(np.zeros(shape), np.full(shape, int(OcclusionType.TREE), dtype=np.int8))


@dataclass(frozen=True)
class DetectorCalibration:
    """A detector that may sight falsely (a UAV flying high), for one target class (interfaces.md
    §1.2). The defaults are placeholders (parameters.md, *Detector calibration placeholders*)."""

    sigma_m: float = 15.0  # sighting position error, std per axis (m)
    scores: SightingScores = field(default_factory=SightingScores)
    # Transient false sightings (shadows, glints) per m² per look: one rate, or per cell (H, W).
    # Per occluder type instead is an open decision (TODO.md §9).
    clutter_per_m2: Union[float, np.ndarray] = 0.5e-6

    def __post_init__(self):
        if not (np.isfinite(self.sigma_m) and self.sigma_m > 0):
            raise ValueError(f"sigma_m must be positive, got {self.sigma_m}")
        clutter = np.asarray(self.clutter_per_m2, dtype=float)
        if clutter.ndim not in (0, 2):
            raise ValueError(f"clutter_per_m2 must be a number or an (H, W) map, got shape {clutter.shape}")
        if not np.isfinite(clutter).all() or (clutter < 0).any():
            raise ValueError("clutter_per_m2 must be finite and non-negative")
        object.__setattr__(self, "clutter_per_m2", float(clutter) if clutter.ndim == 0 else clutter)

    @property
    def recall(self) -> float:
        """The chance the target in view is sighted (set by the scores)."""
        return float(self.scores.recall(self.scores.target))


@dataclass(frozen=True)
class SiteInputs:
    """The site, as collaborators supply it (interfaces.md §1.1). Optional inputs left ``None`` get
    defaults from the builder (TODO.md §4)."""

    grid: GridSpec
    prior: np.ndarray  # (H, W) P(target in cell), >= 0 with a positive sum; need not be normalised
    # None: no occlusion model (the simulator's occlusion-free mode): every robot detects with its
    # sensor's own probability, and the builder needs the layer fractions given.
    occlusion: Optional[OcclusionMap]
    ugv_graph: TraversabilityGraph
    uav_graph: Optional[TraversabilityGraph] = None  # default: a square grid (uav_grid_spacing)
    lookalike_density: Optional[np.ndarray] = None  # (H, W) look-alikes per m²; default 0
    no_fly: Optional[np.ndarray] = None  # (H, W) bool: cells a UAV may not fly over; default none

    def __post_init__(self):
        shape = tuple(self.grid.shape)
        prior = _field("prior", self.prior, shape)
        if (prior < 0).any() or prior.sum() <= 0:
            raise ValueError("prior must be non-negative with a positive sum")
        object.__setattr__(self, "prior", prior)
        if self.occlusion is not None and self.occlusion.shape != shape:
            raise ValueError(f"occlusion map has shape {self.occlusion.shape}, the grid {shape}")
        if self.lookalike_density is not None:
            rho = _field("lookalike_density", self.lookalike_density, shape)
            if (rho < 0).any():
                raise ValueError("lookalike_density must be non-negative")
            object.__setattr__(self, "lookalike_density", rho)
        if self.no_fly is not None:
            object.__setattr__(self, "no_fly", _field("no_fly", self.no_fly, shape, dtype=bool))
