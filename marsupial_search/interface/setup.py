"""One builder from the inputs collaborators supply to the controllers' :class:`MissionSetup`
(TODO.md §1, §4, §6). The simulator goes through it too, so the two cannot drift apart.

:func:`build_mission_setup` checks the inputs, fills the optional ones with defaults (logging each,
so a deployment knows what it runs with), normalises the prior, derives the layer fractions, every
robot's detection map and the false-sighting models (:mod:`.maps`), and refuses settings meant only
for the simulator.

Defaults (interfaces.md §1.1, TODO.md §4):

* UAV graph: a square grid spaced sqrt(2) x the smallest UAV sensor range, without the nodes in
  the no-fly mask;
* rendezvous flags, when the UGV graph has none: a node is one when no cell within
  ``rendezvous_clearance_m`` of it (nor its own) is a building or is under a tree or other
  occluder of degree over ``rendezvous_max_occlusion``;
* look-alike density: 0. A robot that may sight falsely with no look-alikes and no clutter gets
  no false-sighting model: its sightings count as certain;
* detector calibration: the placeholders of :class:`DetectorCalibration`, with a warning;
* an unknown target class: seen from the ground only under every occluder, with a warning
  (:func:`target_class`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
from scipy.spatial import cKDTree

from marsupial_search.core import (
    DockingSpec,
    GridSpec,
    MissionSetup,
    OcclusionType,
    RobotSpec,
    RobotType,
    SightingModel,
    TraversabilityGraph,
)

from . import maps
from .inputs import GROUND_ONLY, TARGET_CLASSES, DetectorCalibration, OcclusionMap, SiteInputs, TargetClassSpec
from .maps import AIR, GROUND_VEG_OCCLUSION, viewpoint

log = logging.getLogger(__name__)

CONFIRM_TESTS = ("range", "sighting")
_NORMALISED_TOL = 1e-9  # a prior summing to 1 within this is kept as given


@dataclass(frozen=True)
class SightingOptions:
    """How the robots weigh their false sightings (parameters.md, *False-sighting model*)."""

    scale: float = 1.0  # they expect this times the calibrated false sightings
    use_scores: bool = True  # weigh each sighting's score too (else only that it was made)
    cue: bool = False  # a sighting is only a place to check from close up, by a robot that never sights falsely


# ------------------------------------------------------------- target classes
def default_target_class(name: str) -> TargetClassSpec:
    """For a class with no known split: seen from the ground only under every occluder, at full
    per-look factors."""
    return TargetClassSpec(name, air_p=1.0, ground_p=1.0, split={t: GROUND_ONLY for t in OcclusionType})


def target_class(name: str) -> TargetClassSpec:
    """The known target class ``name`` (``TARGET_CLASSES``), else :func:`default_target_class` with a
    warning."""
    if name in TARGET_CLASSES:
        return TARGET_CLASSES[name]
    log.warning("target class %r unknown (known: %s): seen from the ground only under every occluder",
                name, sorted(TARGET_CLASSES))
    return default_target_class(name)


# ------------------------------------------------------------------ graphs
def uav_grid_spacing(robots: Mapping[str, RobotSpec]) -> float:
    """The square grid whose nodes' footprints just cover the plane for every UAV: sqrt(2) x the
    smallest UAV sensor range."""
    ranges = [s.sensor.range_m for s in robots.values() if s.robot_type == RobotType.UAV]
    if not ranges:
        raise ValueError("no UAVs: cannot size a UAV grid")
    return float(np.sqrt(2.0) * min(ranges))


def square_grid_graph(origin: tuple[float, float], size_m: tuple[float, float], spacing: float,
                      name: str = "uav_grid") -> TraversabilityGraph:
    """A square grid over the rectangle ``origin`` + ``size_m``, centred so both borders get the same
    margin, each node joined to its 8 neighbours."""
    W, H = size_m

    def axis(L):
        n = int(np.ceil(L / spacing))
        return (L - (n - 1) * spacing) / 2 + spacing * np.arange(n)

    xs, ys = origin[0] + axis(W), origin[1] + axis(H)
    nx_, ny_ = len(xs), len(ys)
    XX, YY = np.meshgrid(xs, ys)
    pos = np.stack([XX.ravel(), YY.ravel()], axis=1)
    idx = np.arange(nx_ * ny_).reshape(ny_, nx_)
    edges = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), ny_ - max(0, dr)
        c0, c1 = max(0, -dc), nx_ - max(0, dc)
        a = idx[r0:r1, c0:c1]
        b = idx[r0 + dr: r1 + dr, c0 + dc: c1 + dc]
        edges.append(np.stack([a.ravel(), b.ravel()], axis=1))
    return TraversabilityGraph(pos, np.concatenate(edges), name=name)


def cells_of(grid: GridSpec, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (row, col) of each point of ``xy`` (n, 2), clipped to the grid."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    r = np.clip(((xy[:, 1] - grid.origin[1]) / grid.resolution).astype(int), 0, grid.rows - 1)
    c = np.clip(((xy[:, 0] - grid.origin[0]) / grid.resolution).astype(int), 0, grid.cols - 1)
    return r, c


def without_cells(graph: TraversabilityGraph, grid: GridSpec, mask: np.ndarray) -> TraversabilityGraph:
    """``graph`` without the nodes in the cells of ``mask`` (and their edges), renumbered."""
    r, c = cells_of(grid, graph.positions)
    keep = ~np.asarray(mask, dtype=bool)[r, c]
    new_id = np.full(graph.n_nodes, -1)
    new_id[keep] = np.arange(int(keep.sum()))
    edges = graph.edges[keep[graph.edges].all(axis=1)]
    return TraversabilityGraph(graph.positions[keep], new_id[edges].reshape(-1, 2), name=graph.name,
                               blocked=graph.blocked[keep], rendezvous=graph.rendezvous[keep])


def rendezvous_flags(grid: GridSpec, occlusion: OcclusionMap, xy: np.ndarray, max_occlusion: float = 0.1,
                     clearance_m: float = 25.0) -> np.ndarray:
    """Per point of ``xy`` (n, 2), a road node: whether it is a rendezvous point, open ground where a
    UAV can dock and undock. No cell within ``clearance_m`` of it (nor its own) is a building, or is
    under a tree or other occluder of degree over ``max_occlusion``."""
    kind = occlusion.occlusion_type
    closed = (kind == int(OcclusionType.BUILDING)) | (occlusion.degree > max_occlusion)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, dtype=bool)
    X, Y = grid.cell_centers()
    near = cKDTree(np.c_[X.ravel(), Y.ravel()]).query_ball_point(xy, clearance_m)
    flat = closed.ravel()
    r, c = cells_of(grid, xy)
    own = closed[r, c]
    return np.array([not o and not flat[js].any() for o, js in zip(own, near)], dtype=bool)


# ------------------------------------------------------------ robot sensing
def robot_sensing(robots: Mapping[str, RobotSpec], layer_fractions: np.ndarray, occlusion: Optional[OcclusionMap],
                  target: TargetClassSpec, calibrations: Mapping[str, DetectorCalibration],
                  lookalike_density: Optional[np.ndarray] = None, confirmers: tuple[str, ...] = (), *,
                  ground_veg_occlusion: float = GROUND_VEG_OCCLUSION, options: SightingOptions = SightingOptions(),
                  omit_empty: bool = True) -> tuple[dict[str, np.ndarray], dict[str, SightingModel]]:
    """Per robot, its detection map; and per robot that may sight falsely, its false-sighting model.

    A robot may sight falsely when it looks from the air, does not end the mission (``confirmers``:
    its look is the check) and has a calibration in ``calibrations``. Its detection map then holds
    the detector's recall. With ``omit_empty``, one with no look-alikes and no clutter gets no model
    (its sightings are certain, and no recall). With no occlusion, a robot detects with its sensor's
    own probability everywhere."""
    shape = layer_fractions.shape[1:]
    detection = {}
    for rid, spec in robots.items():
        if occlusion is None:
            lp = spec.sensor.layer_p()
            detection[rid] = np.broadcast_to(lp[:, None, None], (len(lp),) + shape).copy()
        else:
            detection[rid] = maps.detection_map(spec, occlusion, air_p=target.air_p, ground_p=target.ground_p,
                                                ground_veg_occlusion=ground_veg_occlusion)
    no_lookalikes = lookalike_density is None or not np.any(lookalike_density)
    falsely = []
    for rid, spec in robots.items():
        cal = calibrations.get(rid)
        if cal is None or viewpoint(spec) != AIR or rid in confirmers:
            continue
        if omit_empty and no_lookalikes and not np.any(cal.clutter_per_m2):
            log.info("%s: no look-alikes and no clutter: no false-sighting model, its sightings are certain", rid)
            continue
        detection[rid] = detection[rid] * cal.recall
        falsely.append(rid)
    close = [p for rid, p in detection.items() if rid not in falsely]  # the robots that check from close up
    checkable = np.max(close, axis=0) > 0 if close else None
    models = {rid: maps.sighting_model(detection[rid], layer_fractions, calibrations[rid], lookalike_density,
                                       scale=options.scale, use_scores=options.use_scores, cue=options.cue,
                                       checkable=checkable)
              for rid in falsely}
    return detection, models


# ------------------------------------------------------------------- builder
def build_mission_setup(site: SiteInputs, target: TargetClassSpec, robots: Mapping[str, RobotSpec],
                        docking: DockingSpec, dt: float, *,
                        calibrations: Optional[Mapping[str, DetectorCalibration]] = None,
                        confirmers: tuple[str, ...] = (), confirm_test: str = "sighting",
                        radio_range_m: Optional[Mapping[RobotType, float]] = None,
                        ground_veg_occlusion: float = GROUND_VEG_OCCLUSION,
                        sighting: SightingOptions = SightingOptions(),
                        uav_grid_spacing_m: Optional[float] = None,
                        rendezvous_max_occlusion: float = 0.1, rendezvous_clearance_m: float = 25.0,
                        # simulator only:
                        layer_fractions: Optional[np.ndarray] = None, allow_range_test: bool = False,
                        fill_rendezvous: bool = True, omit_empty_sighting_models: bool = True) -> MissionSetup:
    """The controllers' :class:`MissionSetup` from the site, the target class, the platforms and the
    detector calibrations (module docstring: defaults).

    ``calibrations``: per robot that may sight falsely (``None``: the placeholders, for every robot
    that looks from the air and is not a confirmer, with a warning; ``{}``: none sights falsely).

    For the simulator only: ``layer_fractions`` given instead of derived (its occlusion-free mode
    has no occlusion map), ``allow_range_test`` (a deployment must confirm by sighting, parameters.md
    *Mission settings*), ``fill_rendezvous=False`` (its UGV graph's flags are final, none included)
    and ``omit_empty_sighting_models=False`` (a model even with no look-alikes and no clutter)."""
    if confirm_test not in CONFIRM_TESTS:
        raise ValueError(f"confirm_test must be one of {CONFIRM_TESTS}, got {confirm_test!r}")
    if confirm_test == "range" and not allow_range_test:
        raise ValueError("confirm_test 'range' is for the simulator only: a deployment confirms by sighting")
    unknown = set(confirmers) - set(robots)
    if unknown:
        raise ValueError(f"confirmers: no robots {sorted(unknown)}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    grid, shape = site.grid, tuple(site.grid.shape)

    # prior: normalised (SiteInputs checked it is non-negative with a positive sum)
    prior = np.array(site.prior, dtype=float)
    total = prior.sum()
    if abs(total - 1.0) > _NORMALISED_TOL:
        log.info("prior sums to %g: normalised", total)
        prior = prior / total

    # graphs
    ugv = site.ugv_graph
    if fill_rendezvous and not ugv.rendezvous.any():
        if site.occlusion is None:
            log.warning("UGV graph has no rendezvous points and there is no occlusion map to find them on")
        else:
            flags = rendezvous_flags(grid, site.occlusion, ugv.positions, rendezvous_max_occlusion,
                                     rendezvous_clearance_m) & ~ugv.blocked
            ugv = ugv.with_changes(rendezvous=np.flatnonzero(flags))
            log.info("UGV graph has no rendezvous points: %d of %d nodes are, from the occlusion map "
                     "(occlusion <= %g within %g m)", int(flags.sum()), ugv.n_nodes, rendezvous_max_occlusion,
                     rendezvous_clearance_m)
    uav = site.uav_graph
    if uav is None and any(s.robot_type == RobotType.UAV for s in robots.values()):
        spacing = uav_grid_spacing_m or uav_grid_spacing(robots)
        size = (grid.cols * grid.resolution, grid.rows * grid.resolution)
        uav = square_grid_graph(grid.origin, size, spacing)
        if site.no_fly is not None:
            uav = without_cells(uav, grid, site.no_fly)
        log.info("no UAV graph: a square grid spaced %.1f m, %d nodes%s", spacing, uav.n_nodes,
                 "" if site.no_fly is None else " outside the no-fly zones")
    elif uav is not None and site.no_fly is not None:
        log.warning("no-fly mask not applied to the UAV graph supplied (only to the default grid)")
    graphs = {RobotType.UGV: ugv}
    if uav is not None:
        graphs[RobotType.UAV] = uav

    # layers
    if layer_fractions is None:
        if site.occlusion is None:
            raise ValueError("no occlusion map: the layer fractions must be given")
        layer_fractions = maps.layer_fractions(site.occlusion, target)
    elif layer_fractions.shape[1:] != shape:
        raise ValueError(f"layer_fractions has shape {layer_fractions.shape}, the grid {shape}")

    # false sightings
    if calibrations is None:
        calibrations = {rid: DetectorCalibration() for rid, s in robots.items()
                        if viewpoint(s) == AIR and rid not in confirmers}
        if calibrations:
            log.warning("no detector calibration: %s run on the placeholders (sigma %.0f m, recall %.2f, "
                        "clutter %g per m² per look)", sorted(calibrations), DetectorCalibration().sigma_m,
                        DetectorCalibration().recall, DetectorCalibration().clutter_per_m2)
    density = site.lookalike_density
    if density is None and calibrations:
        log.info("no look-alike density: none assumed (0)")
    detection, sightings = robot_sensing(robots, layer_fractions, site.occlusion, target, calibrations, density,
                                         tuple(confirmers), ground_veg_occlusion=ground_veg_occlusion,
                                         options=sighting, omit_empty=omit_empty_sighting_models)

    return MissionSetup(grid=grid, layer_fractions=layer_fractions, prior=prior, graphs=graphs, robots=dict(robots),
                        docking=docking, dt=dt, radio_range_m=None if radio_range_m is None else dict(radio_range_m),
                        confirmers=tuple(confirmers), confirm_test=confirm_test, detection=detection,
                        sightings=sightings)
