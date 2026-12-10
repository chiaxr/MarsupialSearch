"""The maps the planners read, derived from the inputs (parameters.md, *Occlusion model* and
*False-sighting model*): per-layer target shares, per-robot detection maps, road visibility and the
false-sighting model.

The occluder types, with ``o`` the degree:

* ``TREE``: from the air nothing beneath it is seen (v_air = 0); from the ground a look sees past
  it with v_ground = 1 - k o (the sensor's ``ground_veg_occlusion``);
* ``BUILDING``: from the air a look sees the street floor with v_air = 1 - o; from the ground it
  hides nothing (v_ground = 1);
* ``OTHER``: from the air as ``TREE``; from the ground it hides nothing.

A road node is made out from the air with probability 1 - o under every type, and always from the
ground. The simulator builds its own maps through these too (``sim.visibility``,
``sim.false_alarms``), so the two cannot drift apart.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from marsupial_search.core import (
    N_LAYERS,
    GridSpec,
    Layer,
    OcclusionType,
    RobotSpec,
    RobotType,
    SightingModel,
)

from .inputs import DetectorCalibration, OcclusionMap, TargetClassSpec

AIR, GROUND = "air", "ground"
GROUND_VEG_OCCLUSION = 0.3  # k's default (SensorSpec.ground_veg_occlusion)


def viewpoint(spec: RobotSpec) -> str:
    """The sensor's viewpoint: as set, else ``"ground"`` for a UGV and ``"air"`` for a UAV."""
    return spec.sensor.viewpoint or (GROUND if spec.robot_type == RobotType.UGV else AIR)


def layer_fractions(occlusion: OcclusionMap, target: TargetClassSpec) -> np.ndarray:
    """Per layer and cell, shape (N_LAYERS, H, W): the share of a target in the cell that is in each
    layer. ``TREE`` and ``OTHER`` (permanent): the open part (1 - o) is ``SHARED``, the covered part
    o is split by the class's split. ``BUILDING`` (per look): the split directly."""
    o, kind = occlusion.degree, occlusion.occlusion_type
    lf = np.zeros((N_LAYERS,) + occlusion.shape)
    for t, split in target.split.items():
        cells = kind == int(t)
        if not cells.any():
            continue
        share = split.layers()
        if t == OcclusionType.BUILDING:
            for l in Layer:
                lf[l][cells] = share[l]
        else:
            oc = o[cells]
            lf[Layer.SHARED][cells] = (1.0 - oc) + oc * share[Layer.SHARED]
            lf[Layer.AERIAL][cells] = oc * share[Layer.AERIAL]
            lf[Layer.GROUND][cells] = oc * share[Layer.GROUND]
    return lf


def air_visibility(occlusion: OcclusionMap) -> np.ndarray:
    """v_air per cell: the chance a look from the air sees beneath the occluder."""
    return np.where(occlusion.occlusion_type == int(OcclusionType.BUILDING), 1.0 - occlusion.degree, 0.0)


def ground_visibility(occlusion: OcclusionMap, ground_veg_occlusion: float = GROUND_VEG_OCCLUSION) -> np.ndarray:
    """v_ground per cell: the chance a look from the ground sees past the occluder."""
    return np.where(occlusion.occlusion_type == int(OcclusionType.TREE),
                    1.0 - ground_veg_occlusion * occlusion.degree, 1.0)


def detection_map(spec: RobotSpec, occlusion: OcclusionMap, target: Optional[TargetClassSpec] = None,
                  recall: float = 1.0) -> np.ndarray:
    """Per layer and cell, shape (N_LAYERS, H, W): the chance a look by ``spec``'s sensor detects a
    target there. The sensor's own ``layer_p``, times the target class's factor for its viewpoint
    (``air_p`` or ``ground_p``; 1 with no ``target``) and the detector's ``recall``; from the air,
    ``GROUND`` also times v_air; from the ground, every layer times v_ground (with the sensor's
    ``ground_veg_occlusion``)."""
    lp = spec.sensor.layer_p()
    p = np.broadcast_to(lp[:, None, None], (len(lp),) + occlusion.shape).copy()
    if viewpoint(spec) == AIR:
        p[Layer.GROUND] *= air_visibility(occlusion)
        p *= 1.0 if target is None else target.air_p
    else:
        p *= ground_visibility(occlusion, spec.sensor.ground_veg_occlusion)
        p *= 1.0 if target is None else target.ground_p
    if recall != 1.0:
        p = p * recall
    return p


def road_detection_map(spec: RobotSpec, occlusion: OcclusionMap) -> np.ndarray:
    """Per cell, shape (H, W): the chance a look by ``spec``'s sensor makes out a road node there
    (whether it is blocked, or that a road is there): 1 - o from the air, 1 from the ground. Not
    the target class's: a road is no harder to see for the target being a person."""
    if viewpoint(spec) == GROUND:
        return np.ones(occlusion.shape)
    return 1.0 - occlusion.degree


def road_observability(spec: RobotSpec, grid: GridSpec, occlusion: OcclusionMap, xy: np.ndarray) -> np.ndarray:
    """Per point of ``xy`` (n, 2), a road node: :func:`road_detection_map` at its cell. A node not
    yet found (non-finite position) is never made out."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if viewpoint(spec) == GROUND or not len(xy):
        return np.ones(len(xy))
    known = np.isfinite(xy).all(1)
    xy = np.where(known[:, None], xy, grid.origin)
    cols = np.clip(((xy[:, 0] - grid.origin[0]) // grid.resolution).astype(int), 0, grid.cols - 1)
    rows = np.clip(((xy[:, 1] - grid.origin[1]) // grid.resolution).astype(int), 0, grid.rows - 1)
    return np.where(known, road_detection_map(spec, occlusion)[rows, cols], 0.0)


def sighting_model(detection: np.ndarray, layer_fractions: np.ndarray, calibration: DetectorCalibration,
                   lookalike_density: Optional[np.ndarray] = None, *, scale: float = 1.0, use_scores: bool = True,
                   cue: bool = False, checkable: Optional[np.ndarray] = None) -> SightingModel:
    """The false-sighting model of a robot that may sight falsely, from its detection map (which
    holds the recall), the layer shares, its detector's calibration and the look-alike density rho
    (per m²; ``None``: none). Per cell, per m² per look:

        inView = sum_l lambda_l d_l / r_T,  decoys = rho inView r_D,  false_alarms = clutter + decoys

    ``scale`` multiplies both (the robots assume more or fewer than the calibration says);
    ``use_scores`` weighs each sighting's score too; with ``cue`` a sighting is only a place to
    check from close up, where ``checkable``."""
    sc = calibration.scores
    lf = layer_fractions / np.maximum(layer_fractions.sum(0, keepdims=True), 1e-300)
    in_view = (lf * detection).sum(0) / calibration.recall
    density = np.zeros(in_view.shape) if lookalike_density is None else lookalike_density
    decoys = scale * density * in_view * sc.decoy_recall()
    return SightingModel(false_alarms=scale * calibration.clutter_per_m2 + decoys, sigma_m=calibration.sigma_m,
                         decoys=decoys, scores=sc, use_scores=use_scores, cue=cue,
                         checkable=checkable if cue else None)
