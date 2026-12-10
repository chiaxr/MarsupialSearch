"""What occlusion lets a sensor see: per cell, the chance a look detects the target, and per road
node, the chance a look sees whether it is blocked.

Simulator-side: the robots never get the occlusion. The simulator gives each robot its
:func:`detection_map` (``MissionSetup.detection``) to plan with, applies looks with it, and
reports the road nodes a look could not make out (``TraversabilityUpdate.hidden``).

A sensor looks from one of two *viewpoints*: ``"air"`` (a UAV flying high: it sees down onto
roofs and open ground, into a street only from near overhead, and nothing under the canopy)
or ``"ground"`` (the UGV, or a UAV flying at street level with a front-facing camera: it sees
street level and under the canopy, through the trees with some loss, but never onto a roof).

:class:`Cover` holds what the generator and map folders draw, per cell: tree cover (``canopy``)
and, in towns, a street canyon ratio (``canyon``: building height over street width). The
scenario's ground truth is its :class:`~marsupial_search.interface.OcclusionMap`
(``Scenario.occlusion``, from :func:`occlusion_map`): a town cell is a building with degree
``1 - min(1, 1 / (2 · canyon))``, the share of a 45° camera's footprint from which the street floor
is hidden by the buildings either side (half a street width over the building height, per metre of
altitude: it does not depend on the altitude, as the footprint grows with it); any other cell is a
tree with degree ``canopy``. Persistent occlusion (under a tree, on a roof, at street level) is in
the belief's layers; what varies from look to look is in the detection maps. The rules are the
deployment's (:mod:`marsupial_search.interface.maps`; parameters.md, *Occlusion model*). With no
occlusion (``None``), a look detects with the sensor's ``layer_p()`` alone, everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from marsupial_search.core import GridSpec, OcclusionType, RobotSpec, Terrain
from marsupial_search.interface import OcclusionMap, TargetClassSpec
from marsupial_search.interface import maps
from marsupial_search.interface.maps import AIR, GROUND, viewpoint

__all__ = ["AIR", "GROUND", "Cover", "viewpoint", "street_visibility", "occlusion_map", "detection_map",
           "road_detection_map", "road_observability"]


@dataclass(frozen=True)
class Cover:
    """Tree cover and buildings, per cell, as the generator and map folders draw them (ground truth)."""

    canopy: np.ndarray  # (H, W) tree cover in [0, 1] (0 in towns)
    canyon: np.ndarray  # (H, W) in towns: building height over street width (0 elsewhere)


def street_visibility(canyon: np.ndarray) -> np.ndarray:
    """From the air: the chance a pass sees street level, per cell (1 where ``canyon`` is 0)."""
    return np.minimum(1.0, 1.0 / np.maximum(2.0 * np.asarray(canyon, dtype=float), 1e-12))


def occlusion_map(terrain: np.ndarray, cover: Cover) -> OcclusionMap:
    """``cover`` as the interface's occlusion map (interfaces.md §1.1): town cells are ``BUILDING``
    with degree ``1 - street_visibility(canyon)``; every other cell is ``TREE`` with degree
    ``canopy``. Towns hold no trees (one occluder per cell: TODO.md §9, mixed cells)."""
    town = np.asarray(terrain) == int(Terrain.URBAN)
    if cover.canopy[town].any():
        raise ValueError("cover: tree cover in a town cell; one occluder per cell (TODO.md §9, mixed cells)")
    degree = np.where(town, 1.0 - street_visibility(cover.canyon), cover.canopy)
    kind = np.where(town, int(OcclusionType.BUILDING), int(OcclusionType.TREE))
    return OcclusionMap(degree, kind)


def detection_map(spec: RobotSpec, shape: tuple[int, int], occlusion: Optional[OcclusionMap],
                  target: Optional[TargetClassSpec] = None) -> np.ndarray:
    """Per layer and cell, shape (N_LAYERS, H, W): the chance a look by ``spec``'s sensor detects
    a target of class ``target`` there (:func:`marsupial_search.interface.maps.detection_map`).
    With no occlusion, the sensor's own ``layer_p()`` everywhere."""
    if occlusion is None:
        lp = spec.sensor.layer_p()
        return np.broadcast_to(lp[:, None, None], (len(lp),) + tuple(shape)).copy()
    return maps.detection_map(spec, occlusion, target)


def road_detection_map(spec: RobotSpec, shape: tuple[int, int], occlusion: Optional[OcclusionMap]) -> np.ndarray:
    """Per cell, shape (H, W): the chance a look by ``spec``'s sensor makes out a road node there
    (:func:`marsupial_search.interface.maps.road_detection_map`; 1 everywhere with no occlusion)."""
    if occlusion is None:
        return np.ones(tuple(shape))
    return maps.road_detection_map(spec, occlusion)


def road_observability(spec: RobotSpec, grid: GridSpec, occlusion: Optional[OcclusionMap],
                       xy: np.ndarray) -> np.ndarray:
    """Per point of ``xy`` (n, 2), a road node: the chance a look by ``spec``'s sensor sees whether
    it is blocked (or that a road is there): ``road_detection_map`` at its cell."""
    if occlusion is None:
        return np.ones(len(np.asarray(xy, dtype=float).reshape(-1, 2)))
    return maps.road_observability(spec, grid, occlusion, xy)
