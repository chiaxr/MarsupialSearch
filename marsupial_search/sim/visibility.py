"""What occlusion lets a sensor see: per cell, the chance a look detects the target, and per road
node, the chance a look sees whether it is blocked.

Simulator-side: the robots never get the occlusion. The simulator gives each robot its
:func:`detection_map` (``MissionSetup.detection``) to plan with, applies looks with it, and
reports the road nodes a look could not make out (``TraversabilityUpdate.hidden``).

A sensor looks from one of two *viewpoints*: ``"air"`` (a UAV flying high: it sees down onto
roofs and open ground, into a street only from near overhead, and nothing under the canopy)
or ``"ground"`` (the UGV, or a UAV flying at street level with a front-facing camera: it sees
street level and under the canopy, through the trees with some loss, but never onto a roof).

:class:`Occlusion` holds what hides things, per cell (ground truth). Persistent
occlusion (the target under a tree, on a roof, at street level) is in the belief's layers: the
generator splits each cell's mass across them from the occlusion and the target class. What
varies from look to look is here:

* from the air, street level (``Layer.GROUND`` in a town) is seen on a pass with probability
  ``min(1, 1 / (2 · canyon))``: the share of a 45° camera's footprint from which the street
  floor clears the buildings either side (half a street width over the building height, per
  metre of altitude). It does not depend on the altitude, as the footprint grows with it.
  Outside towns, ``Layer.GROUND`` is what the canopy hides: never seen from the air;
* from the ground, the trees in a cell hide it with probability ``ground_veg_occlusion ·
  canopy``;
* the target class scales each look by ``air_p`` or ``ground_p`` (a person is harder to make
  out from the air than a car);
* a road node is seen from the air with probability ``1 - canopy`` (times the street term in a
  town), and always from the ground.

Each times the sensor's own per-look probability (:meth:`SensorSpec.layer_p`). With no
occlusion (``None``), a look detects with ``layer_p()`` alone, everywhere.

The rules themselves are the deployment's (:mod:`marsupial_search.interface.maps`, on an
:class:`~marsupial_search.interface.OcclusionMap`). This module converts the simulator's ground
truth to that form (:func:`occlusion_map`: a town cell is a building with degree
``1 - min(1, 1 / (2 · canyon))``, any other a tree with degree ``canopy``) and calls them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from marsupial_search.core import GridSpec, OcclusionType, RobotSpec, Terrain
from marsupial_search.interface import OcclusionMap
from marsupial_search.interface import maps
from marsupial_search.interface.maps import AIR, GROUND, viewpoint

__all__ = ["AIR", "GROUND", "Occlusion", "viewpoint", "street_visibility", "occlusion_map", "detection_map",
           "road_detection_map", "road_observability"]


@dataclass(frozen=True)
class Occlusion:
    """What hides the target and the roads, per cell (ground truth)."""

    canopy: np.ndarray  # (H, W) tree cover in [0, 1]
    canyon: np.ndarray  # (H, W) in towns: building height over street width (0 elsewhere)
    ground_veg_occlusion: float = 0.0  # from the ground, the trees hide this share of the canopy
    air_p: float = 1.0  # the target class: per-look factor from the air ...
    ground_p: float = 1.0  # ... and from the ground


def street_visibility(canyon: np.ndarray) -> np.ndarray:
    """From the air: the chance a pass sees street level, per cell (1 where ``canyon`` is 0)."""
    return np.minimum(1.0, 1.0 / np.maximum(2.0 * np.asarray(canyon, dtype=float), 1e-12))


def occlusion_map(terrain: np.ndarray, occlusion: Occlusion) -> OcclusionMap:
    """The simulator's occlusion as the interface's (interfaces.md §1.1): town cells are
    ``BUILDING`` with degree ``1 - street_visibility(canyon)``; every other cell is ``TREE`` with
    degree ``canopy``. Towns hold no trees (the generator and map folders keep canopy 0 there)."""
    town = np.asarray(terrain) == int(Terrain.URBAN)
    if occlusion.canopy[town].any():
        raise ValueError("occlusion: tree cover in a town cell; one occluder per cell (TODO.md §9, mixed cells)")
    degree = np.where(town, 1.0 - street_visibility(occlusion.canyon), occlusion.canopy)
    kind = np.where(town, int(OcclusionType.BUILDING), int(OcclusionType.TREE))
    return OcclusionMap(degree, kind)


def detection_map(spec: RobotSpec, terrain: np.ndarray, occlusion: Optional[Occlusion]) -> np.ndarray:
    """Per layer and cell, shape (N_LAYERS, H, W): the chance a look by ``spec``'s sensor detects
    a target there (:func:`marsupial_search.interface.maps.detection_map`). With no occlusion, the
    sensor's own ``layer_p()`` everywhere."""
    if occlusion is None:
        lp = spec.sensor.layer_p()
        return np.broadcast_to(lp[:, None, None], (len(lp),) + terrain.shape).copy()
    return maps.detection_map(spec, occlusion_map(terrain, occlusion), air_p=occlusion.air_p,
                              ground_p=occlusion.ground_p, ground_veg_occlusion=occlusion.ground_veg_occlusion)


def road_detection_map(spec: RobotSpec, terrain: np.ndarray, occlusion: Optional[Occlusion]) -> np.ndarray:
    """Per cell, shape (H, W): the chance a look by ``spec``'s sensor makes out a road node there
    (:func:`marsupial_search.interface.maps.road_detection_map`; 1 everywhere with no occlusion)."""
    if occlusion is None:
        return np.ones(terrain.shape)
    return maps.road_detection_map(spec, occlusion_map(terrain, occlusion))


def road_observability(spec: RobotSpec, grid: GridSpec, terrain: np.ndarray, occlusion: Optional[Occlusion],
                       xy: np.ndarray) -> np.ndarray:
    """Per point of ``xy`` (n, 2), a road node: the chance a look by ``spec``'s sensor sees whether
    it is blocked (or that a road is there): ``road_detection_map`` at its cell."""
    if occlusion is None:
        return np.ones(len(np.asarray(xy, dtype=float).reshape(-1, 2)))
    return maps.road_observability(spec, grid, occlusion_map(terrain, occlusion), xy)
