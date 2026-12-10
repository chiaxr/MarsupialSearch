"""Synthetic scenario generator: urban street grids, vegetation, rural roads, highways.

``generate_scenario`` is two halves: ``build_world`` (steps 0-6 below: the ground truth) and
``assemble_scenario`` (step 7 on: what the robots get, and the target). With
``ScenarioConfig.map_dir`` the world is a real map read from a folder instead
(``map_dir.load_world``), and the same second half runs on it.

Terrain has three classes: URBAN, ROAD and VEGETATION (everything else, which the
UGV cannot drive on). Construction order:

0. With ``road_layout="backbone"``, a highway backbone across the map: hubs joined by a
   minimum spanning tree plus some loops, and a few roads off the map edge (its own random
   stream).
1. Urban areas: rotated rectangles, each with a jittered street grid (with a backbone, on
   its hubs where they have room).
2. Roadless regions: smoothed noise thresholded to ``roadless_fraction`` of the map,
   kept clear of urban areas. Only highways cross them, so they become large
   stretches of vegetation that a UGV cannot get close to.
3. Highways: the backbone, or (``road_layout="towns"``) a minimum spanning tree between
   urban centres, none with fewer than two towns.
4. Rural roads: random points outside towns and roadless regions, joined by a
   relative-neighbourhood graph (plus some Gabriel edges for loops). Optionally
   (``track_roads``), dead-end tracks off them (their own random stream).
5. Merge near-duplicate nodes, subdivide long edges, keep the largest component,
   and rasterise the roads; every remaining non-urban cell is VEGETATION.
6. Tree cover over vegetation (smooth noise, ``canopy_*``), part of it over the roads through
   it (``road_canopy``), and per town the building height over street width (``urban_canyon``):
   :class:`~.visibility.Occlusion`. It always sets the rendezvous points (below); with
   ``occlusion`` it also hides the target and the roads from the sensors (the simulator's only).
7. Optionally, a prior road map that differs from the true network (``MapMismatch``):
   stretches of road missing from the map (``road_unmapped_fraction``) and road nodes that
   cannot be traversed (``road_blocked_fraction`` of the mapped ones,
   ``road_unmapped_blocked_fraction`` of the missing ones). The robots are given the prior map.
   With ``occlusion``, roads under trees are more likely to be missing from it, and the trees
   cover a missing road more (``road_canopy_unmapped``). The map stays
   connected (``road_unmapped_mode``: the stretches left off are spread over the network, or
   the mapped roads are one network grown from a junction).
   Rendezvous points: the road nodes with open ground round them, where a UAV can dock and
   undock: no cell within ``rendezvous_clearance_m`` (nor the node's own) has tree cover over
   ``rendezvous_max_canopy`` or is in a town (buildings). Where those are too far apart
   (``rendezvous_guaranteed_spacing_m``), the trees round the clearest road node are cleared to
   make another, so every road node outside a town has one within half that by road, and never
   farther than the fleet's practical reach (``FleetConfig.rendezvous_reach``; the tree
   cover, and with ``occlusion`` what the sensors see, change only there). The mapped ones are marked in the
   prior map (``TraversabilityGraph.rendezvous``); a robot learns a missing one's when it looks
   at it (``MapMismatch.rendezvous``, ``TraversabilityUpdate.rendezvous``).
8. Optionally (``false_alarms``), what a UAV flying high mistakes for the target
   (:class:`~.false_alarms.FalseAlarms`, the simulator's only): transient clutter
   (``clutter_per_km2``) and decoys placed at random (``decoys_per_km2``), both weighted per
   terrain by the target class (``TargetVisibility.clutter``: parked cars in a town for a car),
   each decoy with its own likeness to the target (its mean detector score, ``decoy_score``).

Layers: without occlusion, a town cell's mass is split between the aerial layer (roofs, seen
from the air only: ``urban_aerial_fraction``) and the ground layer (street level); elsewhere
it is all shared. With occlusion, the split follows the target class (``TARGET_VISIBILITY``)
and the occlusion: outside towns, the canopy's share is in the ground layer (hidden from the
air), the rest shared; in a town, the class's share on roofs is aerial, its share in the open
shared, the rest street level (ground layer).

The UGV graph is the road network; the UAV graph is an 8-connected grid over the
whole map.

Prior (default ``prior_model="semantic"``): a lightweight proxy for LMPath
(Diller et al., 2026). LMPath asks a language model which context labels the target
object is found in (e.g. car -> road, parking lot), segments those labels in satellite
imagery, and normalises the summed masks. Here:

* the object -> labels lookup (``SEMANTIC_LABELS``) stands in for the language model;
  each label is a mask computed from the terrain and road graph (``label_mask``);
* the terrain map stands in for satellite segmentation, degraded by spatially
  correlated label errors (missed and spurious blobs) and a slight blur that mimics
  sliding-window mask averaging;
* ``H = sum of label masks / total``, mixed with an optional uniform floor (LMPath has
  none; a small floor keeps the Bayesian belief able to recover from missed labels).

The ground-truth target is placed uniformly at random on the *true* label cells
(not the degraded prior), restricted to cells a UGV can get within sensor range of
(otherwise the mission could never terminate). With a road-map mismatch, that is from a
mapped road the UGV can reach from its start without blocked nodes, so a mission can end
without the team finding any missing road; with ``target_confirmable_roads="all"``, from any
road it can reach on the true network, so the target may be by a road missing from the map
and only found by driving it. The prior (either model) is built from the road
map the robots are given: roads missing from it look like vegetation, there and in the
terrain the robots get (``Scenario.map_terrain``), though the target may be on one.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation, convolve, gaussian_filter
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree

from marsupial_search.core import (
    N_LAYERS,
    DockingSpec,
    EnergySpec,
    GridSpec,
    Layer,
    OcclusionType,
    RobotSpec,
    RobotType,
    SensorSpec,
    SightingScores,
    RendezvousReach,
    Terrain,
    TraversabilityGraph,
    rendezvous_reach,
)
from marsupial_search.controllers.sortie_planner import SortieConfig
from marsupial_search.interface import GROUND_ONLY, TargetClassSpec, VisibilitySplit
from marsupial_search.interface import maps

from .false_alarms import FalseAlarms
from .scenario import MapMismatch, RobotInit, Scenario
from .visibility import AIR, GROUND, Occlusion, detection_map, occlusion_map


UAV_IDS = ("uav0", "uav1")


@dataclass
class FleetConfig:
    """The marsupial team: one UGV (``ugv0``) and two UAVs that share its dock. ``uav0``
    starts docked on the UGV; ``uav1`` starts airborne, hovering over it. The UAVs share a
    speed and battery; ``uav_sensor_ranges`` gives a UAV its own sensor range (e.g. a UAV
    flying lower sees a smaller footprint). A UAV sees the shared and aerial layers on every
    look, and the ground layer (urban street level) with probability ``uav_ground_p_detect``
    per look (``uav_ground_p_detects`` per UAV). A UAV with the ``"ground"`` viewpoint
    (``uav_viewpoints``) flies at street level instead and sees what the UGV sees."""
    ugv_speed: float = 5.0
    ugv_energy: EnergySpec = field(default_factory=lambda: EnergySpec(capacity=250_000, idle_power=2.0, energy_per_m=1.0))
    ugv_sensor_range: float = 55.0
    uav_speed: float = 10.0
    uav_energy: EnergySpec = field(default_factory=lambda: EnergySpec(capacity=2_000, idle_power=1.0, energy_per_m=0.04))
    uav_sensor_range: float = 60.0
    uav_sensor_ranges: dict[str, float] = field(default_factory=dict)  # per UAV (uav0, uav1): overrides uav_sensor_range
    # UAV detection probability per look at urban street level (None: 0, unseen; with occlusion, 1:
    # the street canyon then sets the chance, sim.visibility)
    uav_ground_p_detect: Optional[float] = None
    uav_ground_p_detects: dict[str, float] = field(default_factory=dict)  # per UAV: overrides uav_ground_p_detect
    # per UAV: "air" (flies high: sees roofs, street level per uav_ground_p_detect) or "ground" (flies at
    # street level with a front-facing camera: sees what the UGV sees, sim.visibility)
    uav_viewpoints: dict[str, str] = field(default_factory=dict)

    def uav_range(self, rid: str) -> float:
        return self.uav_sensor_ranges.get(rid, self.uav_sensor_range)

    def uav_ground_p(self, rid: str, occlusion: bool = False) -> float:
        p = self.uav_ground_p_detects.get(rid, self.uav_ground_p_detect)
        return (1.0 if occlusion else 0.0) if p is None else p

    def uav_viewpoint(self, rid: str) -> str:
        return self.uav_viewpoints.get(rid, AIR)

    def rendezvous_reach(self) -> RendezvousReach:
        """How far by road a road node may lie from a rendezvous point (``core.rendezvous_reach``), with
        the controllers' default reserve and landing slack (``SortieConfig``: a map does not know its team)."""
        c = SortieConfig()
        return rendezvous_reach(self.ugv_speed, self.uav_speed, self.uav_energy, c.uav_reserve_fraction,
                                c.rendezvous_slack_s)


@dataclass
class ScenarioConfig:
    name: str = "synthetic"
    size_m: tuple[float, float] = (5000.0, 5000.0)
    cell_m: float = 25.0
    # urban
    n_urban: int = 3
    urban_half_size_m: tuple[float, float] = (300.0, 600.0)
    urban_street_spacing_m: float = 100.0
    urban_street_drop_prob: float = 0.08
    urban_aerial_fraction: float = 0.5  # share of urban cell mass visible from the air
    # roadless regions (vegetation that only highways cross)
    roadless_fraction: float = 0.3
    roadless_smoothing_m: float = 250.0
    roadless_urban_buffer_m: float = 150.0
    # roads
    n_rural_nodes: int = 70
    rural_min_spacing_m: float = 250.0
    rural_max_edge_m: float = 1200.0
    rural_gabriel_extra_prob: float = 0.3
    highway_point_spacing_m: float = 100.0
    highway_wiggle_m: float = 150.0
    road_merge_m: float = 20.0
    # "towns": highways are a minimum spanning tree between towns (none with fewer than two). "backbone": a
    # highway network is laid across the map first (hubs joined by a spanning tree plus some loops, and a few
    # roads off the map edge), towns sit on its hubs, and rural roads join it
    road_layout: str = "towns"
    backbone_hubs: int = 8  # backbone: hubs inside the map ...
    backbone_min_spacing_m: float = 1200.0  # ... at least this far apart
    backbone_exits: int = 3  # backbone: roads that leave the map, each from the hub nearest its edge point
    backbone_loop_prob: float = 0.3  # backbone: chance of each extra link (a Delaunay edge not in the tree) that makes a loop
    # dead-end tracks: each branches off a road (or an earlier track, so tracks fork) and wanders off into the
    # vegetation, stopping short of towns, roadless regions, the map edge and other roads
    track_roads: int = 0  # how many
    track_length_m: tuple[float, float] = (150.0, 600.0)  # each one's length drawn from this range
    track_clearance_m: float = 100.0  # how close a track may come to another road
    road_node_spacing_m: Optional[float] = None  # long road edges are split into nodes this far apart (None: the UGV sensor range)
    # road-map mismatch: the robots are given a prior road map that differs from the true network
    road_unmapped_fraction: float = 0.0  # share of road nodes missing from the map (whole stretches of road)
    road_blocked_fraction: float = 0.0  # share of mapped road nodes that cannot be traversed
    road_unmapped_blocked_fraction: float = 0.0  # share of unmapped road nodes that cannot be traversed
    road_cutoff_fraction: float = 0.0  # blocked nodes may cut off at most this share of the road nodes from the rest (0: never)
    # how the mapped roads stay connected: "spread" (random stretches are left off where the map stays connected
    # without them: the unmapped share stops near 0.45) or "grow" (the mapped roads are one network grown from
    # a random junction, stretch by stretch, until they hold the rest of the nodes: any share)
    road_unmapped_mode: str = "spread"
    # occlusion (sim.visibility): what hides the target and the roads from the sensors
    occlusion: bool = False  # False: nothing (a look detects with the sensor's own probability)
    canopy_mean: float = 0.4  # tree cover over vegetation: its mean ...
    canopy_spread: float = 0.3  # ... its spread (smooth noise, then clipped to [0, 1]) ...
    canopy_smoothing_m: float = 150.0  # ... and the scale it varies over
    road_canopy: float = 0.5  # a road through trees is covered by this share of their canopy
    # ... and a road missing from the map by this share (None: road_canopy): roads hidden under trees are
    # one reason roads are missing from a map made from the air
    road_canopy_unmapped: Optional[float] = None
    urban_canyon: tuple[float, float] = (0.5, 2.0)  # per town, drawn from this range: building height over street width
    ground_veg_occlusion: float = 0.3  # from the ground, trees hide a look with this share of their canopy
    # rendezvous points: road nodes with open ground round them, where a UAV can dock and undock (with or without occlusion)
    rendezvous_clearance_m: float = 25.0  # no cell within this of the node (nor its own) may have ...
    rendezvous_max_canopy: float = 0.1  # ... tree cover over this, or be in a town (buildings)
    # > 0: where open ground is too far apart, clear the trees round road nodes to make more: no road node outside
    # a town is then more than half this by road from a rendezvous point (along a road, one at least this often),
    # nor more than the fleet's practical reach (FleetConfig.rendezvous_reach().soft_m, 1450 m by default)
    rendezvous_guaranteed_spacing_m: float = 1000.0
    # false alarms (sim.false_alarms): what a UAV flying high mistakes for the target (never a ground look)
    false_alarms: bool = False  # False: a UAV sights only the target, exactly where it is
    clutter_per_km2: float = 0.5  # transient false sightings per km² per look ...
    decoys_per_km2: float = 0.5  # ... and things that look like the target from the air, per km² (both times the class's terrain weight)
    sighting_sigma_m: float = 15.0  # a high sighting's position error, std per axis
    # ... each sighting's detector score (core.SightingScores): sighted when above score_threshold; afresh each look
    score_threshold: float = 0.0
    score_noise: float = 1.0  # std of a score from look to look
    target_score: float = 1.2816  # the target's mean score: from the air, in view, it is sighted 9 times in 10
    decoy_score: float = 0.5  # each decoy's mean score (its likeness) is drawn once from N(this, decoy_score_spread²) ...
    decoy_score_spread: float = 0.5
    clutter_score: float = -1.0  # ... and each clutter sighting's from N(this, clutter_score_spread²)
    clutter_score_spread: float = 0.5
    # UAV grid
    uav_grid_spacing_m: Optional[float] = None  # None: √2 · the smallest UAV sensor range, the widest square grid whose footprints leave no gaps
    # prior
    prior_model: str = "semantic"  # "semantic" (LMPath-style) | "gaussian_mixture" | "map" (the map folder's prior.npy)
    target_object: str = "car"  # key into SEMANTIC_LABELS
    # True: the target lies within UGV sensor range of the roads the UGV can reach. False: anywhere the
    # target distribution allows, e.g. in a part of the road network blockages cut off, where only a
    # UAV can confirm it (SimConfig.confirm_by)
    target_ugv_confirmable: bool = True
    # ... with target_ugv_confirmable, within range of which roads: "mapped" (mapped ones, without the blocked
    # nodes) or "all" (any the UGV can reach on the true network: the target may be by a road missing from the map)
    target_confirmable_roads: str = "mapped"
    prior_labels: Optional[tuple[str, ...]] = None  # label names (see label_mask); overrides the object
    # Where the hidden target is, apart from the prior: {label: weight}. A cell's chance is the sum of the weights
    # of the true labels it carries (a cell with none: 0). None: uniform over the prior labels' true cells.
    target_label_weights: Optional[dict[str, float]] = None
    prior_segmentation_error: float = 0.1  # share of label area mislabelled (half missed, half spurious)
    prior_error_blob_m: float = 75.0  # spatial scale of segmentation errors
    prior_mask_blur_m: float = 25.0  # soft mask edges (sliding-window averaging)
    prior_background_weight: float = 0.02  # share of mass spread uniformly (LMPath: 0)
    # gaussian_mixture prior only
    n_prior_modes: int = 4
    prior_sigma_m: tuple[float, float] = (300.0, 900.0)
    prior_uniform_weight: float = 0.05
    fleet: FleetConfig = field(default_factory=FleetConfig)
    docking: DockingSpec = field(default_factory=DockingSpec)
    seed: int = 0
    target_seed: Optional[int] = None  # defaults to seed + 1
    # A real map: the folder that ``scripts/build_real_map.py`` wrote (None: a synthetic map). It sets the map's
    # size and cell size; the seed still draws the map errors, the fleet's start, false alarms and the target.
    map_dir: Optional[str] = None
    map_prior: Optional[str] = None  # with prior_model "map": priors/<this>.npy in the map folder (None: prior.npy)


# Stand-in for LMPath's language-model step: the context labels each object is found in.
@dataclass
class World:
    """A map before it becomes a scenario: the ground truth ``assemble_scenario`` builds the robots' road
    map, the rendezvous points, the layers, the prior, the fleet and the target on. ``build_world`` makes a
    synthetic one; ``map_dir.load_world`` reads a real one from a map folder."""

    grid: GridSpec
    size_m: tuple[float, float]  # the map's extent (the UAV grid spans it)
    terrain: np.ndarray  # the true terrain (Terrain codes)
    road: TraversabilityGraph  # the true road network
    cover: Occlusion  # tree cover and buildings: the rendezvous points, and with ``occlusion`` what hides things
    rng: np.random.Generator  # the main random stream as the build left it (the prior and the fleet draw from it)
    cities: list = field(default_factory=list)  # synthetic towns (centre, half size, rotation)
    labels: dict = field(default_factory=dict)  # more label masks by name (e.g. "parking"), for ``prior_labels``
    prior: Optional[np.ndarray] = None  # a prior made elsewhere (``prior_model="map"``)
    no_target: Optional[np.ndarray] = None  # cells the target cannot be in (water, ...): no label or prior there
    rendezvous_force: Optional[np.ndarray] = None  # (k, 2) road nodes that are rendezvous points whatever the cover
    rendezvous_ban: Optional[np.ndarray] = None  # (k, 2) road nodes that are not
    road_blocked: Optional[np.ndarray] = None  # (k, 2) road nodes on the robots' map that cannot be traversed
    meta: dict = field(default_factory=dict)  # added to the scenario's meta


SEMANTIC_LABELS: dict[str, tuple[str, ...]] = {
    "car": ("road", "urban"),
    "building": ("urban",),
    # On a road next to vegetation, or in vegetation a UGV could see from the nearest road node.
    "hiker": ("road_near_vegetation", "vegetation_near_road_node"),
}
LABELS = ("road", "urban", "vegetation", "road_near_vegetation", "vegetation_near_road_node")


@dataclass(frozen=True)
class TargetVisibility:
    """How a target class shows to the sensors, with ``occlusion`` (module docstring: layers)."""
    urban_roof: float  # in a town: share on roofs (seen from the air only)
    urban_open: float  # ... share in the open (seen from the air and the ground); the rest is at street level
    air_p: float  # per-look factor from the air
    ground_p: float  # per-look factor from the ground
    # with ``false_alarms``: how much there is to mistake for it from the air, per Terrain (road, vegetation, urban)
    clutter: tuple[float, float, float] = (1.0, 1.0, 1.0)


TARGET_VISIBILITY: dict[str, TargetVisibility] = {
    "car": TargetVisibility(urban_roof=0.0, urban_open=0.0, air_p=1.0, ground_p=1.0,  # on the street
                            clutter=(1.0, 0.1, 2.0)),  # other cars, parked ones in towns
    "building": TargetVisibility(urban_roof=0.0, urban_open=1.0, air_p=1.0, ground_p=1.0, clutter=(0.1, 0.1, 1.0)),
    "hiker": TargetVisibility(urban_roof=0.2, urban_open=0.0, air_p=0.8, ground_p=1.0,  # small from the air
                              clutter=(0.5, 1.0, 1.0)),  # rocks, stumps, people
}


def target_class(name: str) -> TargetClassSpec:
    """The target class ``name`` of ``TARGET_VISIBILITY`` as the interface's: in a town (buildings),
    ``urban_roof`` is seen from the air only, ``urban_open`` from both, the rest from the ground
    only; under trees, from the ground only."""
    tv = TARGET_VISIBILITY[name]
    town = VisibilitySplit(ground=1.0 - tv.urban_roof - tv.urban_open, air=tv.urban_roof, both=tv.urban_open)
    return TargetClassSpec(name, air_p=tv.air_p, ground_p=tv.ground_p, split={
        OcclusionType.TREE: GROUND_ONLY, OcclusionType.BUILDING: town, OcclusionType.OTHER: GROUND_ONLY})


def label_mask(label: str, grid: GridSpec, terrain: np.ndarray, road: TraversabilityGraph,
               ugv_sensor_range: float) -> np.ndarray:
    """Boolean (H, W) mask of the cells carrying a semantic label."""
    veg = terrain == int(Terrain.VEGETATION)
    if label in ("road", "urban", "vegetation"):
        return terrain == int(Terrain[label.upper()])
    if label == "road_near_vegetation":
        return (terrain == int(Terrain.ROAD)) & binary_dilation(veg, structure=np.ones((3, 3), bool))
    if label == "vegetation_near_road_node":
        X, Y = grid.cell_centers()
        d, _ = cKDTree(road.positions).query(np.stack([X.ravel(), Y.ravel()], axis=1))
        return veg & (d.reshape(grid.shape) <= ugv_sensor_range)
    raise ValueError(f"unknown label {label!r}; choose from {LABELS}")

# ------------------------------------------------------------------- helpers


def _sample_segment(p: np.ndarray, q: np.ndarray, step: float) -> np.ndarray:
    n = max(int(np.ceil(np.linalg.norm(q - p) / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return p[None] * (1 - t) + q[None] * t


def _road_cells(grid: GridSpec, road: TraversabilityGraph, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Row and column indices of the grid cells the edges of ``road`` pass through."""
    pts = [_sample_segment(road.positions[a], road.positions[b], step) for a, b in road.edges]
    return _cells_of(grid, np.concatenate(pts)) if pts else (np.zeros(0, int), np.zeros(0, int))


def _cells_of(grid: GridSpec, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.clip(((pts[:, 1] - grid.origin[1]) / grid.resolution).astype(int), 0, grid.rows - 1)
    c = np.clip(((pts[:, 0] - grid.origin[0]) / grid.resolution).astype(int), 0, grid.cols - 1)
    return r, c


class _RoadBuilder:
    def __init__(self):
        self.pos: list[np.ndarray] = []
        self.edges: list[tuple[int, int]] = []

    def add_node(self, p) -> int:
        self.pos.append(np.asarray(p, dtype=float))
        return len(self.pos) - 1

    def add_edge(self, a: int, b: int) -> None:
        if a != b:
            self.edges.append((a, b))


# ------------------------------------------------------------------ generator


def generate_scenario(cfg: Optional[ScenarioConfig] = None) -> Scenario:
    """A scenario: on a synthetic world (``build_world``), or with ``map_dir`` on a real map read from a
    map folder (``map_dir.load_world``, which also sets the size and cell size from the map)."""
    cfg = cfg or ScenarioConfig()
    for key in ("uav_sensor_ranges", "uav_ground_p_detects", "uav_viewpoints"):
        unknown = set(getattr(cfg.fleet, key)) - set(UAV_IDS)
        if unknown:
            raise ValueError(f"fleet.{key}: no UAV {sorted(unknown)}; the UAVs are {list(UAV_IDS)}")
    bad = {rid: v for rid, v in cfg.fleet.uav_viewpoints.items() if v not in (AIR, GROUND)}
    if bad:
        raise ValueError(f"fleet.uav_viewpoints: {bad}; a viewpoint is {AIR!r} or {GROUND!r}")
    if cfg.occlusion and cfg.target_object not in TARGET_VISIBILITY:
        raise ValueError(f"occlusion: no visibility for target_object {cfg.target_object!r}; "
                         f"known: {sorted(TARGET_VISIBILITY)}")
    if cfg.map_dir:
        from .map_dir import load_world

        world, cfg = load_world(cfg)
    else:
        world = build_world(cfg)
    return assemble_scenario(world, cfg)


def build_world(cfg: ScenarioConfig) -> World:
    """Steps 0-6 of the module docstring: a synthetic world (towns, roads, terrain, tree cover)."""
    if cfg.road_layout not in ("towns", "backbone"):
        raise ValueError(f"road_layout {cfg.road_layout!r}; choose 'towns' or 'backbone'")
    rng = np.random.default_rng(cfg.seed)
    W, H = cfg.size_m
    grid = GridSpec(origin=(0.0, 0.0), resolution=cfg.cell_m, shape=(int(round(H / cfg.cell_m)), int(round(W / cfg.cell_m))))
    X, Y = grid.cell_centers()
    terrain = np.full(grid.shape, int(Terrain.VEGETATION), dtype=np.int8)
    roads = _RoadBuilder()

    # 0. road backbone (its own random stream) ------------------------------
    brng = np.random.default_rng([cfg.seed, 5])
    hubs = _backbone_hubs(cfg, brng) if cfg.road_layout == "backbone" else np.zeros((0, 2))

    # 1. urban areas --------------------------------------------------------
    cities = []
    hmax = cfg.urban_half_size_m[1]
    margin = hmax + 200.0

    def town_fits(c) -> bool:
        return all(np.linalg.norm(c - o["center"]) > 2.2 * hmax for o in cities)

    free_hubs = list(brng.permutation(len(hubs)))
    for _ in range(cfg.n_urban):
        on_hub = next((i for i in free_hubs if (margin <= hubs[i]).all() and (hubs[i] <= [W - margin, H - margin]).all()
                       and town_fits(hubs[i])), None)
        if on_hub is not None:  # a backbone hub with room for a town
            free_hubs.remove(on_hub)
            c = hubs[on_hub]
        else:
            for _attempt in range(500):
                c = rng.uniform([margin, margin], [W - margin, H - margin])
                if town_fits(c):
                    break
            if len(hubs):  # the backbone reaches it too
                hubs = np.vstack([hubs, c])
        a, b = rng.uniform(*cfg.urban_half_size_m, size=2)
        th = rng.uniform(0, np.pi / 2)
        cities.append({"center": c, "half": (a, b), "theta": th})

    urban_mask = np.zeros(grid.shape, dtype=bool)
    street_nodes: list[list[int]] = []
    perimeter_nodes: list[int] = []
    s = cfg.urban_street_spacing_m
    for city in cities:
        (a, b), th, c = city["half"], city["theta"], city["center"]
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        du, dv = X - c[0], Y - c[1]
        u = du * np.cos(th) + dv * np.sin(th)
        v = -du * np.sin(th) + dv * np.cos(th)
        urban_mask |= (np.abs(u) <= a) & (np.abs(v) <= b)

        nu, nv = int(2 * a // s) + 1, int(2 * b // s) + 1
        us = np.linspace(-a, a, nu) if nu > 1 else np.array([0.0])
        vs = np.linspace(-b, b, nv) if nv > 1 else np.array([0.0])
        ids = np.zeros((nu, nv), dtype=int)
        mine = []
        for i, uu in enumerate(us):
            for j, vv in enumerate(vs):
                jitter = rng.normal(0, 0.06 * s, size=2)
                ids[i, j] = roads.add_node(c + R @ np.array([uu, vv]) + jitter)
                mine.append(ids[i, j])
                if i in (0, nu - 1) or j in (0, nv - 1):
                    perimeter_nodes.append(ids[i, j])
        for i in range(nu):
            for j in range(nv):
                for di, dj in ((1, 0), (0, 1)):
                    if i + di < nu and j + dj < nv and rng.random() >= cfg.urban_street_drop_prob:
                        roads.add_edge(ids[i, j], ids[i + di, j + dj])
        city["nodes"] = mine
        street_nodes.append(mine)
    terrain[urban_mask] = int(Terrain.URBAN)

    # 2. roadless regions ---------------------------------------------------
    noise = gaussian_filter(rng.standard_normal(grid.shape), sigma=cfg.roadless_smoothing_m / cfg.cell_m)
    buf = max(int(round(cfg.roadless_urban_buffer_m / cfg.cell_m)), 0)
    excluded = binary_dilation(urban_mask, iterations=buf) if buf else urban_mask.copy()
    avail = ~excluded
    roadless = np.zeros(grid.shape, dtype=bool)
    n_roadless = int(cfg.roadless_fraction * terrain.size)
    if n_roadless > 0 and avail.any():
        thresh = np.sort(noise[avail])[::-1][min(n_roadless, int(avail.sum())) - 1]
        roadless = avail & (noise >= thresh)

    # 3. highways: the backbone, or an MST between city centres ---------------
    highway_nodes: list[int] = []
    street_tree = cKDTree(np.array([roads.pos[n] for n in perimeter_nodes])) if perimeter_nodes else None
    if len(hubs):
        for p, q in _backbone_links(hubs, cfg, brng):
            _add_highway(roads, _highway_points(p, q, cfg, brng, pin_ends=True), grid, urban_mask, cfg,
                         street_tree, perimeter_nodes, highway_nodes)
    elif len(cities) > 1:
        centers = np.array([ci["center"] for ci in cities])
        D = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        mst = minimum_spanning_tree(D).tocoo()
        for ia, ib in zip(mst.row, mst.col):
            _add_highway(roads, _highway_points(centers[ia], centers[ib], cfg, rng), grid, urban_mask, cfg,
                         street_tree, perimeter_nodes, highway_nodes)

    highway_set = set(highway_nodes)

    # 4. rural roads --------------------------------------------------------
    open_cells = np.argwhere(~urban_mask & ~roadless)
    rural: list[np.ndarray] = []
    for _ in range(cfg.n_rural_nodes * 30):
        if len(rural) >= cfg.n_rural_nodes or len(open_cells) == 0:
            break
        rr, cc = open_cells[rng.integers(len(open_cells))]
        p = np.array(grid.cell_center(rr, cc)) + rng.uniform(-0.5, 0.5, 2) * cfg.cell_m
        if all(np.linalg.norm(p - o) >= cfg.rural_min_spacing_m for o in rural):
            rural.append(p)
    rural_ids = [roads.add_node(p) for p in rural]
    hub_ids = rural_ids + highway_nodes[::3] + perimeter_nodes
    hub_ids = list(dict.fromkeys(hub_ids))
    perim_set = set(perimeter_nodes)
    if len(hub_ids) >= 4:
        P = np.array([roads.pos[i] for i in hub_ids])
        tri = Delaunay(P)
        cand = set()
        for simplex in tri.simplices:
            for k in range(3):
                i, j = sorted((simplex[k], simplex[(k + 1) % 3]))
                cand.add((i, j))
        tree = cKDTree(P)
        for i, j in cand:
            gi, gj = hub_ids[i], hub_ids[j]
            if (gi in perim_set and gj in perim_set) or (gi in highway_set and gj in highway_set):
                continue
            p, q = P[i], P[j]
            d = np.linalg.norm(q - p)
            if d > cfg.rural_max_edge_m or d < 1e-6:
                continue
            seg = _sample_segment(p, q, cfg.cell_m / 2)
            interior = seg[(np.linalg.norm(seg - p, axis=1) > 40) & (np.linalg.norm(seg - q, axis=1) > 40)]
            if len(interior):
                r, c = _cells_of(grid, interior)
                if roadless[r, c].any() or urban_mask[r, c].any():
                    continue
            # Relative neighbourhood graph test (sparse, road-like) ...
            near = tree.query_ball_point(p, d)
            rng_ok = not any(
                k not in (i, j) and max(np.linalg.norm(P[k] - p), np.linalg.norm(P[k] - q)) < d for k in near
            )
            if not rng_ok:
                # ... with some extra Gabriel edges to create loops.
                mid = (p + q) / 2
                gab = [k for k in tree.query_ball_point(mid, d / 2 - 1e-6) if k not in (i, j)]
                if gab or rng.random() >= cfg.rural_gabriel_extra_prob:
                    continue
            roads.add_edge(gi, gj)

    # 4b. dead-end tracks (their own random stream: the rest of the map is unchanged)
    if cfg.track_roads > 0:
        _add_tracks(roads, grid, urban_mask | roadless, cfg, np.random.default_rng([cfg.seed, 6]))

    # 5. clean up -----------------------------------------------------------
    road_graph = _finalize_roads(roads, cfg)

    # Rasterise roads outside towns; everything else non-urban stays VEGETATION.
    r, c = _road_cells(grid, road_graph, cfg.cell_m / 4)
    keep = terrain[r, c] != int(Terrain.URBAN)
    terrain[r[keep], c[keep]] = int(Terrain.ROAD)

    # 6. tree cover and buildings (their own random stream: the rest of the map is unchanged); with occlusion,
    # also what hides the target and the roads from the sensors
    cover = _occlusion(cfg, grid, terrain, cities, np.random.default_rng([cfg.seed, 3]))
    return World(grid=grid, size_m=tuple(cfg.size_m), terrain=terrain, road=road_graph, cover=cover, rng=rng,
                 cities=cities)


def assemble_scenario(world: World, cfg: ScenarioConfig) -> Scenario:
    """Step 7 on of the module docstring: the robots' road map and its mismatch with the world, the
    rendezvous points, the layers, the prior, the fleet, false alarms and the target, on a world from
    ``build_world`` or a map folder."""
    grid, terrain, road_graph, cover, rng, cities = world.grid, world.terrain, world.road, world.cover, world.rng, world.cities
    occlusion = cover if cfg.occlusion else None

    # 7. the road map the robots get (its own random stream: the rest of the map is unchanged)
    full_road = road_graph
    road_graph, mismatch = _map_mismatch(full_road, cfg, np.random.default_rng([cfg.seed, 2]),
                                         None if occlusion is None else _at(grid, occlusion.canopy, full_road.positions),
                                         world.road_blocked)
    # what a UGV can drive without the missing roads
    reachable = road_graph.with_changes(blocked=[b for b in mismatch.blocked if b < road_graph.n_nodes])
    # The terrain as the robots know it, and the prior is built from: roads missing from the map look like vegetation.
    map_terrain = terrain
    if mismatch.new_nodes:
        mapped = np.zeros(grid.shape, dtype=bool)
        mapped[_road_cells(grid, road_graph, cfg.cell_m / 4)] = True
        map_terrain = terrain.copy()
        unmapped = (terrain == int(Terrain.ROAD)) & ~mapped
        map_terrain[unmapped] = int(Terrain.VEGETATION)
        if cfg.road_canopy_unmapped is not None:  # the trees cover a missing road more
            canopy = cover.canopy.copy()
            canopy[unmapped] = cfg.road_canopy_unmapped * _trees_round(canopy, terrain)[unmapped]
            cover = dataclasses.replace(cover, canopy=canopy)
            occlusion = cover if cfg.occlusion else None
    # rendezvous points, on the true network in the prior's numbering (the mapped nodes first)
    true_road = mismatch.apply(road_graph, blocked=False)
    cover = _clear_for_rendezvous(cfg, grid, terrain, cover, true_road)
    occlusion = cover if cfg.occlusion else None
    rendezvous = _rendezvous(cfg, grid, terrain, cover, true_road.positions)
    rendezvous = _rendezvous_overrides(rendezvous, true_road, world)
    n_mapped = road_graph.n_nodes
    road_graph = road_graph.with_changes(rendezvous=np.flatnonzero(rendezvous[:n_mapped]))
    mismatch = dataclasses.replace(mismatch, rendezvous=tuple(int(n) for n in n_mapped + np.flatnonzero(rendezvous[n_mapped:])))

    uav_graph = _grid_graph(world.size_m, uav_grid_spacing(cfg))

    # Layers, prior, target -------------------------------------------------
    layer_fractions = np.zeros((N_LAYERS,) + grid.shape)
    urban = terrain == int(Terrain.URBAN)
    if occlusion is None:
        layer_fractions[Layer.SHARED][~urban] = 1.0
        layer_fractions[Layer.AERIAL][urban] = cfg.urban_aerial_fraction
        layer_fractions[Layer.GROUND][urban] = 1.0 - cfg.urban_aerial_fraction
    else:
        layer_fractions = maps.layer_fractions(occlusion_map(terrain, occlusion), target_class(cfg.target_object))

    if cfg.prior_model in ("semantic", "map"):
        labels = cfg.prior_labels or SEMANTIC_LABELS[cfg.target_object]

        def labelled(terrain_, road_):
            out = np.logical_or.reduce([world.labels[lab] if lab in world.labels else
                                        label_mask(lab, grid, terrain_, road_, cfg.fleet.ugv_sensor_range)
                                        for lab in labels])
            return out if world.no_target is None else out & ~world.no_target

        truth = labelled(terrain, full_road)
        if not truth.any():
            raise ValueError(f"no cells carry any of the labels {labels} on this map")
        if cfg.prior_model == "semantic":
            known = labelled(map_terrain, road_graph) if map_terrain is not terrain else truth  # from the road map
            prior = _semantic_prior(grid, known, cfg, rng)
        else:  # a prior made elsewhere (the map folder's prior.npy); the target is still drawn from the true labels
            prior = _map_prior(world, cfg)
        if cfg.target_label_weights is None:
            target_dist = truth.astype(float)  # uniform over true label cells
        else:  # drawn apart from the prior's labels
            target_dist = np.zeros(grid.shape)
            for lab, w in cfg.target_label_weights.items():
                if w < 0:
                    raise ValueError(f"target_label_weights: {lab} has a negative weight")
                mask = world.labels[lab] if lab in world.labels else \
                    label_mask(lab, grid, terrain, full_road, cfg.fleet.ugv_sensor_range)
                target_dist += w * mask
            if world.no_target is not None:
                target_dist *= ~world.no_target
            if not target_dist.any():
                raise ValueError(f"target_label_weights {cfg.target_label_weights}: no cell carries a weighted label")
    elif cfg.target_label_weights is not None:
        raise ValueError("target_label_weights needs prior_model semantic or map")
    elif cfg.prior_model == "gaussian_mixture":
        prior = _gaussian_mixture_prior(grid, map_terrain, cfg, rng)
        truth, target_dist = None, prior if world.no_target is None else prior * ~world.no_target
    else:
        raise ValueError(f"unknown prior_model {cfg.prior_model!r}")

    robots, init = _make_fleet(cfg, reachable, terrain, grid, rng)
    # 8. false alarms (their own random stream: the rest of the map is unchanged)
    false_alarms = _false_alarms(cfg, grid, terrain, layer_fractions, np.random.default_rng([cfg.seed, 4])) \
        if cfg.false_alarms else None

    if cfg.target_confirmable_roads not in ("mapped", "all"):
        raise ValueError(f"target_confirmable_roads {cfg.target_confirmable_roads!r}; choose 'mapped' or 'all'")
    confirm_road = reachable if cfg.target_confirmable_roads == "mapped" else mismatch.apply(road_graph)
    confirm_mask = _confirmable_mask(grid, confirm_road, cfg.fleet.ugv_sensor_range, init["ugv0"].node)
    target_mask = confirm_mask if cfg.target_ugv_confirmable else np.ones(grid.shape, dtype=bool)
    if occlusion is not None and cfg.target_ugv_confirmable:  # per layer: also where the UGV's look can detect it
        target_mask = confirm_mask[None] & (detection_map(robots["ugv0"], terrain, occlusion) > 0)
    if not (target_dist * (target_mask if target_mask.ndim == 2 else target_mask.any(0))).any():
        raise ValueError("no cell is both a plausible target location and within UGV sensor range of a road")
    trng = np.random.default_rng(cfg.seed + 1 if cfg.target_seed is None else cfg.target_seed)
    target_xy, target_layer = sample_target(grid, target_dist, layer_fractions, target_mask, trng)

    meta = {
        "config": cfg,
        "confirmable_mask": confirm_mask,  # cells the UGV can get within sensor range of
        "confirmable_prior_mass": float(prior[confirm_mask].sum()),
        "target_mask": target_mask,  # where the target may be (confirmable_mask, or everywhere; with occlusion, per layer)
        "target_distribution": target_dist,  # what the hidden target is drawn from (x target_mask)
        "label_mask": truth,  # true semantic label cells (semantic prior only)
        "road_length_m": float(full_road.lengths.sum()),
        "road_unmapped_nodes": len(mismatch.new_nodes),
        "road_blocked_nodes": len(mismatch.blocked),
        "road_cutoff_nodes": int((~reachable.blocked & ~_main_part(reachable)).sum()),  # mapped, cut off by blocked ones
        "rendezvous_nodes": int(rendezvous.sum()),  # road nodes that are rendezvous points (mapped and missing)
        # what covers the ground (per cell), as the rendezvous points were chosen from: with occlusion, also what
        # hides the target and the roads (``Scenario.occlusion``)
        "tree_cover": cover.canopy,
        "building_canyon": cover.canyon,
        "rendezvous_mapped_nodes": int(rendezvous[:n_mapped].sum()),
        "cities": [{k: v for k, v in c.items() if k != "nodes"} for c in cities],
        "terrain_fractions": {t.name.lower(): float((terrain == int(t)).mean()) for t in Terrain},
        **world.meta,
    }
    return Scenario(
        name=f"{cfg.name}_s{cfg.seed}",
        grid=grid,
        terrain=terrain,
        layer_fractions=layer_fractions,
        prior=prior,
        graphs={RobotType.UGV: road_graph, RobotType.UAV: uav_graph},
        robots=robots,
        init=init,
        docking=cfg.docking,
        target_xy=target_xy,
        target_layer=target_layer,
        meta=meta,
        road_mismatch=mismatch,
        map_terrain=None if map_terrain is terrain else map_terrain,
        occlusion=occlusion,
        false_alarms=false_alarms,
    )


def _rendezvous_overrides(rendezvous: np.ndarray, road: TraversabilityGraph, world: World) -> np.ndarray:
    """``rendezvous`` (per node of ``road``) with the world's forced and banned rendezvous points (by position)."""
    out = rendezvous.copy()
    for xy, value in ((world.rendezvous_force, True), (world.rendezvous_ban, False)):
        if xy is not None and len(xy) and road.n_nodes:
            d, idx = cKDTree(road.positions).query(np.asarray(xy, dtype=float).reshape(-1, 2))
            out[idx[d < 1e-3]] = value
    return out


def _map_prior(world: World, cfg: ScenarioConfig) -> np.ndarray:
    """The world's own prior (``prior_model="map"``), with the uniform floor ``prior_background_weight``,
    none where the target cannot be, normalised."""
    if world.prior is None:
        raise ValueError("prior_model 'map' needs a prior in the map folder (prior.npy)")
    H = np.clip(np.asarray(world.prior, dtype=float), 0.0, None)
    if H.shape != world.grid.shape or not H.sum() > 0:
        raise ValueError(f"the map's prior has shape {H.shape} (the grid is {world.grid.shape}) and mass {H.sum():g}")
    prior = (1 - cfg.prior_background_weight) * H / H.sum() + cfg.prior_background_weight / H.size
    if world.no_target is not None:
        prior = prior * ~world.no_target
    return prior / prior.sum()


def road_node_spacing(cfg: ScenarioConfig) -> float:
    """Road node spacing: each node lies on the edge of the next one's UGV footprint."""
    return cfg.road_node_spacing_m or cfg.fleet.ugv_sensor_range


def uav_grid_spacing(cfg: ScenarioConfig) -> float:
    """UAV grid spacing: the footprints of a square grid's nodes just cover the plane (for every UAV)."""
    return cfg.uav_grid_spacing_m or np.sqrt(2.0) * min(cfg.fleet.uav_range(rid) for rid in UAV_IDS)


def _backbone_hubs(cfg: ScenarioConfig, rng) -> np.ndarray:
    """Up to ``backbone_hubs`` points at least ``backbone_min_spacing_m`` apart, 300 m or more
    inside the map."""
    W, H = cfg.size_m
    m = min(300.0, W / 4, H / 4)
    hubs: list[np.ndarray] = []
    for _ in range(cfg.backbone_hubs * 30):
        if len(hubs) >= cfg.backbone_hubs:
            break
        p = rng.uniform([m, m], [W - m, H - m])
        if all(np.linalg.norm(p - o) >= cfg.backbone_min_spacing_m for o in hubs):
            hubs.append(p)
    return np.array(hubs).reshape(-1, 2)


def _backbone_links(hubs: np.ndarray, cfg: ScenarioConfig, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """The backbone's links: a minimum spanning tree between the hubs; each Delaunay edge not in it,
    no longer than 1.5 times the tree's longest link, with chance ``backbone_loop_prob``; and
    ``backbone_exits`` roads from a random point on the map edge to the hub nearest it."""
    W, H = cfg.size_m
    links = []
    if len(hubs) > 1:
        D = np.linalg.norm(hubs[:, None] - hubs[None], axis=-1)
        mst = minimum_spanning_tree(D).tocoo()
        tree = {(min(a, b), max(a, b)) for a, b in zip(mst.row, mst.col)}
        links += [(hubs[a], hubs[b]) for a, b in sorted(tree)]
        longest = max(D[a, b] for a, b in tree)
        if len(hubs) >= 4:
            extra = set()
            for simplex in Delaunay(hubs).simplices:
                for k in range(3):
                    a, b = sorted((int(simplex[k]), int(simplex[(k + 1) % 3])))
                    extra.add((a, b))
            for a, b in sorted(extra - tree):
                if D[a, b] <= 1.5 * longest and rng.random() < cfg.backbone_loop_prob:
                    links.append((hubs[a], hubs[b]))
    for _ in range(cfg.backbone_exits if len(hubs) else 0):
        side, u = rng.integers(4), rng.uniform(0.1, 0.9)
        edge = np.array([(u * W, 0.0), (u * W, H), (0.0, u * H), (W, u * H)][side])
        links.append((edge, hubs[np.argmin(np.linalg.norm(hubs - edge, axis=1))]))
    return links


def _highway_points(p, q, cfg: ScenarioConfig, rng, pin_ends: bool = False) -> np.ndarray:
    """Points along a highway from ``p`` to ``q``, ``highway_point_spacing_m`` apart: a sine bow of up to
    ``highway_wiggle_m`` plus 10 m noise (``pin_ends``: none at the ends, so links meeting at a hub meet
    exactly)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = np.linalg.norm(q - p)
    n = max(int(L // cfg.highway_point_spacing_m), 2)
    t = np.linspace(0, 1, n + 1)
    normal = np.array([-(q - p)[1], (q - p)[0]]) / L
    amp = rng.uniform(-1, 1) * cfg.highway_wiggle_m
    noise = rng.normal(0, 10, size=t.shape)
    if pin_ends:
        noise[[0, -1]] = 0.0
    pts = p[None] * (1 - t[:, None]) + q[None] * t[:, None]
    return pts + normal[None] * (amp * np.sin(np.pi * t) + noise)[:, None]


def _add_highway(roads: _RoadBuilder, pts: np.ndarray, grid: GridSpec, urban_mask: np.ndarray, cfg: ScenarioConfig,
                 street_tree, perimeter_nodes: list[int], highway_nodes: list[int]) -> None:
    """Add a highway's points as a chain of road nodes, split into runs outside urban areas, each
    run's ends joined to the nearest town street within 3 point spacings."""
    r, c = _cells_of(grid, pts)
    outside = ~urban_mask[r, c]
    run: list[int] = []
    for k in range(len(pts) + 1):
        if k < len(pts) and outside[k]:
            run.append(k)
            continue
        if len(run) >= 1:
            ids = [roads.add_node(pts[k2]) for k2 in run]
            highway_nodes.extend(ids)
            for a_, b_ in zip(ids, ids[1:]):
                roads.add_edge(a_, b_)
            for end in (ids[0], ids[-1]) if street_tree is not None else ():
                d, j = street_tree.query(roads.pos[end])
                if d < 3 * cfg.highway_point_spacing_m:
                    roads.add_edge(end, perimeter_nodes[j])
        run = []


def _add_tracks(roads: _RoadBuilder, grid: GridSpec, keep_out: np.ndarray, cfg: ScenarioConfig, rng) -> None:
    """Add up to ``track_roads`` dead-end tracks. Each branches off a random point of the roads so
    far (earlier tracks too, so tracks fork) at 60 to 120 degrees to the road, and goes on in steps
    of the road node spacing, its heading wandering 20 degrees a step after the first, for a length drawn from
    ``track_length_m``. It ends early where its next step would leave the map, enter ``keep_out``
    (towns, roadless regions) or come within ``track_clearance_m`` of another road (near its start,
    within 0.8 times its distance from there); a track that ends before half its length, or
    before two steps, is dropped."""
    step = 0.99 * road_node_spacing(cfg)  # (just under it, so no step is split in two)
    W, H = cfg.size_m
    lo, hi = cfg.track_length_m
    clear = cfg.track_clearance_m
    pos = lambda: np.array(roads.pos)  # noqa: E731

    def samples():  # points every 10 m along every road so far
        P, E = pos(), np.array(roads.edges, dtype=int).reshape(-1, 2)
        pts = [_sample_segment(P[a], P[b], 10.0) for a, b in E]
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    added = 0
    for _ in range(cfg.track_roads * 10):
        if added >= cfg.track_roads or not roads.edges:
            break
        P, E = pos(), np.array(roads.edges, dtype=int)
        L = np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1)
        k = int(rng.choice(len(E), p=L / L.sum()))
        a, b = E[k]
        start = P[a] + rng.uniform(0.2, 0.8) * (P[b] - P[a])
        along = np.arctan2(*(P[b] - P[a])[::-1])
        heading = along + rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(60.0, 120.0))
        length = rng.uniform(lo, hi)
        tree = cKDTree(samples())
        pts = [start]
        while len(pts) * step <= length:
            if len(pts) > 1:
                heading += np.deg2rad(rng.normal(0.0, 20.0))
            q = pts[-1] + step * np.array([np.cos(heading), np.sin(heading)])
            if not (cfg.cell_m <= q[0] <= W - cfg.cell_m and cfg.cell_m <= q[1] <= H - cfg.cell_m):
                break
            seg = _sample_segment(pts[-1], q, cfg.cell_m / 2)[1:]
            r, c = _cells_of(grid, seg)
            if keep_out[r, c].any():
                break
            d = tree.query(seg)[0]
            if (d < np.minimum(clear, 0.8 * np.linalg.norm(seg - start, axis=1))).any():
                break
            pts.append(q)
        n_steps = len(pts) - 1
        if n_steps < 2 or n_steps * step < length / 2:
            continue
        s_id = roads.add_node(start)  # split the road it branches off
        roads.edges[k] = (int(a), s_id)
        roads.add_edge(s_id, int(b))
        prev = s_id
        for q in pts[1:]:
            cur = roads.add_node(q)
            roads.add_edge(prev, cur)
            prev = cur
        added += 1


def _finalize_roads(roads: _RoadBuilder, cfg: ScenarioConfig) -> TraversabilityGraph:
    pos = np.array(roads.pos)
    edges = np.array(roads.edges, dtype=int).reshape(-1, 2)

    # Merge nodes closer than road_merge_m (union-find).
    parent = np.arange(len(pos))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(pos).query_pairs(cfg.road_merge_m):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(len(pos))])
    uniq, remap = np.unique(roots, return_inverse=True)
    pos = pos[uniq]
    edges = remap[edges]
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.unique(np.sort(edges, axis=1), axis=0)

    # Subdivide long edges.
    new_pos = list(pos)
    new_edges = []
    for a, b in edges:
        L = np.linalg.norm(pos[b] - pos[a])
        n = int(np.ceil(L / road_node_spacing(cfg)))
        prev = a
        for k in range(1, n):
            new_pos.append(pos[a] + (pos[b] - pos[a]) * k / n)
            cur = len(new_pos) - 1
            new_edges.append((prev, cur))
            prev = cur
        new_edges.append((prev, b))
    pos = np.array(new_pos)
    edges = np.array(new_edges, dtype=int)

    # Keep the largest connected component.
    g = TraversabilityGraph(pos, edges)
    ncomp, labels = connected_components(g.csr, directed=False)
    if ncomp > 1:
        big = np.argmax(np.bincount(labels))
        keep = np.flatnonzero(labels == big)
        idx = -np.ones(len(pos), dtype=int)
        idx[keep] = np.arange(len(keep))
        e = idx[edges]
        e = e[(e >= 0).all(axis=1)]
        pos = pos[keep]
        edges = e
    return TraversabilityGraph(pos, edges, name="road")


def _road_chains(road: TraversabilityGraph) -> list[tuple[list[int], bool]]:
    """Stretches of road between junctions: (inner nodes, dead end), where a dead end's last inner
    node is the leaf it ends at. Only stretches with an inner node."""
    deg = np.diff(road.csr.indptr)
    chains, seen = [], set()
    for end in np.flatnonzero(deg > 2):
        for nb, _ in road.neighbors(int(end)):
            prev, cur, inner = int(end), nb, []
            while deg[cur] == 2 and cur != end:
                inner.append(cur)
                prev, cur = cur, next(n for n, _ in road.neighbors(cur) if n != prev)
            dead = bool(deg[cur] == 1)
            if dead:
                inner.append(cur)
            if inner and frozenset(inner) not in seen:
                seen.add(frozenset(inner))
                chains.append((inner, dead))
    return chains


def _grow_mapped(road: TraversabilityGraph, n_mapped: int, rng, canopy: Optional[np.ndarray] = None) -> np.ndarray:
    """Per node: is it mapped? One connected network grown from a random junction: each step maps
    a random stretch of road (``_road_chains``, or an edge between two junctions) that starts at a
    mapped node, with its far end, until at least ``n_mapped`` nodes are mapped. With ``canopy``
    (per road node), a stretch is picked less often the more trees cover it (weight 1 / (0.1 + its
    mean canopy)): a road under trees is harder to map from the air."""
    deg = np.diff(road.csr.indptr)
    links = []  # (nodes the stretch maps, the nodes it starts from)
    for inner, _ in _road_chains(road):
        ins = set(inner)
        ends = sorted({nb for i in inner for nb, _ in road.neighbors(i) if nb not in ins})
        links.append((list(inner) + ends, ends))
    for a, b in road.edges:
        if deg[a] != 2 and deg[b] != 2:  # two junctions (or dead ends) joined directly
            links.append(([int(a), int(b)], [int(a), int(b)]))
    by_node: dict[int, list[int]] = {}
    for k, (_, ends) in enumerate(links):
        for e in ends:
            by_node.setdefault(e, []).append(k)
    weight = np.ones(len(links)) if canopy is None else \
        np.array([1.0 / (0.1 + canopy[nodes].mean()) for nodes, _ in links])
    mapped = np.zeros(road.n_nodes, dtype=bool)
    starts = np.flatnonzero(deg > 2)
    if len(starts) == 0:
        starts = np.arange(road.n_nodes)
    mapped[rng.choice(starts)] = True
    frontier = set(by_node.get(int(np.flatnonzero(mapped)[0]), []))
    while mapped.sum() < n_mapped and frontier:
        cand = sorted(frontier)
        w = weight[cand]
        k = cand[rng.choice(len(cand), p=w / w.sum())]
        frontier.discard(k)
        new = [i for i in links[k][0] if not mapped[i]]
        mapped[new] = True
        for i in new:
            frontier.update(j for j in by_node.get(i, []) if not mapped[links[j][0]].all())
    return mapped


def _map_mismatch(road: TraversabilityGraph, cfg: ScenarioConfig, rng,
                  canopy: Optional[np.ndarray] = None,
                  blocked_xy: Optional[np.ndarray] = None) -> tuple[TraversabilityGraph, MapMismatch]:
    """Split the true road network into the prior map the robots get and its mismatch with the world.

    Unmapped: whole stretches of road between junctions (or out to a dead end) are left off the
    map, but never one that the map needs to stay connected; with ``road_unmapped_mode="grow"``,
    the mapped roads are instead grown from a random junction (``_grow_mapped``) and the rest is
    left off. Blocked: random mapped nodes whose loss leaves the map connected, so a blockage forces a detour but every other mapped node
    stays reachable; with ``road_cutoff_fraction``, as long as the nodes cut off from the
    largest part stay within that share of the nodes, on the map and on the ground. Then
    (``road_unmapped_blocked_fraction``) random unmapped nodes, as long as the nodes cut off on the
    ground stay within that share (none without it, but a dead end's last node). Mapped nodes
    keep their order; the unmapped ones get the indices after them. With ``canopy`` (per road
    node), a stretch is tried earlier the more trees cover it (weight 0.1 + its mean canopy):
    a road under trees is harder to map from the air. ``blocked_xy``: road nodes (by position) that
    are blocked whatever the draw (a real map's ``blocked`` edits); the random ones come on top."""
    n = road.n_nodes
    fixed = np.zeros(n, dtype=bool)
    if blocked_xy is not None and len(blocked_xy) and n:
        d, idx = cKDTree(road.positions).query(np.asarray(blocked_xy, dtype=float).reshape(-1, 2))
        fixed[idx[d < 1e-3]] = True
    hidden = np.zeros(n, dtype=bool)
    target = int(round(cfg.road_unmapped_fraction * n))
    if cfg.road_unmapped_mode not in ("spread", "grow"):
        raise ValueError(f"road_unmapped_mode {cfg.road_unmapped_mode!r}; choose 'spread' or 'grow'")
    if target > 0 and cfg.road_unmapped_mode == "grow":
        hidden = ~_grow_mapped(road, n - target, rng, canopy)
    elif target > 0:
        chains = _road_chains(road)
        if canopy is None:
            order = rng.permutation(len(chains))
        else:  # weighted random order (Efraimidis and Spirakis)
            w = np.array([0.1 + canopy[inner].mean() for inner, _ in chains])
            order = np.argsort(-rng.random(len(chains)) ** (1.0 / w))
        for k in order:
            if hidden.sum() >= target:
                break
            inner, dead = chains[k]
            if hidden[inner].any():
                continue
            hidden[inner] = True
            if not dead and road.with_changes(blocked=np.flatnonzero(hidden)).n_components() > 1 + hidden.sum():
                hidden[inner] = False  # it was the only road between two parts of the map
    mapped = np.flatnonzero(~hidden)
    n_blocked = int(round(cfg.road_blocked_fraction * len(mapped)))
    n_blocked_unmapped = int(round(cfg.road_unmapped_blocked_fraction * hidden.sum()))
    if not hidden.any() and n_blocked == 0 and not fixed.any():
        return road, MapMismatch()
    order = np.concatenate([mapped, np.flatnonzero(hidden)])
    index = np.empty(n, dtype=int)
    index[order] = np.arange(n)
    e = index[road.edges]
    prior = TraversabilityGraph(road.positions[mapped], e[(e < len(mapped)).all(axis=1)], name=road.name)
    full = TraversabilityGraph(road.positions[order], e).csr
    open_ = ~fixed[order]
    n_fixed = int(fixed.sum())
    cutoff_map, cutoff_full = cfg.road_cutoff_fraction * prior.n_nodes, cfg.road_cutoff_fraction * n
    for b in rng.permutation(prior.n_nodes) if n_blocked else []:
        if open_.sum() <= n - n_fixed - n_blocked:
            break
        if not open_[b]:
            continue  # blocked already
        open_[b] = False
        m = open_[:prior.n_nodes]
        if _cut_off(prior.csr[m][:, m]) > cutoff_map or _cut_off(full[open_][:, open_]) > cutoff_full:
            open_[b] = True  # the only way past it, on the map or on the ground (cutting off too much)
    n_mapped_blocked = int((~open_).sum())
    for b in rng.permutation(np.arange(prior.n_nodes, n)) if n_blocked_unmapped else []:
        if (~open_).sum() >= n_mapped_blocked + n_blocked_unmapped:
            break
        if not open_[b]:
            continue
        open_[b] = False
        if _cut_off(full[open_][:, open_]) > cutoff_full:
            open_[b] = True  # it would cut off too much of the road network
    return prior, MapMismatch(
        blocked=tuple(int(b) for b in np.flatnonzero(~open_)),
        new_nodes={int(index[h]): tuple(map(float, road.positions[h])) for h in np.flatnonzero(hidden)},
        new_edges=tuple((int(a), int(b)) for a, b in np.sort(e[(e >= len(mapped)).any(axis=1)], axis=1)),
    )


def _cut_off(csr) -> int:
    """Nodes outside the largest connected part of a graph."""
    if csr.shape[0] == 0:
        return 0
    _, comp = connected_components(csr, directed=False)
    return csr.shape[0] - int(np.bincount(comp).max())


def _main_part(road: TraversabilityGraph) -> np.ndarray:
    """Per node: is it in the largest connected part of the nodes that are not blocked?"""
    _, comp = connected_components(road.csr, directed=False)
    open_ = ~road.blocked
    return open_ & (comp == np.bincount(comp[open_]).argmax()) if open_.any() else open_


def _grid_graph(size_m: tuple[float, float], spacing: float) -> TraversabilityGraph:
    W, H = size_m

    def axis(L):  # centred so both map borders get the same margin
        n = int(np.ceil(L / spacing))
        return (L - (n - 1) * spacing) / 2 + spacing * np.arange(n)

    xs, ys = axis(W), axis(H)
    nx_, ny_ = len(xs), len(ys)
    XX, YY = np.meshgrid(xs, ys)
    pos = np.stack([XX.ravel(), YY.ravel()], axis=1)
    idx = np.arange(nx_ * ny_).reshape(ny_, nx_)
    edges = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), ny_ - max(0, dr)
        c0, c1 = max(0, -dc), nx_ - max(0, dc)
        a = idx[r0:r1, c0:c1]
        b = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        edges.append(np.stack([a.ravel(), b.ravel()], axis=1))
    return TraversabilityGraph(pos, np.concatenate(edges), name="uav_grid")


def _semantic_prior(grid: GridSpec, truth: np.ndarray, cfg: ScenarioConfig, rng) -> np.ndarray:
    """LMPath-style prior: the true label mask, imperfectly "segmented", then normalised."""
    seg = truth.astype(float)
    n_err = int(0.5 * cfg.prior_segmentation_error * truth.sum())
    if n_err > 0:
        # Spatially correlated errors: low-noise label blobs are missed, high-noise
        # background blobs are spuriously labelled.
        noise = gaussian_filter(rng.standard_normal(grid.shape), sigma=cfg.prior_error_blob_m / cfg.cell_m)
        lab, bg = noise[truth], noise[~truth]
        if n_err < lab.size:
            seg[truth & (noise < np.partition(lab, n_err)[n_err])] = 0.0
        if 0 < n_err < bg.size:
            seg[~truth & (noise > -np.partition(-bg, n_err)[n_err])] = 1.0
    if cfg.prior_mask_blur_m > 0:
        seg = gaussian_filter(seg, sigma=cfg.prior_mask_blur_m / cfg.cell_m)

    H = seg / seg.sum()
    prior = (1 - cfg.prior_background_weight) * H + cfg.prior_background_weight / H.size
    return prior / prior.sum()


def _gaussian_mixture_prior(grid: GridSpec, terrain: np.ndarray, cfg: ScenarioConfig, rng) -> np.ndarray:
    X, Y = grid.cell_centers()
    k = max(cfg.n_prior_modes, 1)
    centers = []
    for t in (Terrain.URBAN, Terrain.VEGETATION):
        cells = np.argwhere(terrain == int(t))
        if len(cells) and len(centers) < k:
            r, c = cells[rng.integers(len(cells))]
            centers.append(grid.cell_center(r, c))
    while len(centers) < k:
        centers.append((rng.uniform(0, cfg.size_m[0]), rng.uniform(0, cfg.size_m[1])))
    weights = rng.dirichlet(np.ones(k) * 2.0)
    prior = np.zeros(grid.shape)
    for (cx, cy), w in zip(centers, weights):
        sx, sy = rng.uniform(*cfg.prior_sigma_m, size=2)
        g = np.exp(-0.5 * (((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
        prior += w * g / g.sum()
    prior = (1 - cfg.prior_uniform_weight) * prior + cfg.prior_uniform_weight / prior.size
    return prior / prior.sum()


def _occlusion(cfg: ScenarioConfig, grid: GridSpec, terrain: np.ndarray, cities: list[dict], rng) -> Occlusion:
    """Tree cover over vegetation (smooth noise around ``canopy_mean``), a ``road_canopy`` share
    of the trees round a road over it, and per town a building height over street width drawn
    from ``urban_canyon`` (10 % noise per cell)."""
    veg, road, urban = (terrain == int(t) for t in (Terrain.VEGETATION, Terrain.ROAD, Terrain.URBAN))
    noise = gaussian_filter(rng.standard_normal(grid.shape), sigma=cfg.canopy_smoothing_m / cfg.cell_m)
    noise = (noise - noise.mean()) / max(noise.std(), 1e-12)
    trees = np.clip(cfg.canopy_mean + cfg.canopy_spread * noise, 0.0, 1.0)
    canopy = np.where(veg, trees, 0.0)
    if road.any():
        canopy[road] = cfg.road_canopy * _trees_round(canopy, terrain)[road]
    canyon = np.zeros(grid.shape)
    if urban.any() and cities:
        X, Y = grid.cell_centers()
        centres = np.array([c["center"] for c in cities])
        ratio = rng.uniform(*cfg.urban_canyon, size=len(cities))
        nearest = np.argmin(np.hypot(X[..., None] - centres[:, 0], Y[..., None] - centres[:, 1]), axis=-1)
        jitter = 1.0 + 0.1 * rng.standard_normal(grid.shape)
        canyon = np.where(urban, np.maximum(ratio[nearest] * jitter, 0.0), 0.0)
    tv = TARGET_VISIBILITY.get(cfg.target_object, TargetVisibility(0.0, 0.0, 1.0, 1.0))
    return Occlusion(canopy=canopy, canyon=canyon, ground_veg_occlusion=cfg.ground_veg_occlusion,
                     air_p=tv.air_p, ground_p=tv.ground_p)


def _rendezvous(cfg: ScenarioConfig, grid: GridSpec, terrain: np.ndarray, cover: Occlusion,
                xy: np.ndarray) -> np.ndarray:
    """Per road node at ``xy`` (n, 2): whether it is a rendezvous point, open ground where a UAV can
    dock and undock. No cell within ``rendezvous_clearance_m`` of it (nor its own) has tree cover over
    ``rendezvous_max_canopy`` or is in a town (buildings)."""
    closed = (cover.canopy > cfg.rendezvous_max_canopy) | (terrain == int(Terrain.URBAN))
    X, Y = grid.cell_centers()
    near = cKDTree(np.c_[X.ravel(), Y.ravel()]).query_ball_point(xy, cfg.rendezvous_clearance_m)
    flat = closed.ravel()
    own = _at(grid, closed, xy)
    return np.array([not o and not flat[js].any() for o, js in zip(own, near)], dtype=bool)


def _clear_for_rendezvous(cfg: ScenarioConfig, grid: GridSpec, terrain: np.ndarray, cover: Occlusion,
                          road: TraversabilityGraph) -> Occlusion:
    """``cover`` with the trees cleared round road nodes (``rendezvous_clearance_m``, its own cell too),
    so that every road node outside a town is within half of ``rendezvous_guaranteed_spacing_m``
    by road of a rendezvous point (``_rendezvous``), and never farther than the team's practical reach
    (``FleetConfig.rendezvous_reach().soft_m``). Greedy: the road node farthest from one
    gets the clearest node (least tree cover round it; then the nearest) within that of it,
    leaving out nodes with a town cell round them. Unchanged if the spacing is 0 or already kept."""
    half = min(cfg.rendezvous_guaranteed_spacing_m / 2.0, cfg.fleet.rendezvous_reach().soft_m)
    if half <= 0 or road.n_nodes == 0:
        return cover
    X, Y = grid.cell_centers()
    near = cKDTree(np.c_[X.ravel(), Y.ravel()]).query_ball_point(road.positions, cfg.rendezvous_clearance_m)
    r, c = _cells_of(grid, road.positions)
    cells = [np.unique(np.r_[js, ri * grid.cols + ci]).astype(int) for js, ri, ci in zip(near, r, c)]
    town = (terrain == int(Terrain.URBAN)).ravel()
    canopy = cover.canopy.ravel().copy()
    in_town = np.array([town[js].any() for js in cells])
    rv = _rendezvous(cfg, grid, terrain, cover, road.positions)
    d = dijkstra(road.csr, directed=False, indices=np.flatnonzero(rv), min_only=True) if rv.any() \
        else np.full(road.n_nodes, np.inf)
    d[in_town] = 0.0  # (towns have none)
    while (d > half).any():
        u = int(np.argmax(d))
        du = dijkstra(road.csr, directed=False, indices=u, limit=half)
        cand = np.flatnonzero(np.isfinite(du) & ~in_town)
        if not len(cand):  # (only town nodes near it)
            d[u] = 0.0
            continue
        worst = np.array([canopy[cells[n]].max() for n in cand])
        pick = int(cand[np.lexsort((du[cand], worst))[0]])
        canopy[cells[pick]] = 0.0
        d = np.minimum(d, dijkstra(road.csr, directed=False, indices=pick))
    if np.array_equal(canopy, cover.canopy.ravel()):
        return cover
    return dataclasses.replace(cover, canopy=canopy.reshape(cover.canopy.shape))


def _trees_round(canopy: np.ndarray, terrain: np.ndarray) -> np.ndarray:
    """Per cell: the tree cover of the vegetation cells round it (3 x 3), averaged."""
    veg = terrain == int(Terrain.VEGETATION)
    k = np.ones((3, 3))
    return convolve(np.where(veg, canopy, 0.0), k, mode="nearest") / \
        np.maximum(convolve(veg.astype(float), k, mode="nearest"), 1e-12)


def _false_alarms(cfg: ScenarioConfig, grid: GridSpec, terrain: np.ndarray, layer_fractions: np.ndarray,
                  rng) -> FalseAlarms:
    """Clutter and decoy densities (per km², times the target class's weight for each terrain),
    and the decoys: a Poisson count per cell, uniform in it, each in a layer drawn as the
    target's would be."""
    tv = TARGET_VISIBILITY.get(cfg.target_object, TargetVisibility(0.0, 0.0, 1.0, 1.0))
    weight = np.asarray(tv.clutter, dtype=float)[terrain]
    clutter, density = cfg.clutter_per_km2 * 1e-6 * weight, cfg.decoys_per_km2 * 1e-6 * weight
    n = rng.poisson(density * cfg.cell_m ** 2)
    rr, cc = np.nonzero(n)
    rr, cc = np.repeat(rr, n[rr, cc]), np.repeat(cc, n[rr, cc])
    X, Y = grid.cell_centers()
    xy = np.stack([X[rr, cc], Y[rr, cc]], axis=1) + rng.uniform(-0.5, 0.5, (len(rr), 2)) * cfg.cell_m
    lf = layer_fractions[:, rr, cc].T
    cum = np.cumsum(lf / np.maximum(lf.sum(1, keepdims=True), 1e-300), axis=1)
    layers = np.minimum((rng.random((len(rr), 1)) > cum).sum(1), N_LAYERS - 1)
    scores = SightingScores(threshold=cfg.score_threshold, noise=cfg.score_noise, target=cfg.target_score,
                            decoy=cfg.decoy_score, decoy_spread=cfg.decoy_score_spread, clutter=cfg.clutter_score,
                            clutter_spread=cfg.clutter_score_spread)
    likeness = rng.normal(cfg.decoy_score, cfg.decoy_score_spread, len(rr))
    return FalseAlarms(clutter=clutter, decoy_density=density, decoys=xy.reshape(-1, 2), decoy_layers=layers,
                       decoy_scores=likeness, sigma_m=cfg.sighting_sigma_m, scores=scores)


def _at(grid: GridSpec, field_: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The values of a per-cell ``field_`` at points ``xy`` (n, 2)."""
    r, c = _cells_of(grid, np.asarray(xy, dtype=float).reshape(-1, 2))
    return field_[r, c]


def _confirmable_mask(grid: GridSpec, road: TraversabilityGraph, sensor_range: float,
                      start: Optional[int] = None) -> np.ndarray:
    """Cells whose centre a UGV driving the road network (from ``start``, if given) can get in sensor range of."""
    keep = ~road.blocked
    if start is not None:
        _, comp = connected_components(road.csr, directed=False)
        keep &= comp == comp[start]
    pts = [road.positions[keep]]
    for a, b in road.edges[keep[road.edges[:, 0]]]:
        pts.append(_sample_segment(road.positions[a], road.positions[b], 10.0)[1:-1])
    tree = cKDTree(np.concatenate(pts))
    X, Y = grid.cell_centers()
    d, _ = tree.query(np.stack([X.ravel(), Y.ravel()], axis=1), distance_upper_bound=sensor_range + 1e-6)
    return (d <= sensor_range).reshape(grid.shape)


def sample_target(grid, dist, layer_fractions, mask, rng) -> tuple[tuple[float, float], Layer]:
    """Draw a target cell from ``dist`` restricted to ``mask`` ((H, W), or per layer (N_LAYERS, H,
    W)), then its visibility layer."""
    if mask.ndim == 3:  # a cell by the share of its layers allowed, then a layer among those
        lf_all = layer_fractions / np.maximum(layer_fractions.sum(0, keepdims=True), 1e-300)
        layer_fractions = layer_fractions * mask
        mask = (lf_all * mask).sum(0)
    p = (dist * mask).ravel()
    idx = rng.choice(p.size, p=p / p.sum())
    r, c = divmod(int(idx), grid.cols)
    lf = layer_fractions[:, r, c]
    layer = Layer(int(rng.choice(N_LAYERS, p=lf / lf.sum())))
    return grid.cell_center(r, c), layer


def _make_fleet(cfg: ScenarioConfig, road: TraversabilityGraph, terrain, grid, rng):
    f = cfg.fleet
    # Depot: a random non-urban road node that is not blocked (nor cut off by blocked ones).
    r, c = _cells_of(grid, road.positions)
    rural = np.flatnonzero((terrain[r, c] != int(Terrain.URBAN)) & _main_part(road))
    depot = int(rng.choice(rural)) if len(rural) else 0
    ugv_sensor = SensorSpec(range_m=f.ugv_sensor_range, visible_layers=(Layer.SHARED, Layer.GROUND))
    robots = {"ugv0": RobotSpec("ugv0", RobotType.UGV, f.ugv_speed, f.ugv_energy, ugv_sensor)}
    for rid in UAV_IDS:
        if f.uav_viewpoint(rid) == GROUND:  # at street level: as the UGV sees
            uav_sensor = SensorSpec(range_m=f.uav_range(rid), visible_layers=(Layer.SHARED, Layer.GROUND),
                                    viewpoint=GROUND)
            robots[rid] = RobotSpec(rid, RobotType.UAV, f.uav_speed, f.uav_energy, uav_sensor)
            continue
        q = f.uav_ground_p(rid, cfg.occlusion)
        ground = ((Layer.GROUND, q),) if q > 0 else ()
        uav_sensor = SensorSpec(range_m=f.uav_range(rid), visible_layers=(Layer.SHARED, Layer.AERIAL),
                                layer_p_detect=ground)
        robots[rid] = RobotSpec(rid, RobotType.UAV, f.uav_speed, f.uav_energy, uav_sensor)
    init = {"ugv0": RobotInit(node=depot), "uav0": RobotInit(docked_on="ugv0"),
            "uav1": RobotInit(position=tuple(road.positions[depot]))}  # the dock takes one UAV at a time
    return robots, init


def resample_target(scenario: Scenario, rng) -> Scenario:
    """Copy of ``scenario`` with a new hidden target drawn the same way the generator does."""
    m = scenario.meta
    xy, layer = sample_target(scenario.grid, m["target_distribution"], scenario.layer_fractions,
                              m.get("target_mask", m["confirmable_mask"]), rng)
    return scenario.with_target(xy, layer)
