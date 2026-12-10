"""The occlusion model of parameters.md (*Occlusion model*, *False-sighting model*) reproduces what
the simulator computed before its builders moved to ``marsupial_search.interface.maps`` (TODO.md §3, §8).

The simulator stores occlusion as tree cover (``canopy``), a street canyon ratio (``canyon``) and a
town mask (``terrain == URBAN``), and the target class's split in towns as
``TargetVisibility.urban_roof`` / ``urban_open``. The deployment interface (interfaces.md §1.1)
takes an occlusion map instead: per cell a degree ``o`` in [0, 1] and an occluder type (tree,
building, other), plus a visibility split per target class and occluder type.

The simulator now converts its maps to that form and builds the layer fractions, every robot's
detection map (with the detector's recall), the road visibility and the false-sighting model with
the interface's builders. Each is checked three ways on generated maps:

* against ``_legacy_*``: the simulator's own formulas before the move (commit c575387), frozen
  here verbatim on canopy, canyon and the town mask. This is what guarantees the move did not
  change the simulator's results (to rounding: a town's street term goes through 1 - (1 - s));
* against ``_ref_*``: the rules of parameters.md written out once, independently of the code;
* the test's own conversion against the scenario's occlusion map (``Scenario.occlusion``).

The mission-level check is ``scripts/regression_diff.py`` (TODO.md §8).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from marsupial_search.core import N_LAYERS, Layer, OcclusionType, RobotType, Terrain
from marsupial_search.interface import TARGET_CLASSES
from marsupial_search.sim import SimConfig, generate_scenario
from marsupial_search.sim.false_alarms import sights_wrongly
from marsupial_search.sim.scenario_bases import small
from marsupial_search.sim.simulator import confirmers_of, robot_sensing
from marsupial_search.sim.visibility import AIR, road_detection_map, viewpoint

S, A, G = int(Layer.SHARED), int(Layer.AERIAL), int(Layer.GROUND)

TREE, BUILDING, OTHER = (int(t) for t in OcclusionType)
GROUND_VEG_OCCLUSION = 0.3  # k: a sensor's, the same for every ground viewpoint today


# ---------------------------------------------------------------- conversion
def convert(terrain: np.ndarray, canopy: np.ndarray, canyon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The simulator's occlusion as (degree, occlusion_type), per TODO.md §2: town cells are
    ``BUILDING`` with o = 1 - min(1, 1 / (2 canyon)); every other cell is ``TREE`` with o = canopy."""
    town = terrain == int(Terrain.URBAN)
    street = np.minimum(1.0, 1.0 / np.maximum(2.0 * canyon, 1e-12))
    degree = np.where(town, 1.0 - street, canopy)
    kind = np.where(town, BUILDING, TREE)
    return degree, kind


# ------------------------------------------------------- parameters.md rules
def _split_maps(kind: np.ndarray, target: str) -> np.ndarray:
    """(3, H, W): the split (ground, air, both) for each cell's occluder type, from the interface's
    default target classes (so this also checks those defaults against the simulator)."""
    out = np.zeros((3,) + kind.shape)
    for t, s in TARGET_CLASSES[target].split.items():
        out[:, kind == t] = np.array([s.ground, s.air, s.both])[:, None]
    return out


def _ref_layer_fractions(degree, kind, target):
    """Tree and other: the open part, plus ``o`` times the split. Building: the split directly."""
    s_ground, s_air, s_both = _split_maps(kind, target)
    lf = np.zeros((N_LAYERS,) + degree.shape)
    permanent = kind != BUILDING
    lf[S] = np.where(permanent, (1.0 - degree) + degree * s_both, s_both)
    lf[A] = np.where(permanent, degree * s_air, s_air)
    lf[G] = np.where(permanent, degree * s_ground, s_ground)
    return lf


def _v_air(degree, kind):
    """From the air, the chance a look sees beneath the occluder: 0 under tree and other, 1 - o
    under a building."""
    return np.where(kind == BUILDING, 1.0 - degree, 0.0)


def _v_ground(degree, kind, k):
    """From the ground, the chance a look sees past it: 1 - k o under a tree, 1 otherwise."""
    return np.where(kind == TREE, 1.0 - k * degree, 1.0)


def _ref_detection(spec, degree, kind, target, recall):
    """(N_LAYERS, H, W). From the air: p a r on SHARED and AERIAL, times v_air on GROUND. From the
    ground: p_l g v_ground (AERIAL is 0 through the sensor's own ``layer_p``)."""
    air_p, ground_p = TARGET_CLASSES[target].air_p, TARGET_CLASSES[target].ground_p
    p = np.broadcast_to(spec.sensor.layer_p()[:, None, None], (N_LAYERS,) + degree.shape).copy()
    if viewpoint(spec) == AIR:
        p *= air_p * recall
        p[G] *= _v_air(degree, kind)
    else:
        p *= ground_p * _v_ground(degree, kind, GROUND_VEG_OCCLUSION)
    return p


def _ref_road_detection(spec, degree):
    """Road node made out: from the air 1 - o for every type, from the ground always."""
    return 1.0 - degree if viewpoint(spec) == AIR else np.ones(degree.shape)


def _ref_sighting_maps(lf, detection, density, clutter, recall, decoy_recall):
    """(false_alarms, decoys) per cell: inView = sum_l lambda_l d_l / r_T, decoys = rho inView r_D,
    false_alarms = clutter + decoys."""
    lf = lf / np.maximum(lf.sum(0, keepdims=True), 1e-300)
    in_view = (lf * detection).sum(0) / recall
    decoys = density * in_view * decoy_recall
    return clutter + decoys, decoys


# ------------------------------------------- the simulator's formulas, frozen
# Verbatim from sim/generator.py, sim/visibility.py and sim/false_alarms.py at commit c575387, on the
# simulator's representation then: tree cover, canyon ratio, and per class TargetVisibility
# (urban_roof, urban_open, air_p, ground_p), frozen here as it was.
_LEGACY_TARGET_VISIBILITY = {
    "car": SimpleNamespace(urban_roof=0.0, urban_open=0.0, air_p=1.0, ground_p=1.0),
    "building": SimpleNamespace(urban_roof=0.0, urban_open=1.0, air_p=1.0, ground_p=1.0),
    "hiker": SimpleNamespace(urban_roof=0.2, urban_open=0.0, air_p=0.8, ground_p=1.0),
}


def _legacy_occlusion(sc, target):
    """The scenario's occlusion as the simulator held it then (its tree cover and canyons are in meta)."""
    tv = _LEGACY_TARGET_VISIBILITY[target]
    return SimpleNamespace(canopy=sc.meta["tree_cover"], canyon=sc.meta["building_canyon"],
                           ground_veg_occlusion=GROUND_VEG_OCCLUSION, air_p=tv.air_p, ground_p=tv.ground_p)


def _legacy_street_visibility(canyon):
    return np.minimum(1.0, 1.0 / np.maximum(2.0 * np.asarray(canyon, dtype=float), 1e-12))


def _legacy_layer_fractions(terrain, occlusion, target):
    layer_fractions = np.zeros((N_LAYERS,) + terrain.shape)
    urban = terrain == int(Terrain.URBAN)
    tv = _LEGACY_TARGET_VISIBILITY[target]
    layer_fractions[Layer.SHARED] = np.where(urban, tv.urban_open, 1.0 - occlusion.canopy)
    layer_fractions[Layer.GROUND] = np.where(urban, 1.0 - tv.urban_roof - tv.urban_open, occlusion.canopy)
    layer_fractions[Layer.AERIAL] = np.where(urban, tv.urban_roof, 0.0)
    return layer_fractions


def _legacy_detection_map(spec, terrain, occlusion):
    p = np.broadcast_to(spec.sensor.layer_p()[:, None, None], (len(spec.sensor.layer_p()),) + terrain.shape).copy()
    urban = terrain == int(Terrain.URBAN)
    if viewpoint(spec) == AIR:
        p[Layer.GROUND] *= np.where(urban, _legacy_street_visibility(occlusion.canyon), 0.0)
        p *= occlusion.air_p
    else:
        p *= 1.0 - occlusion.ground_veg_occlusion * occlusion.canopy
        p *= occlusion.ground_p
    return p


def _legacy_road_detection_map(spec, terrain, occlusion):
    if viewpoint(spec) != AIR:
        return np.ones(terrain.shape)
    urban = terrain == int(Terrain.URBAN)
    return (1.0 - occlusion.canopy) * np.where(urban, _legacy_street_visibility(occlusion.canyon), 1.0)


def _legacy_air_detection(p, fa):
    sc = fa.scores
    return p * float(sc.recall(sc.target))


def _legacy_sighting_maps(detection, layer_fractions, fa):
    sc = fa.scores
    lf = layer_fractions / np.maximum(layer_fractions.sum(0, keepdims=True), 1e-300)
    in_view = (lf * detection).sum(0) / float(sc.recall(sc.target))
    decoys = 1.0 * fa.decoy_density * in_view * sc.decoy_recall()
    return 1.0 * fa.clutter + decoys, decoys


def _close(a, b, msg=""):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=msg)


# ---------------------------------------------------------------- scenarios
SEEDS = (0, 3, 7)
TARGETS = ("car", "hiker", "building")


def _config(seed, target, false_alarms=False, street_level_uav=False, mismatch=False):
    cfg = dataclasses.replace(small(seed), occlusion=True, target_object=target, false_alarms=false_alarms)
    if street_level_uav:  # as configs/small_*: uav0 at street level, with a short range
        cfg = dataclasses.replace(cfg, fleet=dataclasses.replace(
            cfg.fleet, uav_sensor_ranges={"uav0": 20, "uav1": 50}, uav_viewpoints={"uav0": "ground"}))
    if mismatch:  # roads missing from the map (their canopy is raised), blocked and cut off
        cfg = dataclasses.replace(cfg, road_unmapped_fraction=0.1, road_blocked_fraction=0.05,
                                  road_cutoff_fraction=0.1)
    if false_alarms:
        cfg = dataclasses.replace(cfg, decoys_per_km2=2.0)
    return cfg


_CACHE: dict = {}


def _scenario(*args, **kw):
    key = (args, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = generate_scenario(_config(*args, **kw))
    return _CACHE[key]


VARIANTS = [
    pytest.param(dict(), id="default"),
    pytest.param(dict(street_level_uav=True, mismatch=True), id="street-uav+mismatch"),
]


# --------------------------------------------------------------------- tests
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_occlusion_model_reproduces_layers_detection_and_roads(seed, target, variant):
    sc = _scenario(seed, target, **variant)
    occ = _legacy_occlusion(sc, target)
    # The rules use the generator's constants; fail loudly if they change.
    assert all(s.sensor.ground_veg_occlusion == GROUND_VEG_OCCLUSION for s in sc.robots.values())
    assert sc.target == TARGET_CLASSES[target]
    # The conversion keeps one occluder per cell: the generator puts no trees in towns.
    town = sc.terrain == int(Terrain.URBAN)
    assert not occ.canopy[town].any()
    degree, kind = convert(sc.terrain, occ.canopy, occ.canyon)
    m = sc.occlusion
    np.testing.assert_array_equal(m.degree, degree)
    np.testing.assert_array_equal(m.occlusion_type, kind)

    _close(_legacy_layer_fractions(sc.terrain, occ, target), sc.layer_fractions, "layers vs legacy")
    _close(_ref_layer_fractions(degree, kind, target), sc.layer_fractions, "layers vs parameters.md")

    detection, models = robot_sensing(sc, confirmers_of(sc, SimConfig()))
    assert not models  # no false alarms: every recall is 1
    for rid, spec in sc.robots.items():
        _close(_legacy_detection_map(spec, sc.terrain, occ), detection[rid], f"{rid} detection vs legacy")
        _close(_ref_detection(spec, degree, kind, target, 1.0), detection[rid], f"{rid} detection vs parameters.md")
        roads = road_detection_map(spec, sc.grid.shape, sc.occlusion)
        _close(_legacy_road_detection_map(spec, sc.terrain, occ), roads, f"{rid} roads vs legacy")
        _close(_ref_road_detection(spec, degree), roads, f"{rid} roads vs parameters.md")


@pytest.mark.parametrize("confirm_by", [(), ("uav0",)], ids=["no-confirmer", "uav0-confirms"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_occlusion_model_reproduces_recall_and_sighting_model(seed, target, variant, confirm_by):
    sc = _scenario(seed, target, false_alarms=True, **variant)
    occ, fa = _legacy_occlusion(sc, target), sc.false_alarms
    degree, kind = convert(sc.terrain, occ.canopy, occ.canyon)
    lf = _ref_layer_fractions(degree, kind, target)
    _close(lf, sc.layer_fractions, "layers vs parameters.md")
    _close(_legacy_layer_fractions(sc.terrain, occ, target), sc.layer_fractions, "layers vs legacy")

    confirmers = confirmers_of(sc, SimConfig(confirm_by=confirm_by))
    detection, models = robot_sensing(sc, confirmers)
    sc_ = fa.scores
    r_t, r_d = float(sc_.recall(sc_.target)), float(sc_.decoy_recall())
    falsely = {rid for rid, spec in sc.robots.items() if sights_wrongly(spec, fa, confirmers)}
    assert set(models) == falsely
    assert falsely, "the scenario should have a robot that sights falsely"
    for rid, spec in sc.robots.items():
        recall = r_t if rid in falsely else 1.0
        ref = _ref_detection(spec, degree, kind, target, recall)
        _close(ref, detection[rid], f"{rid} detection vs parameters.md")
        legacy = _legacy_detection_map(spec, sc.terrain, occ)
        legacy = _legacy_air_detection(legacy, fa) if rid in falsely else legacy
        _close(legacy, detection[rid], f"{rid} detection vs legacy")
        if rid not in falsely:
            continue
        m = models[rid]
        # The look-alike density rho is the map the decoys were placed with; clutter per cell.
        ref_fa, ref_decoys = _ref_sighting_maps(lf, ref, fa.decoy_density, fa.clutter, r_t, r_d)
        np.testing.assert_allclose(ref_fa, m.false_alarms, rtol=1e-12, atol=1e-300, err_msg=rid)
        np.testing.assert_allclose(ref_decoys, m.decoys, rtol=1e-12, atol=1e-300, err_msg=rid)
        legacy_fa, legacy_decoys = _legacy_sighting_maps(legacy, _legacy_layer_fractions(sc.terrain, occ, target), fa)
        np.testing.assert_allclose(legacy_fa, m.false_alarms, rtol=1e-12, atol=1e-300, err_msg=rid)
        np.testing.assert_allclose(legacy_decoys, m.decoys, rtol=1e-12, atol=1e-300, err_msg=rid)
        assert m.sigma_m == fa.sigma_m and m.scores == fa.scores
        assert m.use_scores and not m.cue and m.checkable is None


def test_conversion_covers_every_cell_type():
    """Every generated scenario above has both occluder types, and the town's degree is the street
    term (so the building rules are exercised, not only the tree ones)."""
    sc = _scenario(0, "hiker")
    degree, kind = convert(sc.terrain, sc.meta["tree_cover"], sc.meta["building_canyon"])
    town = sc.terrain == int(Terrain.URBAN)
    assert (kind[town] == BUILDING).all() and (kind[~town] == TREE).all()
    assert (degree[town] > 0).any() and (degree[~town] > 0).any()
    assert sc.robots and any(s.robot_type == RobotType.UAV and viewpoint(s) == AIR for s in sc.robots.values())
