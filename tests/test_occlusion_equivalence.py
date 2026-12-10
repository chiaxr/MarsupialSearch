"""The occlusion model of parameters.md (*Occlusion model*, *False-sighting model*) reproduces what
the simulator computes today (TODO.md §8).

The simulator stores occlusion as tree cover (``canopy``), a street canyon ratio (``canyon``) and a
town mask (``terrain == URBAN``), and the target class's split in towns as
``TargetVisibility.urban_roof`` / ``urban_open``. The deployment interface (interfaces.md §1.1)
takes an occlusion map instead: per cell a degree ``o`` in [0, 1] and an occluder type (tree,
building, other), plus a visibility split per target class and occluder type.

This file converts the simulator's maps to that form, applies the rules of parameters.md, and
checks that the layer fractions, every robot's detection map (with the detector's recall), the
road visibility and the false-sighting model come out as the simulator's own builders give them.

The ``_ref_*`` functions here are the rules written out once, independently of ``sim``. When the
builders move out of ``sim`` (TODO.md §3), replace them with calls to the moved builders: the
comparison against ``sim`` stays, and is what guarantees the simulator's results do not change.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from marsupial_search.core import N_LAYERS, Layer, RobotType, Terrain
from marsupial_search.sim import SimConfig, generate_scenario
from marsupial_search.sim.false_alarms import sights_wrongly
from marsupial_search.sim.scenario_bases import small
from marsupial_search.sim.simulator import confirmers_of, robot_sensing
from marsupial_search.sim.visibility import AIR, road_detection_map, viewpoint

S, A, G = int(Layer.SHARED), int(Layer.AERIAL), int(Layer.GROUND)

# Occluder types (interfaces.md §1.1). Plain ints until ``OcclusionType`` exists in core/types.py.
TREE, BUILDING, OTHER = 0, 1, 2

# The visibility split, per target class and occluder type: (ground, air, both), summing to 1
# (TODO.md §2 defaults). Ground only -> GROUND layer, air only -> AERIAL, both -> SHARED.
SPLIT = {
    "car": {TREE: (1.0, 0.0, 0.0), BUILDING: (1.0, 0.0, 0.0), OTHER: (1.0, 0.0, 0.0)},
    "hiker": {TREE: (1.0, 0.0, 0.0), BUILDING: (0.8, 0.2, 0.0), OTHER: (1.0, 0.0, 0.0)},
    "building": {TREE: (1.0, 0.0, 0.0), BUILDING: (0.0, 0.0, 1.0), OTHER: (1.0, 0.0, 0.0)},
}
TARGET_FACTORS = {"car": (1.0, 1.0), "hiker": (0.8, 1.0), "building": (1.0, 1.0)}  # (air_p, ground_p)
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
    """(3, H, W): the split (ground, air, both) for each cell's occluder type."""
    out = np.zeros((3,) + kind.shape)
    for t, s in SPLIT[target].items():
        out[:, kind == t] = np.asarray(s)[:, None]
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
    air_p, ground_p = TARGET_FACTORS[target]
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
    occ = sc.occlusion
    # The rules use the generator's constants; fail loudly if they change.
    assert occ.ground_veg_occlusion == GROUND_VEG_OCCLUSION
    assert (occ.air_p, occ.ground_p) == TARGET_FACTORS[target]
    # The conversion keeps one occluder per cell: the generator puts no trees in towns.
    town = sc.terrain == int(Terrain.URBAN)
    assert not occ.canopy[town].any()
    degree, kind = convert(sc.terrain, occ.canopy, occ.canyon)
    assert ((degree >= 0) & (degree <= 1)).all()

    np.testing.assert_allclose(_ref_layer_fractions(degree, kind, target), sc.layer_fractions, rtol=0, atol=1e-12)

    detection, models = robot_sensing(sc, confirmers_of(sc, SimConfig()))
    assert not models  # no false alarms: every recall is 1
    for rid, spec in sc.robots.items():
        np.testing.assert_allclose(_ref_detection(spec, degree, kind, target, 1.0), detection[rid],
                                   rtol=0, atol=1e-12, err_msg=rid)
        np.testing.assert_allclose(_ref_road_detection(spec, degree), road_detection_map(spec, sc.terrain, occ),
                                   rtol=0, atol=1e-12, err_msg=rid)


@pytest.mark.parametrize("confirm_by", [(), ("uav0",)], ids=["no-confirmer", "uav0-confirms"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_occlusion_model_reproduces_recall_and_sighting_model(seed, target, variant, confirm_by):
    sc = _scenario(seed, target, false_alarms=True, **variant)
    occ, fa = sc.occlusion, sc.false_alarms
    degree, kind = convert(sc.terrain, occ.canopy, occ.canyon)
    lf = _ref_layer_fractions(degree, kind, target)
    np.testing.assert_allclose(lf, sc.layer_fractions, rtol=0, atol=1e-12)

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
        np.testing.assert_allclose(ref, detection[rid], rtol=0, atol=1e-12, err_msg=rid)
        if rid not in falsely:
            continue
        m = models[rid]
        # The look-alike density rho is the map the decoys were placed with; clutter per cell.
        ref_fa, ref_decoys = _ref_sighting_maps(lf, ref, fa.decoy_density, fa.clutter, r_t, r_d)
        np.testing.assert_allclose(ref_fa, m.false_alarms, rtol=1e-12, atol=1e-300, err_msg=rid)
        np.testing.assert_allclose(ref_decoys, m.decoys, rtol=1e-12, atol=1e-300, err_msg=rid)
        assert m.sigma_m == fa.sigma_m and m.scores == fa.scores
        assert m.use_scores and not m.cue and m.checkable is None


def test_conversion_covers_every_cell_type():
    """Every generated scenario above has both occluder types, and the town's degree is the street
    term (so the building rules are exercised, not only the tree ones)."""
    sc = _scenario(0, "hiker")
    degree, kind = convert(sc.terrain, sc.occlusion.canopy, sc.occlusion.canyon)
    town = sc.terrain == int(Terrain.URBAN)
    assert (kind[town] == BUILDING).all() and (kind[~town] == TREE).all()
    assert (degree[town] > 0).any() and (degree[~town] > 0).any()
    assert sc.robots and any(s.robot_type == RobotType.UAV and viewpoint(s) == AIR for s in sc.robots.values())
