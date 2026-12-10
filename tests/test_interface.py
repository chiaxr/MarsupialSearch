"""The interface's input types (marsupial_search.interface, interfaces.md §1): what they accept and
what they reject at construction."""

import dataclasses

import numpy as np
import pytest

from marsupial_search.core import (
    EnergySpec,
    GridSpec,
    Layer,
    OcclusionType,
    RobotSpec,
    RobotType,
    SensorSpec,
    SightingScores,
    TraversabilityGraph,
)
from marsupial_search.interface import (
    GROUND_ONLY,
    TARGET_CLASSES,
    DetectorCalibration,
    OcclusionMap,
    SiteInputs,
    TargetClassSpec,
    VisibilitySplit,
    maps,
)

GRID = GridSpec(origin=(0.0, 0.0), resolution=10.0, shape=(4, 5))
ROAD = TraversabilityGraph(np.array([[5.0, 5.0], [15.0, 5.0]]), np.array([[0, 1]]))


# ------------------------------------------------------------ visibility split
def test_split_maps_to_layers():
    s = VisibilitySplit(ground=0.8, air=0.2, both=0.0)
    lay = s.layers()
    assert lay[Layer.GROUND] == 0.8 and lay[Layer.AERIAL] == 0.2 and lay[Layer.SHARED] == 0.0


@pytest.mark.parametrize("values", [(0.5, 0.5, 0.5), (0.5, 0.2, 0.2), (1.2, -0.2, 0.0), (np.nan, 0.5, 0.5)])
def test_split_must_be_shares_summing_to_one(values):
    with pytest.raises(ValueError):
        VisibilitySplit(*values)


# --------------------------------------------------------------- target class
def test_default_target_classes():
    assert set(TARGET_CLASSES) == {"car", "hiker", "building"}
    for spec in TARGET_CLASSES.values():
        assert spec.split[OcclusionType.TREE] == GROUND_ONLY and spec.split[OcclusionType.OTHER] == GROUND_ONLY
    assert TARGET_CLASSES["hiker"].air_p == 0.8
    assert TARGET_CLASSES["hiker"].split[OcclusionType.BUILDING] == VisibilitySplit(0.8, 0.2, 0.0)
    assert TARGET_CLASSES["building"].split[OcclusionType.BUILDING] == VisibilitySplit(0.0, 0.0, 1.0)


def test_target_class_needs_a_split_for_every_occluder_type():
    with pytest.raises(ValueError, match="other"):
        TargetClassSpec("x", 1.0, 1.0, {OcclusionType.TREE: GROUND_ONLY, OcclusionType.BUILDING: GROUND_ONLY})


def test_target_class_keys_may_be_ints_and_factors_are_probabilities():
    spec = TargetClassSpec("x", 0.5, 1.0, {0: GROUND_ONLY, 1: GROUND_ONLY, 2: GROUND_ONLY})
    assert set(spec.split) == set(OcclusionType)
    with pytest.raises(ValueError):
        TargetClassSpec("x", 1.5, 1.0, {t: GROUND_ONLY for t in OcclusionType})
    with pytest.raises(TypeError):
        TargetClassSpec("x", 1.0, 1.0, {t: (1.0, 0.0, 0.0) for t in OcclusionType})


# -------------------------------------------------------------- occlusion map
def test_occlusion_map_accepts_types_and_degrees():
    kind = np.array([[OcclusionType.TREE, OcclusionType.BUILDING], [OcclusionType.OTHER, OcclusionType.TREE]])
    m = OcclusionMap(np.array([[0.0, 0.5], [1.0, 0.2]]), kind)
    assert m.shape == (2, 2) and m.occlusion_type.dtype == np.int8
    assert OcclusionMap.open((3, 4)).degree.sum() == 0
    assert (OcclusionMap.open((3, 4)).occlusion_type == OcclusionType.TREE).all()


@pytest.mark.parametrize("degree, kind, match", [
    ([[0.0, 1.1]], [[0, 0]], r"\[0, 1\]"),
    ([[0.0, -0.1]], [[0, 0]], r"\[0, 1\]"),
    ([[0.0, np.nan]], [[0, 0]], "non-finite"),
    ([[0.0, 0.5]], [[0, 3]], "unknown values"),
    ([[0.0, 0.5]], [[0, 256]], "unknown values"),  # (not wrapped round to 0 by the int8 cast)
    ([[0.0, 0.5]], [[0.0, 1.0]], "ints"),
    ([[0.0, 0.5]], [[0, 1, 2]], "shape"),
    ([0.0, 0.5], [0, 1], r"\(H, W\)"),
])
def test_occlusion_map_rejects_bad_values(degree, kind, match):
    with pytest.raises(ValueError, match=match):
        OcclusionMap(np.array(degree), np.array(kind))


# -------------------------------------------------------- detector calibration
def test_calibration_defaults_and_recall():
    cal = DetectorCalibration()
    assert cal.sigma_m == 15.0 and cal.clutter_per_m2 == 0.5e-6
    assert cal.recall == pytest.approx(0.9, abs=1e-4)
    assert DetectorCalibration(scores=SightingScores(target=0.0)).recall == pytest.approx(0.5)
    per_cell = DetectorCalibration(clutter_per_m2=np.full(GRID.shape, 1e-6))
    assert per_cell.clutter_per_m2.shape == GRID.shape


@pytest.mark.parametrize("kw", [dict(sigma_m=0.0), dict(sigma_m=np.inf), dict(clutter_per_m2=-1e-6),
                                dict(clutter_per_m2=np.zeros(3))])
def test_calibration_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        DetectorCalibration(**kw)


# ----------------------------------------------------------------- site inputs
def _site(**kw):
    args = dict(grid=GRID, prior=np.ones(GRID.shape), occlusion=OcclusionMap.open(GRID.shape), ugv_graph=ROAD)
    args.update(kw)
    return SiteInputs(**args)


def test_site_inputs_with_only_the_required_inputs():
    site = _site()
    assert site.uav_graph is None and site.lookalike_density is None and site.no_fly is None
    assert site.prior.sum() == GRID.shape[0] * GRID.shape[1]  # (normalising is the builder's job)


def test_site_inputs_takes_optional_maps():
    site = _site(lookalike_density=np.full(GRID.shape, 1e-4), no_fly=np.zeros(GRID.shape, int))
    assert site.no_fly.dtype == bool and site.lookalike_density.shape == GRID.shape


@pytest.mark.parametrize("kw", [
    dict(prior=-np.ones(GRID.shape)),
    dict(prior=np.zeros(GRID.shape)),
    dict(prior=np.ones((3, 3))),
    dict(occlusion=OcclusionMap.open((3, 3))),
    dict(lookalike_density=-np.ones(GRID.shape)),
    dict(lookalike_density=np.ones((3, 3))),
    dict(no_fly=np.zeros((3, 3), bool)),
])
def test_site_inputs_rejects_bad_inputs(kw):
    with pytest.raises(ValueError):
        _site(**kw)


# ------------------------------------------------- builders (interface.maps)
# The simulator never makes OTHER cells; tests/test_occlusion_equivalence.py covers TREE and
# BUILDING against it. Here: one cell of each type, against parameters.md by hand.
T, B, O = int(OcclusionType.TREE), int(OcclusionType.BUILDING), int(OcclusionType.OTHER)
ONE_OF_EACH = OcclusionMap(np.array([[0.4, 0.4, 0.4]]), np.array([[T, B, O]]))
UAV = RobotSpec("uav", RobotType.UAV, 10.0, EnergySpec(1000, 1, 1), SensorSpec(50.0, tuple(Layer)))
UGV = RobotSpec("ugv", RobotType.UGV, 5.0, EnergySpec(1000, 1, 1), SensorSpec(50.0, (Layer.SHARED, Layer.GROUND)))


def test_layer_fractions_per_occluder_type():
    hiker = TARGET_CLASSES["hiker"]  # building split (ground 0.8, air 0.2); tree and other ground only
    lf = maps.layer_fractions(ONE_OF_EACH, hiker)  # (SHARED, AERIAL, GROUND) per cell
    np.testing.assert_allclose(lf[:, 0, 0], [0.6, 0.0, 0.4])  # tree: open part shared, covered part ground
    np.testing.assert_allclose(lf[:, 0, 1], [0.0, 0.2, 0.8])  # building: the split
    np.testing.assert_allclose(lf[:, 0, 2], [0.6, 0.0, 0.4])  # other: as tree
    np.testing.assert_allclose(lf.sum(0), 1.0)


def test_detection_per_occluder_type():
    air = maps.detection_map(UAV, ONE_OF_EACH, TARGET_CLASSES["hiker"], recall=0.9)  # air_p 0.8
    # From the air: SHARED and AERIAL at a r; GROUND times v_air (0, 1 - o, 0).
    np.testing.assert_allclose(air[Layer.SHARED, 0], 0.72)
    np.testing.assert_allclose(air[Layer.AERIAL, 0], 0.72)
    np.testing.assert_allclose(air[Layer.GROUND, 0], [0.0, 0.72 * 0.6, 0.0])
    ugv = dataclasses.replace(UGV, sensor=dataclasses.replace(UGV.sensor, ground_veg_occlusion=0.5))
    ground = maps.detection_map(ugv, ONE_OF_EACH)
    # From the ground: v_ground (1 - k o, 1, 1) on SHARED and GROUND; AERIAL 0 by the sensor.
    np.testing.assert_allclose(ground[Layer.SHARED, 0], [0.8, 1.0, 1.0])
    np.testing.assert_allclose(ground[Layer.GROUND, 0], [0.8, 1.0, 1.0])
    assert not ground[Layer.AERIAL].any()


def test_road_visibility_per_occluder_type():
    np.testing.assert_allclose(maps.road_detection_map(UAV, ONE_OF_EACH)[0], [0.6, 0.6, 0.6])
    np.testing.assert_allclose(maps.road_detection_map(UGV, ONE_OF_EACH)[0], [1.0, 1.0, 1.0])
    grid = GridSpec(origin=(0.0, 0.0), resolution=10.0, shape=(1, 3))
    xy = np.array([[25.0, 5.0], [np.nan, np.nan]])
    np.testing.assert_allclose(maps.road_observability(UAV, grid, ONE_OF_EACH, xy), [0.6, 0.0])


def test_sighting_model_from_calibration_and_density():
    occ = OcclusionMap.open((1, 3))
    lf = maps.layer_fractions(occ, TARGET_CLASSES["car"])
    cal = DetectorCalibration(clutter_per_m2=1e-6)
    d = maps.detection_map(UAV, occ, recall=cal.recall)
    rho = np.array([[0.0, 1e-4, 2e-4]])
    m = maps.sighting_model(d, lf, cal, rho)
    # Open ground: in view with certainty, so decoys = rho r_D, plus clutter everywhere.
    np.testing.assert_allclose(m.decoys[0], rho[0] * cal.scores.decoy_recall())
    np.testing.assert_allclose(m.false_alarms[0], 1e-6 + m.decoys[0])
    none = maps.sighting_model(d, lf, cal)  # no look-alikes: clutter only
    assert not none.decoys.any() and np.allclose(none.false_alarms, 1e-6)
    cue = maps.sighting_model(d, lf, cal, cue=True, checkable=np.ones((1, 3), bool))
    assert cue.cue and cue.checkable is not None
    assert maps.sighting_model(d, lf, cal, checkable=np.ones((1, 3), bool)).checkable is None
