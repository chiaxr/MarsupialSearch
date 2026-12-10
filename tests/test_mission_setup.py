"""build_mission_setup (marsupial_search.interface.setup): defaults for optional inputs, what it
refuses, and that a deployment given the simulator's inputs gets the simulator's MissionSetup."""

import dataclasses
import logging

import numpy as np
import pytest

from marsupial_search.core import (
    DockingSpec,
    EnergySpec,
    GridSpec,
    Layer,
    OcclusionType,
    RobotSpec,
    RobotType,
    SensorSpec,
    Terrain,
    TraversabilityGraph,
)
from marsupial_search.interface import (
    TARGET_CLASSES,
    DetectorCalibration,
    OcclusionMap,
    SightingOptions,
    SiteInputs,
    build_mission_setup,
    target_class,
)
from marsupial_search.interface.setup import rendezvous_flags, square_grid_graph, uav_grid_spacing, without_cells
from marsupial_search.sim import SimConfig, Simulator, generate_scenario
from marsupial_search.sim import generator as gen
from marsupial_search.sim.false_alarms import calibration
from marsupial_search.sim.scenario_bases import small
from marsupial_search.sim.visibility import Occlusion, occlusion_map

GRID = GridSpec(origin=(100.0, 200.0), resolution=10.0, shape=(30, 40))  # 400 m x 300 m
# Nodes in the trees, on open ground, and on open ground 15 m from the town (within the clearance).
ROAD = TraversabilityGraph(np.array([[150.0, 350.0], [250.0, 350.0], [360.0, 350.0]]), np.array([[0, 1], [1, 2]]))
ROBOTS = {
    "ugv0": RobotSpec("ugv0", RobotType.UGV, 5.0, EnergySpec(1e5, 1, 1), SensorSpec(30.0, (Layer.SHARED, Layer.GROUND))),
    "uav0": RobotSpec("uav0", RobotType.UAV, 10.0, EnergySpec(2e3, 1, 0.05),
                      SensorSpec(20.0, (Layer.SHARED, Layer.GROUND), viewpoint="ground")),
    "uav1": RobotSpec("uav1", RobotType.UAV, 10.0, EnergySpec(2e3, 1, 0.05), SensorSpec(50.0, tuple(Layer))),
}
DOCK = DockingSpec()


def _occlusion():
    """Trees (degree 0.5) on the left third, a town on the right third, open ground between."""
    degree, kind = np.zeros(GRID.shape), np.full(GRID.shape, int(OcclusionType.TREE))
    degree[:, :13] = 0.5
    kind[:, 27:], degree[:, 27:] = int(OcclusionType.BUILDING), 0.4
    return OcclusionMap(degree, kind)


def _site(**kw):
    args = dict(grid=GRID, prior=np.full(GRID.shape, 2.0), occlusion=_occlusion(), ugv_graph=ROAD)
    args.update(kw)
    return SiteInputs(**args)


def _build(site=None, **kw):
    return build_mission_setup(site or _site(), TARGET_CLASSES["hiker"], ROBOTS, DOCK, 1.0, **kw)


# ------------------------------------------------------------------ defaults
def test_only_the_required_inputs_build_a_valid_setup(caplog):
    with caplog.at_level(logging.INFO, logger="marsupial_search.interface.setup"):
        setup = _build()
    assert setup.prior.sum() == pytest.approx(1.0) and setup.terrain is None
    assert setup.confirm_test == "sighting" and setup.dt == 1.0
    # the UAV grid: sqrt(2) x the smallest UAV range, over the grid, from its origin
    uav = setup.graphs[RobotType.UAV]
    assert uav.n_nodes > 0 and uav_grid_spacing(ROBOTS) == pytest.approx(np.sqrt(2) * 20.0)
    assert (uav.positions[:, 0] > 100.0).all() and (uav.positions[:, 1] > 200.0).all()
    assert (uav.positions[:, 0] < 500.0).all() and (uav.positions[:, 1] < 500.0).all()
    # rendezvous: the middle node only (trees left, town right)
    assert setup.graphs[RobotType.UGV].rendezvous.tolist() == [False, True, False]
    # every robot has a detection map; the high UAV, a false-sighting model on the placeholders
    assert set(setup.detection) == set(ROBOTS)
    assert set(setup.sightings) == {"uav1"}
    m = setup.sightings["uav1"]
    assert not m.decoys.any() and np.allclose(m.false_alarms, DetectorCalibration().clutter_per_m2)
    np.testing.assert_allclose(setup.detection["uav1"][Layer.SHARED], DetectorCalibration().recall * 0.8)
    text = caplog.text
    assert "normalised" in text and "square grid" in text and "rendezvous" in text
    assert "placeholders" in text and "look-alike" in text


def test_given_inputs_are_kept():
    uav = square_grid_graph(GRID.origin, (400.0, 300.0), 100.0)
    rv = ROAD.with_changes(rendezvous=[0])
    prior = np.full(GRID.shape, 1.0 / np.prod(GRID.shape))
    setup = _build(_site(ugv_graph=rv, uav_graph=uav, prior=prior), calibrations={})
    assert setup.graphs[RobotType.UAV] is uav
    assert setup.graphs[RobotType.UGV].rendezvous.tolist() == [True, False, False]
    np.testing.assert_array_equal(setup.prior, prior)
    assert setup.prior is not prior  # (a copy)
    assert not setup.sightings  # calibrations {}: none sights falsely


def test_no_fly_cells_drop_grid_nodes():
    no_fly = np.zeros(GRID.shape, bool)
    no_fly[:, :20] = True  # the left half
    setup = _build(_site(no_fly=no_fly))
    full = _build().graphs[RobotType.UAV]
    uav = setup.graphs[RobotType.UAV]
    assert 0 < uav.n_nodes < full.n_nodes
    assert (uav.positions[:, 0] >= 300.0).all()
    assert uav.edges.max() < uav.n_nodes


def test_without_cells_renumbers_edges():
    g = TraversabilityGraph(np.array([[5.0, 5.0], [15.0, 5.0], [25.0, 5.0]]), np.array([[0, 1], [1, 2]]))
    grid = GridSpec((0.0, 0.0), 10.0, (1, 3))
    h = without_cells(g, grid, np.array([[True, False, False]]))
    assert h.n_nodes == 2 and h.edges.tolist() == [[0, 1]]


def test_lookalikes_with_no_clutter_and_none_at_all():
    cal = {"uav1": DetectorCalibration(clutter_per_m2=0.0)}
    rho = np.full(GRID.shape, 1e-4)
    with_rho = _build(_site(lookalike_density=rho), calibrations=cal)
    assert with_rho.sightings["uav1"].decoys.any()
    empty = _build(calibrations=cal)  # no look-alikes, no clutter: certain sightings, no recall
    assert not empty.sightings
    np.testing.assert_allclose(empty.detection["uav1"][Layer.SHARED], 0.8)
    kept = _build(calibrations=cal, omit_empty_sighting_models=False)  # the simulator's choice
    assert "uav1" in kept.sightings


def test_confirmers_never_sight_falsely_and_cue_mode():
    setup = _build(confirmers=("uav1",))
    assert not setup.sightings and setup.confirmers == ("uav1",)
    cue = _build(sighting=SightingOptions(cue=True))
    m = cue.sightings["uav1"]
    assert m.cue and m.checkable is not None and m.checkable.shape == (len(Layer),) + GRID.shape  # per layer


def test_unknown_target_class_defaults_to_ground_only(caplog):
    with caplog.at_level(logging.WARNING, logger="marsupial_search.interface.setup"):
        spec = target_class("dog")
    assert "unknown" in caplog.text
    assert all(s.ground == 1.0 for s in spec.split.values())
    assert target_class("hiker") is TARGET_CLASSES["hiker"]


# ---------------------------------------------------------------- refusals
def test_refuses_the_range_test_and_bad_settings():
    with pytest.raises(ValueError, match="simulator only"):
        _build(confirm_test="range")
    assert _build(confirm_test="range", allow_range_test=True).confirm_test == "range"
    with pytest.raises(ValueError, match="confirm_test"):
        _build(confirm_test="near")
    with pytest.raises(ValueError, match="no robots"):
        _build(confirmers=("uav9",))
    with pytest.raises(ValueError, match="dt"):
        build_mission_setup(_site(), TARGET_CLASSES["car"], ROBOTS, DOCK, 0.0)
    with pytest.raises(ValueError, match="layer fractions"):
        _build(_site(occlusion=None))


# ---------------------------------------------------- the simulator's defaults
@pytest.mark.parametrize("seed", [0, 3])
def test_default_rendezvous_rule_matches_the_generator(seed):
    cfg = small(seed)
    sc = generate_scenario(cfg)
    cover = Occlusion(canopy=sc.meta["tree_cover"], canyon=sc.meta["building_canyon"])
    xy = sc.graphs[RobotType.UGV].positions
    expected = gen._rendezvous(cfg, sc.grid, sc.terrain, cover, xy)
    got = rendezvous_flags(sc.grid, occlusion_map(sc.terrain, cover), xy, cfg.rendezvous_max_canopy,
                           cfg.rendezvous_clearance_m)
    np.testing.assert_array_equal(got, expected)
    assert expected.any() and not expected.all()


def test_default_uav_grid_matches_the_generator():
    cfg = small(0)
    sc = generate_scenario(cfg)
    spacing = uav_grid_spacing({r: s for r, s in sc.robots.items()})
    assert spacing == pytest.approx(gen.uav_grid_spacing(cfg))
    built = square_grid_graph(sc.grid.origin, cfg.size_m, spacing)
    np.testing.assert_array_equal(built.positions, sc.graphs[RobotType.UAV].positions)
    np.testing.assert_array_equal(built.edges, sc.graphs[RobotType.UAV].edges)


# ------------------------------------------- a deployment gets the sim's setup
@pytest.mark.parametrize("target", ["hiker", "car"])
def test_deployment_with_the_simulators_inputs_gets_its_setup(target):
    """With the simulator's ground truth as inputs (occlusion, look-alike density, calibration) and
    nothing simulator-only, the builder gives what the simulator gives its robots."""
    cfg = dataclasses.replace(small(3), occlusion=True, false_alarms=True, target_object=target)
    cfg = dataclasses.replace(cfg, fleet=dataclasses.replace(cfg.fleet, uav_viewpoints={"uav0": "ground"}))
    sc = generate_scenario(cfg)
    sim = Simulator(sc, SimConfig(confirm_by=("uav0",), confirm_test="sighting")).setup
    fa = sc.false_alarms
    site = SiteInputs(grid=sc.grid, prior=sc.prior, occlusion=occlusion_map(sc.terrain, sc.occlusion),
                      ugv_graph=sc.graphs[RobotType.UGV], uav_graph=sc.graphs[RobotType.UAV],
                      lookalike_density=fa.decoy_density)
    air = [rid for rid, s in sc.robots.items() if s.robot_type == RobotType.UAV and rid != "uav0"]
    dep = build_mission_setup(site, TARGET_CLASSES[target], sc.robots, sc.docking, sim.dt,
                              calibrations={rid: calibration(fa) for rid in air}, confirmers=sim.confirmers)
    np.testing.assert_array_equal(dep.layer_fractions, sim.layer_fractions)
    np.testing.assert_array_equal(dep.prior, sim.prior)
    assert set(dep.detection) == set(sim.detection) and set(dep.sightings) == set(sim.sightings) == set(air)
    for rid in dep.detection:
        np.testing.assert_array_equal(dep.detection[rid], sim.detection[rid], err_msg=rid)
    for rid in dep.sightings:
        np.testing.assert_array_equal(dep.sightings[rid].false_alarms, sim.sightings[rid].false_alarms)
        np.testing.assert_array_equal(dep.sightings[rid].decoys, sim.sightings[rid].decoys)
    assert dep.graphs[RobotType.UGV] is sim.graphs[RobotType.UGV]
    assert (sim.terrain == (sc.terrain if sc.map_terrain is None else sc.map_terrain)).all()
    assert not (sim.terrain == int(Terrain.URBAN)).all()
