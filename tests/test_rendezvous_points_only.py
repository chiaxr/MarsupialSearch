"""DockingSpec.rendezvous_points_only: UAVs land on and take off from the UGV only at rendezvous points."""
import dataclasses

import numpy as np
import pytest

from conftest import make_line_scenario
from marsupial_search.core import Dock, EventType, FollowPath, GoToPoint, RobotMode, RobotState, RobotType, Undock
from marsupial_search.core.graph import TraversabilityGraph
from marsupial_search.sim import SimConfig, Simulator
from marsupial_search.sim.radio import RadioConfig


def _with_rendezvous(sc, nodes, only=True):
    """``sc`` with rendezvous points at road ``nodes``, enforced if ``only``."""
    g = sc.graphs[RobotType.UGV]
    rv = np.zeros(g.n_nodes, dtype=bool)
    rv[list(nodes)] = True
    road = TraversabilityGraph(g.positions, g.edges, g.name, rendezvous=rv)
    return dataclasses.replace(sc, graphs={**sc.graphs, RobotType.UGV: road},
                               docking=dataclasses.replace(sc.docking, rendezvous_points_only=only))


def _run(sim, cmds, n):
    obs = None
    for _ in range(n):
        obs = sim.step(cmds)
        cmds = {}
    return obs


def _rejected(obs):
    return [e.detail for e in obs.events if e.type == EventType.COMMAND_REJECTED]


def test_the_simulator_docks_and_undocks_only_at_rendezvous_points():
    sim = Simulator(_with_rendezvous(make_line_scenario(), [4, 5]))
    obs = sim.step({"uav0": Undock()})  # the UGV starts at node 0
    assert _rejected(obs) == ["ugv0 is not at a rendezvous point"] and obs.robots["uav0"].mode == RobotMode.DOCKED
    obs = _run(sim, {"ugv0": FollowPath((0, 1, 2, 3, 4))}, 45)
    assert obs.robots["ugv0"].node == 4 and not obs.robots["ugv0"].moving
    obs = _run(sim, {"uav0": Undock()}, 6)
    assert obs.robots["uav0"].mode == RobotMode.ACTIVE
    obs = _run(sim, {"ugv0": FollowPath((4, 5, 6))}, 25)  # on to node 6, which is not one
    xy = obs.robots["ugv0"].position
    _run(sim, {"uav0": GoToPoint(xy)}, 15)
    obs = sim.step({"uav0": Dock("ugv0")})
    assert _rejected(obs) == ["ugv0 is not at a rendezvous point"]
    obs = _run(sim, {"ugv0": FollowPath((6, 5))}, 12)
    _run(sim, {"uav0": GoToPoint(obs.robots["ugv0"].position)}, 8)
    obs = sim.step({"uav0": Dock("ugv0")})
    assert obs.robots["uav0"].mode == RobotMode.DOCKING


def test_with_the_flag_off_rendezvous_points_do_not_limit_docking():
    sim = Simulator(_with_rendezvous(make_line_scenario(), [4, 5], only=False))
    obs = _run(sim, {"uav0": Undock()}, 6)
    assert obs.robots["uav0"].mode == RobotMode.ACTIVE


# ------------------------------------------------------------------ the UGV's stops
def _ugv_on(route, rv_nodes, only=True):
    """A ``ugv_timed_route`` controller at the start of ``route`` on the line scenario, with
    rendezvous points at ``rv_nodes``."""
    from marsupial_search.controllers.ugv_timed_route import TimedRouteUgv
    sc = _with_rendezvous(make_line_scenario(), rv_nodes, only)
    sim = Simulator(sc, SimConfig(radio=RadioConfig(range_m={t: 1000.0 for t in RobotType})))
    ugv = TimedRouteUgv()
    ugv.reset("ugv0", sim.setup)
    ugv.nodes, ugv.extend_failed = list(route), True  # keep the route as given
    pos = tuple(ugv.road.positions[route[0]])
    s = RobotState("ugv0", RobotType.UGV, pos, RobotMode.ACTIVE, 1e5, 1e5, False, route[0], route[0], (), (), None)
    return ugv, s


def _booking(ugv, land_idx, t_land, slack_s=100.0):
    from marsupial_search.controllers.dock_booking import Booking
    return Booking("uav0", 1, ugv.version, land_idx, t_land, 500.0, slack_s, ())


@pytest.mark.parametrize("only", [True, False])
def test_the_ugv_books_landings_and_take_offs_only_at_rendezvous_points(only):
    rv = [3, 8, 9, 15, 19]
    ugv, s = _ugv_on(range(20), rv, only)
    arr = ugv._times(s, 0.0)
    assert ugv._accept(_booking(ugv, 5, float(arr[5])), s, 0.0) == (not only)
    if not only:
        assert "rv" not in ugv._plan_payload(s, 0.0)
        return
    assert ugv._accept(_booking(ugv, 8, float(arr[8])), s, 0.0)
    b, arr = ugv.bookings["uav0"], ugv._times(s, 0.0)
    # The take-off: the first rendezvous point the UGV reaches once the battery is swapped (9 and 15 are too soon).
    assert b["off_idx"] == 19 and arr[15] < b["t_ready"] <= arr[19]
    assert ugv._plan_payload(s, 0.0)["rv"] == [i for i, n in enumerate(ugv.nodes) if n in rv]


def test_the_ugv_waits_for_the_swap_where_the_next_rendezvous_point_is_far():
    ugv, s = _ugv_on(range(20), [3, 8])  # none after node 8: wait there
    arr = ugv._times(s, 0.0)
    assert ugv._accept(_booking(ugv, 8, float(arr[8])), s, 0.0)
    b = ugv.bookings["uav0"]
    assert b["off_idx"] == 8 and [st["kind"] for st in ugv.stops[8]] == ["land", "takeoff"]
    arr = ugv._times(s, 0.0)
    assert arr[9] - arr[8] >= b["t_ready"] - b["t_land"]  # it stands at node 8 until the swap is done


def test_another_uav_may_land_right_after_a_take_off_at_the_same_rendezvous_point():
    from marsupial_search.controllers.dock_booking import Booking
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    ugv, s = _ugv_on(range(20), [8])
    ugv.stops[8] = [{"kind": "takeoff", "uav": "uav1", "ready": 0.0}]  # uav1 docked, leaves at node 8
    pay = ugv._plan_payload(s, 0.0)
    assert pay["pin"] == 8 and pay["handover"][0] == 8 and pay["handover"][1] > pay["arrive"][8]
    # uav0 sees the hand-over and may book node 8 (no later rendezvous point on the route)
    uav = GreedyTourUav()
    uav.reset("uav0", ugv.setup)
    uav.plan = {**pay, "t": 0.0}
    uav._open_handover()
    assert uav.plan["pin"] == 7 and uav.plan["arrive"][8] == pay["handover"][1]
    sortie = uav.plan_sortie(tuple(ugv.road.positions[0]), 1.0, 2000.0, 1.0)
    assert sortie is not None and sortie.land_idx == 8
    b = Booking("uav0", 1, ugv.version, 8, sortie.t_land, 500.0, 100.0, ())
    assert ugv._accept(b, s, 0.0) and [st["uav"] for st in ugv.stops[8]] == ["uav1", "uav0", "uav0"]
    # not for the UAV taking off there
    ugv2, s2 = _ugv_on(range(20), [8])
    ugv2.stops[8] = [{"kind": "takeoff", "uav": "uav0", "ready": 0.0}]
    assert not ugv2._accept(Booking("uav0", 1, ugv2.version, 8, 100.0, 500.0, 100.0, ()), s2, 0.0)


def test_a_take_off_off_a_rendezvous_point_moves_on_to_the_next_one():
    ugv, s = _ugv_on(range(20), [6, 12])
    ugv.stops[0] = [{"kind": "takeoff", "uav": "uav0", "ready": 0.0}]  # docked where the UGV starts
    ugv._push_takeoffs(s, 0.0)
    assert ugv.stops.get(0) == [] and [st["uav"] for st in ugv.stops[6]] == ["uav0"]


def test_a_uav_picks_its_landing_among_the_rendezvous_points_the_plan_lists():
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    ugv, s = _ugv_on(range(20), [11, 17])
    uav = GreedyTourUav()
    uav.reset("uav0", ugv.setup)
    uav.plan = {**ugv._plan_payload(s, 0.0), "t": 0.0}
    sortie = uav.plan_sortie(tuple(ugv.road.positions[0]), 1.0, 2000.0, 1.0)
    assert sortie is not None and sortie.land_idx in (11, 17)


# ------------------------------------------------------------------ whole missions
def _small(seed, **kw):
    from marsupial_search.sim import generate_scenario
    from marsupial_search.sim.scenario_bases import small
    cfg = dataclasses.replace(small(seed), road_unmapped_fraction=0.1, road_blocked_fraction=0.05, **kw)
    return generate_scenario(dataclasses.replace(cfg, docking=dataclasses.replace(cfg.docking, rendezvous_points_only=True)))


@pytest.mark.parametrize("team", ["decentralised", "joint_planner"])
def test_teams_dock_only_at_rendezvous_points_and_are_never_refused(team):
    from marsupial_search.controllers import GREEDY_TEAM, make_team
    sc = _small(3)
    rv = sc.true_road(blocked=False).rendezvous
    node = {}  # time -> the UGV's node

    def watch(sim, obs):
        node[obs.time] = obs.robots["ugv0"].node

    sim = Simulator(sc, SimConfig(max_time_s=1800.0, target=False))  # (nothing to find: it flies its sorties)
    res = sim.run(make_team(GREEDY_TEAM if team == "decentralised" else team), callback=watch)
    assert res.summary()["rejected"] == 0
    at = [node[e.time] for e in sim.events if e.type in (EventType.DOCK_STARTED, EventType.UNDOCK_STARTED)]
    assert at and all(n is not None and rv[n] for n in at)


def test_with_no_rendezvous_point_the_ugv_searches_with_the_uav_aboard():
    from marsupial_search.controllers import GREEDY_TEAM, make_team
    sc = _small(5, rendezvous_guaranteed_spacing_m=0.0)
    assert not sc.true_road(blocked=False).rendezvous.any()  # tree cover everywhere, and none made
    sim = Simulator(sc, SimConfig(max_time_s=600.0))
    s = sim.run(make_team(GREEDY_TEAM)).summary()
    assert s["rejected"] == 0 and s["ugv_distance_m"] > 500.0 and s["sorties"] == 0


def test_the_joint_planner_loses_no_uav_where_its_greedy_route_avoids_rendezvous_points():
    # On this map the greedy route kept going round a dead-end spur before the only rendezvous point
    # near it, while a UAV hovered there waiting to land: a plan that drives there first saves it.
    from marsupial_search.controllers import make_team
    from marsupial_search.sim import ScenarioConfig, generate_scenario
    sc = generate_scenario(ScenarioConfig(size_m=(2500.0, 2500.0), n_urban=2, urban_half_size_m=(200.0, 300.0),
                                          n_rural_nodes=25, seed=3))
    assert sc.docking.rendezvous_points_only  # (the default)
    res = Simulator(sc, SimConfig(terminate_on=(), max_time_s=2 * 3600)).run(
        make_team("joint_planner", {"joint_planner": {"iterations": 100}}))
    s = res.summary()
    assert s["depleted"] == 0 and s["rejected"] == 0 and s["sorties"] >= 6 and s["searched_prob"] > 0.8


# ------------------------------------------- no rendezvous point in reach: the UAV stays on
def test_a_docked_uav_books_no_landing_it_cannot_reach_and_stays_on():
    # It used to book the earliest anyway, take off and run flat waiting there (large_car_mismatch:
    # the UGV's route may run 40 min past no rendezvous point).
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    ugv, s = _ugv_on(range(20), [17])
    uav = GreedyTourUav()
    uav.reset("uav0", ugv.setup)
    uav.plan = {**ugv._plan_payload(s, 0.0), "t": 0.0}
    uav.phase = "docked"
    start = tuple(ugv.road.positions[0])
    assert uav.plan_sortie(start, 1.0, 300.0, 1.0) is None  # 100 s of flight above its reserve: node 17 is 170 s away
    assert not uav._may_undock()
    sortie = uav.plan_sortie(start, 1.0, 2000.0, 1.0)  # (full: it books node 17)
    assert sortie is not None and sortie.land_idx == 17
    uav.phase = "airborne"  # in the air it must land somewhere: still the earliest
    assert uav.plan_sortie(start, 1.0, 300.0, 1.0) is not None


def test_the_ugv_carries_a_uav_that_books_no_landing_on_to_the_next_rendezvous_point():
    ugv, s = _ugv_on(range(20), [0, 6, 12])
    s = dataclasses.replace(s, docked_uav="uav0")
    ugv.stops[0] = [{"kind": "takeoff", "uav": "uav0", "ready": 0.0}]
    ugv._ride_along(s, 0.0)
    ugv._ride_along(s, ugv.cfg.call_timeout_s)  # it waits that long for a booking
    assert [st["uav"] for st in ugv.stops[0]] == ["uav0"]
    ugv._ride_along(s, ugv.cfg.call_timeout_s + 1.0)
    assert not ugv.stops[0] and [st["uav"] for st in ugv.stops[6]] == ["uav0"]
    ugv._pull_takeoffs(s, 30.0)  # (not pulled back to where the UGV is)
    assert not ugv.stops[0]
    # Not with a landing booked, nor for a standby UAV (it leaves only when called).
    for booked in (True, False):
        ugv, s2 = _ugv_on(range(20), [0, 6, 12])
        ugv.stops[0] = [{"kind": "takeoff", "uav": "uav0", "ready": 0.0}]
        if booked:
            ugv.bookings["uav0"] = {}
        else:
            ugv.standby.add("uav0")
        ugv._ride_along(dataclasses.replace(s2, docked_uav="uav0"), 0.0)
        ugv._ride_along(dataclasses.replace(s2, docked_uav="uav0"), 100.0)
        assert [st["uav"] for st in ugv.stops[0]] == ["uav0"]


def test_the_ugv_route_keeps_a_rendezvous_point_in_reach_of_the_uavs():
    # UAVs with 500 energy fly 300 s with their reserve: the route may run 150 s (750 m) past the last
    # rendezvous point. The search route took no account of them, and on the large maps ran 30-40 min
    # past none, with the UAVs running flat waiting for one.
    from marsupial_search.controllers.ugv_timed_route import TimedRouteUgv
    for only in (True, False):
        sc = _with_rendezvous(make_line_scenario(uav_capacity=500.0), [0], only)
        ugv = TimedRouteUgv()
        ugv.reset("ugv0", Simulator(sc, SimConfig()).setup)
        ugv.nodes = list(range(20))
        ugv._rendezvous_in_reach(0)
        if not only:
            assert ugv.nodes == list(range(20))
            continue
        # on to node 15 (750 m), then back the shortest way to node 0
        assert ugv.nodes == list(range(16)) + list(range(14, -1, -1))


def test_rendezvous_reach_follows_the_speeds_and_battery():
    from marsupial_search.core import EnergySpec, rendezvous_reach
    e = EnergySpec(capacity=2000, idle_power=1.0, energy_per_m=0.04)
    r = rendezvous_reach(5.0, 10.0, e, reserve_fraction=0.1, slack_s=90.0)
    assert r.soft_m == pytest.approx(5.0 * (90 + 200))  # the UGV's drive while the UAV hovers on slack + reserve
    assert r.hard_m == pytest.approx(0.5 * 1800 / 1.4 * 5.0)  # half the flight at full speed, less the reserve
    big = rendezvous_reach(5.0, 10.0, dataclasses.replace(e, capacity=4000), 0.1, 90.0)
    assert big.hard_m == pytest.approx(2 * r.hard_m) and big.soft_m > r.soft_m
    assert rendezvous_reach(10.0, 10.0, e, 0.1, 90.0).hard_m == pytest.approx(2 * r.hard_m)
    assert rendezvous_reach(5.0, 10.0, e, 0.0, 0.0).soft_m == 0.0


def test_blockage_detours_measure_the_way_round_each_node_that_may_be_blocked():
    from marsupial_search.core import BlockageDetours
    # A-B-C along the bottom, a loop A-D-E-C above it, and a spur C-F.
    xy = [(0, 0), (100, 0), (200, 0), (0, 100), (200, 100), (300, 0)]
    A, B, C, D, E, F = range(6)
    g = TraversabilityGraph(np.array(xy, float), np.array([(A, B), (B, C), (A, D), (D, E), (E, C), (C, F)]))
    d = BlockageDetours.of(g)
    # B: A-D-E-C (400 m) for A-B-C (200 m); A: B-C-E-D (400 m) for B-A-D (200 m); D and E: no longer.
    # C is never blocked (it would cut off F), and F is a dead end: no way passes through it.
    assert sorted(d.detours_m) == pytest.approx([0.0, 0.0, 200.0, 200.0])
    assert d.spacing_m == pytest.approx(700 / 6)
    assert d.ratio == pytest.approx(100 / (700 / 6))


def test_rendezvous_reach_with_blockages():
    from marsupial_search.core import BlockageDetours, EnergySpec, rendezvous_reach
    e = EnergySpec(capacity=2000, idle_power=1.0, energy_per_m=0.04)
    clear = rendezvous_reach(5.0, 10.0, e, 0.1, 90.0)
    d = BlockageDetours(50.0, np.array([100.0, 300.0, 2000.0]))  # ratio 16
    with pytest.raises(ValueError):
        rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, blocked_fraction=0.05)
    assert rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.0, d) == clear
    r = rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.05, d)
    assert r.soft_m == pytest.approx(clear.soft_m / 1.8) and r.hard_m == pytest.approx(clear.hard_m / 1.8)
    # With confidence: the drive (gap + detours met) stays within the limit that often; stricter asks less.
    q = rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.05, d, confidence=0.9)
    q2 = rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.02, d, confidence=0.9)
    assert 0 < q.soft_m < q2.soft_m < clear.soft_m and q.hard_m < q2.hard_m < clear.hard_m
    assert rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.05, d, confidence=0.99).soft_m < q.soft_m
    # Losses: every detour longer than the slack and reserve (1450 m) loses a UAV out of contact, so the
    # bound is the chance of meeting one in a flight's driving (6429 m): 1 - exp(-p W / spacing).
    long = BlockageDetours(50.0, np.array([2000.0]))
    w = 5.0 * 1800 / 1.4
    for p in (0.002, 0.01):
        assert rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, p, long).loss_per_flight == \
            pytest.approx(1 - np.exp(-p * w / 50.0), abs=0.01)
    assert r.loss_per_flight > rendezvous_reach(5.0, 10.0, e, 0.1, 90.0, 0.01, d).loss_per_flight > 0
