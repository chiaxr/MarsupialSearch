"""Road-map mismatch: the robots get a prior road map; the true roads have blocked nodes and roads missing from it."""

import dataclasses

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from conftest import make_line_scenario
from marsupial_search.controllers import GREEDY_TEAM, make_team
from marsupial_search.controllers.common import bypass
from marsupial_search.core import EventType, FollowPath, GraphKnowledge, RobotType, Terrain, TraversabilityGraph
from marsupial_search.sim import MapMismatch, SimConfig, Simulator, generate_scenario, resample_target
from marsupial_search.sim.scenario_bases import large, small


def _ladder() -> TraversabilityGraph:
    # 0 - 1 - 2 - 3
    # |   |   |   |
    # 4 - 5 - 6 - 7
    pos = np.array([[x, y] for y in (1, 0) for x in range(4)], float)
    edges = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return TraversabilityGraph(pos, np.array(edges))


def test_blocked_nodes_keep_their_index_and_new_nodes_are_appended():
    g = _ladder().with_changes(blocked=[1], new_nodes={9: (4.0, 1.0)}, new_edges=[(3, 9)])
    assert g.n_nodes == 10 and g.neighbors(1) == [] and not g.has_edge(0, 1)
    assert g.blocked[1] and g.blocked[8] and np.isnan(g.positions[8]).all()  # 8: a placeholder, not yet known
    path, d = g.shortest_path(0, 9)
    assert g.has_edge(3, 9) and path[:3] == [0, 4, 5] and path[-2:] == [3, 9] and d == pytest.approx(6.0)
    assert g.nearest_node((1.0, 1.1)) != 1 and 1 not in g.nodes_within((1.0, 1.0), 0.5)
    assert list(g.nearest_nodes(np.array([[1.0, 1.0], [4.0, 1.0]]))) in ([0, 9], [2, 9])


def test_graph_knowledge_accumulates_and_reports_what_another_lacks():
    prior = _ladder()
    a, b = GraphKnowledge(prior), GraphKnowledge(prior)
    assert not a and a.graph is prior
    assert a.add(blocked=[1], new_nodes={8: (4.0, 1.0)}, new_edges=[(8, 3)])
    assert not a.add(blocked=[1])  # nothing new
    assert a.graph.n_nodes == 9 and a.graph.has_edge(3, 8) and not a.graph.has_edge(0, 1)
    b.add(blocked=[1])
    assert a.changes(exclude=b) == {"blocked": [], "new_nodes": {8: (4.0, 1.0)}, "new_edges": [(3, 8)]}
    b.add(**a.changes())
    assert b.changes() == a.changes()


def test_rendezvous_points_are_marked_on_the_graph_and_pass_on_with_the_finds():
    prior = _ladder().with_changes(rendezvous=[0, 3])
    assert prior.rendezvous.tolist() == [True, False, False, True, False, False, False, False]
    a, b = GraphKnowledge(prior), GraphKnowledge(prior)
    assert a.add(new_nodes={8: (4.0, 1.0)}, new_edges=[(8, 3)], rendezvous=[8])
    assert a.graph.rendezvous[[0, 3, 8]].all() and a.graph.rendezvous.sum() == 3
    assert not a.add(rendezvous=[8])  # nothing new
    b.add(new_nodes={8: (4.0, 1.0)}, new_edges=[(8, 3)])
    assert not b.graph.rendezvous[8] and a.changes(exclude=b)["rendezvous"] == [8]
    assert b.add(**a.changes(exclude=b)) and b.graph.rendezvous[8]


def test_bypass_goes_round_blocked_nodes_and_keeps_stops():
    g = _ladder().with_changes(blocked=[2])
    route, index = bypass(g, [0, 1, 2, 3, 7])
    assert route == [0, 1, 5, 6, 7] and list(index) == [0, 1, -1, -1, 4]
    # Not skipping a kept index: it rejoins at 3 even though going straight to 7 would be shorter.
    route, index = bypass(g, [0, 1, 2, 3, 7], keep=[3], budget=0.0)
    assert route[-2:] == [3, 7] and index[3] >= 0


def test_bypass_takes_a_planned_way_only_if_the_budget_allows_it():
    g = _ladder().with_changes(blocked=[2])
    def roundabout(a, b):  # a planner's way from 1 that goes round by 0 and 4: 2 longer than the shortest
        rest, d = g.shortest_path(4, b)
        return [1, 0] + rest, 2.0 + d
    # Budget 0: it rejoins at 7 (no longer than planned), and the roundabout way would be 2 longer.
    assert bypass(g, [0, 1, 2, 3, 7], budget=0.0, path_fn=roundabout)[0] == [0, 1, 5, 6, 7]
    # Budget 4: it rejoins at 3 (2 longer), and the roundabout way (2 longer still) fits what is left.
    assert bypass(g, [0, 1, 2, 3, 7], budget=4.0, path_fn=roundabout)[0] == [0, 1, 0, 4, 5, 6, 7, 3, 7]
    assert bypass(g, [0, 1, 2, 3, 7], budget=3.0, path_fn=roundabout)[0] == [0, 1, 5, 6, 7, 3, 7]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_generated_mismatch_keeps_every_road_reachable_and_the_target_confirmable(seed):
    cfg = dataclasses.replace(small(seed), road_unmapped_fraction=0.1, road_blocked_fraction=0.1)
    sc = generate_scenario(cfg)
    prior, mm = sc.graphs[RobotType.UGV], sc.road_mismatch
    assert len(mm.blocked) == round(0.1 * prior.n_nodes) and len(mm.new_nodes) >= round(0.09 * sc.true_road().n_nodes)
    assert min(mm.new_nodes) == prior.n_nodes and set(mm.new_nodes) == set(range(prior.n_nodes, max(mm.new_nodes) + 1))
    depot = sc.init["ugv0"].node
    assert depot not in mm.blocked
    for g in (prior, prior.with_changes(blocked=mm.blocked), sc.true_road()):  # one piece, blocked nodes aside
        assert connected_components(g.csr[~g.blocked][:, ~g.blocked], directed=False)[0] == 1
    # The target is within UGV sensor range of a mapped, passable road.
    passable = prior.with_changes(blocked=mm.blocked)
    pts = np.concatenate([np.linspace(passable.positions[a], passable.positions[b], 20) for a, b in passable.edges])
    rng = sc.robots["ugv0"].sensor.range_m
    assert np.hypot(*(pts - sc.target_xy).T).min() <= rng
    # The robots are only given the prior map.
    assert Simulator(sc).setup.graphs[RobotType.UGV] is prior


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_blocked_nodes_cut_off_no_more_than_road_cutoff_fraction(seed):
    cfg = dataclasses.replace(small(seed), road_unmapped_fraction=0.1, road_blocked_fraction=0.1,
                              road_cutoff_fraction=0.1)
    sc = generate_scenario(cfg)
    prior, mm = sc.graphs[RobotType.UGV], sc.road_mismatch
    true_road = sc.true_road()
    for g in (prior.with_changes(blocked=mm.blocked), true_road):
        open_ = ~g.blocked
        _, comp = connected_components(g.csr[open_][:, open_], directed=False)
        assert open_.sum() - np.bincount(comp).max() <= 0.1 * g.n_nodes
    reach = prior.with_changes(blocked=mm.blocked)
    _, comp = connected_components(reach.csr, directed=False)
    open_ = ~reach.blocked
    main = np.bincount(comp[open_]).argmax()
    assert sc.meta["road_cutoff_nodes"] == int((open_ & (comp != main)).sum())
    assert comp[sc.init["ugv0"].node] == main  # the UGV starts in the main part, and the target is within its reach
    pts = np.concatenate([np.linspace(reach.positions[a], reach.positions[b], 20) for a, b in reach.edges
                          if comp[a] == main])
    assert np.hypot(*(pts - sc.target_xy).T).min() <= sc.robots["ugv0"].sensor.range_m


@pytest.mark.parametrize("seed", [0, 1])
def test_a_grown_map_stays_connected_and_the_target_may_be_by_a_missing_road(seed):
    base = dataclasses.replace(small(seed), road_unmapped_fraction=0.7, target_object="car")
    assert generate_scenario(base).meta["road_unmapped_nodes"] < 0.6 * generate_scenario(base).true_road().n_nodes
    sc = generate_scenario(dataclasses.replace(base, road_unmapped_mode="grow", target_confirmable_roads="all"))
    prior, true_road = sc.graphs[RobotType.UGV], sc.true_road()
    assert 0.6 <= len(sc.road_mismatch.new_nodes) / true_road.n_nodes <= 0.72
    assert prior.n_components() == 1 and true_road.n_components() == 1
    # The target is within UGV sensor range of a true road (here, maybe only a missing one).
    pts = np.concatenate([np.linspace(true_road.positions[a], true_road.positions[b], 20) for a, b in true_road.edges])
    assert np.hypot(*(pts - sc.target_xy).T).min() <= sc.robots["ugv0"].sensor.range_m
    with pytest.raises(ValueError, match="target_confirmable_roads"):
        generate_scenario(dataclasses.replace(base, target_confirmable_roads="true"))
    with pytest.raises(ValueError, match="road_unmapped_mode"):
        generate_scenario(dataclasses.replace(base, road_unmapped_mode="grown"))


@pytest.mark.parametrize("seed", [0, 1])
def test_tracks_add_dead_ends_into_the_vegetation(seed):
    base = small(seed)
    plain, tracks = (generate_scenario(dataclasses.replace(base, track_roads=k)) for k in (0, 12))
    deg = lambda g: np.diff(g.csr.indptr)  # noqa: E731
    g0, g1 = plain.graphs[RobotType.UGV], tracks.graphs[RobotType.UGV]
    assert g1.n_components() == 1 and g1.n_nodes > g0.n_nodes
    assert (deg(g1) == 1).sum() >= (deg(g0) == 1).sum() + 6  # most tracks end in a dead end (some fork)
    # The tracks' dead ends lie outside towns, a road node spacing from the node before; the towns are as they were.
    new_leaf = (deg(g1) == 1) & (cKDTree(g0.positions).query(g1.positions)[0] > 1.0)
    xy = g1.positions[new_leaf]
    assert len(xy) >= 6 and (tracks.terrain[(xy[:, 1] // base.cell_m).astype(int), (xy[:, 0] // base.cell_m).astype(int)]
                             != int(Terrain.URBAN)).all()
    before = np.array([g1.positions[g1.neighbors(int(i))[0][0]] for i in np.flatnonzero(new_leaf)])
    assert np.allclose(np.hypot(*(xy - before).T), 0.99 * base.fleet.ugv_sensor_range)
    urban = int(Terrain.URBAN)
    assert ((plain.terrain == urban) == (tracks.terrain == urban)).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_unmapped_road_nodes_may_be_blocked_within_the_cutoff_share(seed):
    cfg = dataclasses.replace(small(seed), road_unmapped_fraction=0.5, road_unmapped_mode="grow", track_roads=8,
                              target_confirmable_roads="all", road_unmapped_blocked_fraction=0.1,
                              road_cutoff_fraction=0.05)
    sc = generate_scenario(cfg)
    prior, mm, true_road = sc.graphs[RobotType.UGV], sc.road_mismatch, sc.true_road()
    assert mm.blocked and min(mm.blocked) >= prior.n_nodes and set(mm.blocked) <= set(mm.new_nodes)
    assert len(mm.blocked) <= round(0.1 * len(mm.new_nodes))
    open_ = ~true_road.blocked
    _, comp = connected_components(true_road.csr[open_][:, open_], directed=False)
    assert open_.sum() - np.bincount(comp).max() <= 0.05 * true_road.n_nodes
    assert prior.n_components() == 1 and sc.meta["road_cutoff_nodes"] == 0  # the map itself is whole
    # The target is within UGV sensor range of a true road the UGV can reach.
    _, comp = connected_components(true_road.csr, directed=False)
    reach = comp == comp[sc.init["ugv0"].node]
    pts = np.concatenate([np.linspace(true_road.positions[a], true_road.positions[b], 20)
                          for a, b in true_road.edges if reach[a] and reach[b]])
    assert np.hypot(*(pts - sc.target_xy).T).min() <= sc.robots["ugv0"].sensor.range_m


@pytest.mark.parametrize("seed", [0, 1])
def test_trees_cover_unmapped_roads_more(seed):
    base = dataclasses.replace(small(seed), occlusion=True, road_unmapped_fraction=0.5, road_unmapped_mode="grow",
                               rendezvous_guaranteed_spacing_m=0.0)  # (no trees cleared for rendezvous points)
    plain, more = (generate_scenario(dataclasses.replace(base, road_canopy_unmapped=c)) for c in (None, 0.9))
    road = int(Terrain.ROAD)
    unmapped = (more.terrain == road) & (more.map_terrain != road)
    mapped = (more.terrain == road) & ~unmapped
    assert unmapped.any() and np.allclose(more.meta["tree_cover"][mapped], plain.meta["tree_cover"][mapped])
    assert np.allclose(more.meta["tree_cover"][unmapped], 0.9 / base.road_canopy * plain.meta["tree_cover"][unmapped])
    assert more.meta["tree_cover"][unmapped].mean() > more.meta["tree_cover"][mapped].mean()
    # The target's layers follow the canopy: under more trees, more of an unmapped road's mass is hidden from the air.
    from marsupial_search.core import Layer
    assert (more.layer_fractions[Layer.GROUND][unmapped] >= plain.layer_fractions[Layer.GROUND][unmapped] - 1e-12).all()


def test_some_maps_get_cut_off_regions():
    cut = [generate_scenario(dataclasses.replace(small(s), road_blocked_fraction=0.05, road_cutoff_fraction=0.1))
           .meta["road_cutoff_nodes"] for s in range(4)]
    assert max(cut) > 0
    assert [generate_scenario(dataclasses.replace(small(s), road_blocked_fraction=0.05)).meta["road_cutoff_nodes"]
            for s in range(4)] == [0] * 4


@pytest.mark.parametrize("seed", [0, 3])
def test_the_prior_and_the_robots_terrain_leave_out_missing_roads(seed):
    # No segmentation errors or blur: a car's prior is the road label plus the uniform background.
    cfg = dataclasses.replace(small(seed), target_object="car", road_unmapped_fraction=0.1,
                              prior_segmentation_error=0.0, prior_mask_blur_m=0.0)
    sc = generate_scenario(cfg)
    road = int(Terrain.ROAD)
    missing = (sc.terrain == road) & (sc.map_terrain != road)  # road cells only on missing roads
    assert missing.any() and (sc.map_terrain[sc.terrain != road] == sc.terrain[sc.terrain != road]).all()
    assert not (Simulator(sc).setup.terrain[missing] == road).any()
    background = sc.prior.min()
    assert np.allclose(sc.prior[missing], background) and (sc.prior[sc.map_terrain == road] > 2 * background).all()


def test_no_mismatch_by_default():
    sc = generate_scenario(small(0))
    assert not sc.road_mismatch and sc.true_road().n_nodes == sc.graphs[RobotType.UGV].n_nodes
    assert sc.map_terrain is None and Simulator(sc).setup.terrain.tolist() == sc.terrain.tolist()


def _mismatch_line():
    """The line scenario (road nodes 0-19, 50 m apart along y=500) with node 5 blocked and a road
    missing from the map: 20 at (125, 550) and 21 at (125, 600), off node 2."""
    sc = make_line_scenario()
    mm = MapMismatch(blocked=(5,), new_nodes={20: (125.0, 550.0), 21: (125.0, 600.0)},
                     new_edges=((2, 20), (20, 21)))
    return dataclasses.replace(sc, road_mismatch=mm)


def _run(sim, cmds, n):
    out = []
    for _ in range(n):
        out.append(sim.step(cmds))
        cmds = {}
    return out


def test_ugv_stops_before_a_blocked_node_and_finds_it():
    sim = Simulator(_mismatch_line(), SimConfig(target=False))
    obs = _run(sim, {"ugv0": FollowPath(tuple(range(9)))}, 60)
    blocked = [e for o in obs for e in o.events if e.type == EventType.PATH_BLOCKED]
    assert len(blocked) == 1 and blocked[0].robot_id == "ugv0"
    s = obs[-1].robots["ugv0"]
    assert s.node == 4 and not s.moving and s.path_remaining == (5, 6, 7, 8)  # waits there, path pending
    found = [u for o in obs for u in o.map_updates if u.robot_id == "ugv0" and u.blocked]
    assert [u.blocked for u in found] == [(5,)] and found[0].time <= blocked[0].time  # seen from 50 m away
    assert sim.result().robot_stats["ugv0"]["path_blocked"] == 1
    obs = _run(sim, {"ugv0": FollowPath((4, 3))}, 15)  # a new command replaces the pending path
    assert obs[-1].robots["ugv0"].node == 3


def test_robots_find_missing_roads_and_the_ugv_can_drive_them():
    sim = Simulator(_mismatch_line(), SimConfig(target=False))
    obs = sim.reset()
    assert sim.setup.graphs[RobotType.UGV].n_nodes == 20  # the map lacks 20 and 21
    obs = _run(sim, {"ugv0": FollowPath((0, 1, 2, 20, 21))}, 40)
    ups = [u for o in obs for u in o.map_updates if u.robot_id == "ugv0"]
    assert ups[0].new_nodes == {20: (125.0, 550.0), 21: (125.0, 600.0)} and ups[0].new_edges == ((2, 20), (20, 21))
    assert obs[-1].robots["ugv0"].node == 21
    assert sim.result().robot_stats["ugv0"]["map_changes_found"] == 2  # each node is found once per robot


def test_a_blocked_unmapped_node_is_found_with_its_road():
    sc = _mismatch_line()
    mm = dataclasses.replace(sc.road_mismatch, blocked=(5, 21))
    sim = Simulator(dataclasses.replace(sc, road_mismatch=mm), SimConfig(target=False))
    sim.reset()
    obs = _run(sim, {"ugv0": FollowPath((0, 1, 2, 20, 21))}, 40)
    ups = [u for o in obs for u in o.map_updates if u.robot_id == "ugv0"]
    k = GraphKnowledge(sim.setup.graphs[RobotType.UGV])
    for u in ups:
        k.add(u.blocked, u.new_nodes, u.new_edges)
    assert k.graph.blocked[21] and not k.graph.blocked[20] and k.new_nodes[21] == (125.0, 600.0)
    assert obs[-1].robots["ugv0"].node == 20  # it stops before the blockage


def test_a_missing_rendezvous_point_is_known_once_a_robot_looks_at_it():
    sc = _mismatch_line()
    sc = dataclasses.replace(sc, road_mismatch=dataclasses.replace(sc.road_mismatch, rendezvous=(20, 21)))
    assert sc.true_road().rendezvous[[20, 21]].all()
    sim = Simulator(sc, SimConfig(target=False))
    sim.reset()
    assert not sim.setup.graphs[RobotType.UGV].rendezvous.any()  # the map has neither
    obs = _run(sim, {"ugv0": FollowPath((0, 1, 2, 20, 21))}, 40)
    ups = [u for o in obs for u in o.map_updates if u.robot_id == "ugv0" and u.new_nodes]
    assert ups[0].rendezvous == (20,)  # 21 is only its far end: not looked at yet
    assert 21 in [n for u in ups[1:] for n in u.rendezvous]  # once it is
    k = GraphKnowledge(sim.setup.graphs[RobotType.UGV])
    for u in ups:
        k.add(u.blocked, u.new_nodes, u.new_edges, u.rendezvous)
    assert k.graph.rendezvous[[20, 21]].all() and k.graph.rendezvous.sum() == 2


@pytest.mark.parametrize("occlusion", [True, False])
def test_rendezvous_points_are_the_road_nodes_with_open_ground_round_them(occlusion):
    cfg = dataclasses.replace(large(1), road_unmapped_fraction=0.3, road_unmapped_mode="grow", track_roads=20,
                              occlusion=occlusion, road_canopy_unmapped=0.9)
    sc = generate_scenario(cfg)
    prior, mm, true = sc.graphs[RobotType.UGV], sc.road_mismatch, sc.true_road(blocked=False)
    n0 = prior.n_nodes
    assert (true.rendezvous[:n0] == prior.rendezvous).all() and set(mm.rendezvous) == set(np.flatnonzero(true.rendezvous[n0:]) + n0)
    assert 0.03 < true.rendezvous.mean() < 0.5 and len(mm.rendezvous) > 0
    if occlusion:  # open ground: no trees over the limit and no town within the clearance
        X, Y = sc.grid.cell_centers()
        cells = np.c_[X.ravel(), Y.ravel()]
        closed = ((sc.meta["tree_cover"] > cfg.rendezvous_max_canopy) | (sc.terrain == int(Terrain.URBAN))).ravel()
        for n in range(true.n_nodes):
            r, c = sc.grid.world_to_cell(*true.positions[n])
            near = np.hypot(*(cells - true.positions[n]).T) <= cfg.rendezvous_clearance_m
            near[r * sc.grid.shape[1] + c] = True
            assert true.rendezvous[n] == (not closed[near].any())
    else:  # the trees are there all the same: only what the sensors see changes (with occlusion, trees also
        # steer which roads go missing, so compare maps with none missing)
        off, on = (generate_scenario(dataclasses.replace(cfg, road_unmapped_fraction=0.0, occlusion=o)) for o in (False, True))
        assert sc.occlusion is None and off.graphs[RobotType.UGV].rendezvous.any()
        assert (off.graphs[RobotType.UGV].rendezvous == on.graphs[RobotType.UGV].rendezvous).all()
    looser = generate_scenario(dataclasses.replace(cfg, rendezvous_max_canopy=0.3))  # the rest of the map is unchanged
    assert looser.true_road(blocked=False).rendezvous.sum() > true.rendezvous.sum()
    assert np.array_equal(looser.true_road(blocked=False).positions, true.positions) and looser.target_xy == sc.target_xy


@pytest.mark.parametrize("seed", [2, 5])
def test_trees_are_cleared_so_every_road_node_has_a_rendezvous_point_near_it(seed):
    from scipy.sparse.csgraph import dijkstra
    cfg = small(seed)
    sc, bare = generate_scenario(cfg), generate_scenario(dataclasses.replace(cfg, rendezvous_guaranteed_spacing_m=0.0))
    g = sc.true_road(blocked=False)
    d = dijkstra(g.csr, directed=False, indices=np.flatnonzero(g.rendezvous), min_only=True)
    X, Y = sc.grid.cell_centers()
    town = (sc.terrain == int(Terrain.URBAN)).ravel()
    near_town = np.array([town[js].any() for js in cKDTree(np.c_[X.ravel(), Y.ravel()]).query_ball_point(
        g.positions, cfg.rendezvous_clearance_m)])
    assert d[~near_town].max() <= cfg.rendezvous_guaranteed_spacing_m / 2 + 1e-6
    # only by clearing trees: the points there are kept, and the tree cover only ever goes down
    tc, tc0 = sc.meta["tree_cover"], bare.meta["tree_cover"]
    assert (tc <= tc0).all() and (tc < tc0).any() and g.rendezvous.sum() > bare.true_road(blocked=False).rendezvous.sum()
    assert (g.rendezvous >= bare.true_road(blocked=False).rendezvous).all()
    assert np.array_equal(g.positions, bare.true_road(blocked=False).positions)


def test_tree_clearing_never_leaves_a_node_past_the_practical_reach():
    """The guarantee is the smaller of half the spacing and FleetConfig.rendezvous_reach().soft_m (a slow
    UGV here, so the reach binds on the small map)."""
    from scipy.sparse.csgraph import dijkstra
    from marsupial_search.sim.generator import FleetConfig
    cfg = small(2)
    cfg = dataclasses.replace(cfg, rendezvous_guaranteed_spacing_m=10_000.0,
                              fleet=dataclasses.replace(cfg.fleet, ugv_speed=1.0))
    reach = cfg.fleet.rendezvous_reach().soft_m
    assert reach == pytest.approx(290.0) and reach < cfg.rendezvous_guaranteed_spacing_m / 2
    sc = generate_scenario(cfg)
    g = sc.true_road(blocked=False)
    d = dijkstra(g.csr, directed=False, indices=np.flatnonzero(g.rendezvous), min_only=True)
    X, Y = sc.grid.cell_centers()
    town = (sc.terrain == int(Terrain.URBAN)).ravel()
    near_town = np.array([town[js].any() for js in cKDTree(np.c_[X.ravel(), Y.ravel()]).query_ball_point(
        g.positions, cfg.rendezvous_clearance_m)])
    assert 0 < d[~near_town].max() <= reach + 1e-6


@pytest.fixture(scope="module")
def mismatch_scenario():
    return generate_scenario(dataclasses.replace(small(5), road_unmapped_fraction=0.1, road_blocked_fraction=0.05))


def test_uavs_and_the_ugv_share_what_they_find(mismatch_scenario):
    team = make_team(GREEDY_TEAM)
    found: dict[str, set] = {"ugv": set(), "uav": set()}
    ugv_found_at: dict[int, float] = {}

    def watch(sim, obs):
        for u in obs.map_updates:
            found["ugv" if u.robot_id == "ugv0" else "uav"].update(u.blocked)
            if u.robot_id == "ugv0":
                ugv_found_at.update({b: u.time for b in u.blocked})

    res = Simulator(mismatch_scenario, SimConfig()).run(team, callback=watch)
    assert res.outcome == "found"
    only_uav = found["uav"] - found["ugv"]
    assert only_uav and only_uav <= team.robots["ugv0"].roads.blocked  # reported to the UGV
    # The UGV's plan carries what it knows, so the UAVs plan on it (and stop reporting what it has).
    known = {b for b, t in ugv_found_at.items() if t < res.time_s - 10.0}
    assert known
    for uav in ("uav0", "uav1"):
        assert known <= team.robots[uav].roads.blocked and known <= team.robots[uav].ugv_roads.blocked


@pytest.mark.parametrize("team", ["joint_planner", "decentralised"])
def test_teams_find_the_target_despite_a_wrong_map(mismatch_scenario, team):
    res = Simulator(mismatch_scenario, SimConfig()).run(make_team(GREEDY_TEAM if team == "decentralised" else team))
    s = res.summary()
    assert res.outcome == "found" and s["depleted"] == 0 and s["rejected"] == 0
    assert s["map_changes_found"] > 0


# --------------------------------------------------------------------------- recovery
def _ladder_scenario():
    """The line scenario with a second road 50 m above it (y=550, nodes 20-39), joined by a rung at every node."""
    sc = make_line_scenario()
    top = sc.graphs[RobotType.UGV]
    pos = np.concatenate([top.positions, top.positions + [0.0, 50.0]])
    rungs = np.stack([np.arange(20), np.arange(20, 40)], 1)
    edges = np.concatenate([top.edges, top.edges + 20, rungs])
    return dataclasses.replace(sc, graphs={**sc.graphs, RobotType.UGV: TraversabilityGraph(pos, edges, "road")})


def _ugv_on(route, radio_m, now=0.0):
    """A ``ugv_timed_route`` controller at the start of ``route``, with ``radio_m`` radio range."""
    from marsupial_search.controllers.ugv_timed_route import TimedRouteUgv
    from marsupial_search.core import RobotMode, RobotState
    from marsupial_search.sim.radio import RadioConfig
    sim = Simulator(_ladder_scenario(), SimConfig(radio=RadioConfig(range_m={t: radio_m for t in RobotType})))
    ugv = TimedRouteUgv()
    ugv.reset("ugv0", sim.setup)
    ugv.nodes, ugv.extend_failed = list(route), True  # keep the route as given
    pos = tuple(ugv.road.positions[route[0]])
    s = RobotState("ugv0", RobotType.UGV, pos, RobotMode.ACTIVE, 1e5, 1e5, False, route[0], route[0], (), (), None)
    return ugv, s


def _book(ugv, s, land_idx, t_land, slack_s, now=0.0):
    from marsupial_search.controllers.dock_booking import Booking
    assert ugv._accept(Booking("uav0", 1, ugv.version, land_idx, t_land, 500.0, slack_s, ()), s, now)
    return ugv.bookings["uav0"]


def _check_stops(ugv):
    b = ugv.bookings["uav0"]
    assert [st["kind"] for st in ugv.stops[b["land_idx"]]] == ["land"]
    assert [st["kind"] for st in ugv.stops[b["off_idx"]]] == ["takeoff"] and b["off_idx"] > b["land_idx"]
    assert all(ugv.road.has_edge(a, c) or a == c for a, c in zip(ugv.nodes, ugv.nodes[1:]))


@pytest.mark.parametrize("radio_m", [1000.0, 60.0])
def test_a_landing_on_a_blocked_node_moves_to_where_the_uav_is_met(radio_m):
    ugv, s = _ugv_on(range(20), radio_m)
    t_land = float(ugv._times(s, 0.0)[10])
    b = _book(ugv, s, 10, t_land, slack_s=200.0)
    ugv.roads.add(blocked=[10])
    ugv._check_map(s, 1.0)  # the UGV goes round node 10 on the other road
    assert b["land_node"] != 10 and not ugv.road.blocked[b["land_node"]]
    # Out of touch (no status from the UAV): met within radio range of node 10, where it will wait.
    assert np.hypot(*(ugv.road.positions[b["land_node"]] - ugv.road.positions[10])) <= radio_m
    assert b["t_land"] <= t_land + 200.0 and b["slack"] > 0
    _check_stops(ugv)
    # The take-off is at the first node the UGV reaches once the battery is swapped.
    arr = ugv._times(s, 1.0)
    assert arr[b["off_idx"]] >= b["t_ready"] and arr[b["off_idx"] - 1] < b["t_ready"]


def test_a_re_route_drops_emptied_stops_past_the_routes_end():
    # A stop emptied (its landing moved or cancelled) stays in ``stops`` as an empty list, and
    # _replan_tail, which keeps the route only up to the last stop that is not empty, may cut the
    # route before it. A re-route then looked it up past the end of the route (large_car_mismatch
    # with 5 % blocked, near/far scouts, map 3: IndexError).
    ugv, s = _ugv_on(range(20), 1000.0)
    b = _book(ugv, s, 10, float(ugv._times(s, 0.0)[10]), slack_s=200.0)
    ugv.stops[40] = []
    ugv.roads.add(blocked=[5])
    ugv._check_map(s, 1.0)
    assert max(ugv.stops) < len(ugv.nodes) and all(ugv.stops.values())
    assert not ugv.road.blocked[b["land_node"]]
    _check_stops(ugv)


def test_a_landing_the_uav_cannot_wait_for_moves_to_where_the_ugv_meets_it_in_time():
    # The route drives to the end of the road and back; the UAV waits at node 5 long before the
    # UGV gets back there, and cannot hover that long.
    route = list(range(20)) + list(range(18, 4, -1))
    ugv, s = _ugv_on(route, 1000.0)
    j0 = len(route) - 1
    b = _book(ugv, s, j0, 120.0, slack_s=30.0)
    ugv._check_landings(s, 1.0)
    assert b["land_idx"] < j0 and b["t_land"] <= 120.0 + 30.0  # met on the way out, in time
    _check_stops(ugv)


def test_a_moved_landing_stays_put_once_the_uav_is_out_of_touch():
    # The UAV (in touch) is free at node 5 long before the UGV gets to its landing at node 15, and
    # cannot hover that long: the landing moves to where the UGV meets it near node 5. Once out of
    # touch, the UGV used to plan on the UAV being at node 15 by the booked time, as first booked,
    # and moved the landing back there, to wait for it (small_car_scout map 0: 16 min).
    ugv, s = _ugv_on(range(20), 1000.0)
    b = _book(ugv, s, 15, float(ugv._times(s, 0.0)[15]), slack_s=30.0)
    ugv.peers["uav0"] = {"t": 1.0, "free": (*ugv.road.positions[5], 40.0, 30.0)}
    ugv._check_landings(s, 1.0)
    moved = b["land_idx"], b["t_land"]
    assert b["land_idx"] < 8 and b["t_land"] < 100.0
    assert b["free"][:2] == tuple(ugv.road.positions[b["land_node"]]) and b["free"][2] == b["t_land"]
    ugv.peers["uav0"]["t"] = -100.0  # out of touch
    ugv._check_landings(s, 1.0)
    assert (b["land_idx"], b["t_land"]) == moved
    _check_stops(ugv)


def test_the_ugv_takes_the_shortest_way_to_a_uav_it_would_reach_too_late():
    # Along the upper road to node 9, back along the lower one and up to land at node 12: the UGV
    # gets there long after the UAV can wait. Out of touch, with a 40 m radio, the UAV can only be
    # met at node 12 itself, so the UGV drives straight there.
    route = list(range(10)) + list(range(29, 40)) + list(range(19, 11, -1))
    ugv, s = _ugv_on(route, 40.0)
    b = _book(ugv, s, len(route) - 1, 150.0, slack_s=30.0)
    ugv._check_landings(s, 1.0)
    assert b["land_node"] == 12 and b["t_land"] <= 150.0 + 30.0
    assert ugv.nodes[:b["land_idx"] + 1] == list(range(13))
    _check_stops(ugv)


def test_a_uav_flies_straight_to_a_ugv_that_waits_for_it():
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    from marsupial_search.core import GoToPoint, RobotMode, RobotState
    sim = Simulator(_ladder_scenario(), SimConfig())
    uav = GreedyTourUav()
    uav.reset("uav0", sim.setup)
    uav.phase, uav.booking, uav.waypoints, uav.tour = "sortie", {"t_land": 100.0, "land_node": 5}, [(275.0, 500.0)], []
    gs = {"pos": (325.0, 550.0), "holding": {"uav": "uav0", "kind": "land"}, "t": 50.0}
    s = RobotState("uav0", RobotType.UAV, (275.0, 500.0), RobotMode.ACTIVE, 1500.0, 2000.0, False, None, None, (), (),
                   None)
    cmds = []
    uav._step_sortie(s, 50.0, gs, cmds)
    assert cmds == [GoToPoint((325.0, 550.0))]


def test_an_out_of_touch_uav_waits_at_its_landing_even_down_to_its_reserve():
    from marsupial_search.controllers.dock_booking import BookingUavConfig
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    from marsupial_search.core import RobotMode, RobotState
    from marsupial_search.sim.radio import RadioConfig
    sim = Simulator(_ladder_scenario(), SimConfig(radio=RadioConfig(range_m={t: 300.0 for t in RobotType})))
    uav = GreedyTourUav(BookingUavConfig())
    uav.reset("uav0", sim.setup)
    land = tuple(uav.road.positions[10])  # (525, 500); the UGV's route runs along the top road from node 2
    uav.plan = {"cur": 2, "nodes": list(range(2, 20)), "queue": [], "version": 0, "t": 0.0}
    uav.phase, uav.booking, uav.waypoints, uav.tour = "sortie", {"land_idx": 10, "land_node": 10, "t_land": 60.0}, [land], []
    uav.peers["ugv0"] = gs = {"pos": tuple(uav.road.positions[2]), "t": 0.0, "done": False}  # last heard at t = 0

    def state(energy):
        return RobotState("uav0", RobotType.UAV, land, RobotMode.ACTIVE, energy, 2000.0, False, None, None, (), (), None)
    for energy, now in ((400.0, 100.0), (200.0, 101.0)):  # above its reserve, then down to it (10 %)
        cmds = []
        uav._step_sortie(state(energy), now, gs, cmds)  # out of touch: it waits where the UGV meets it
        assert uav.phase == "sortie" and cmds == [] and uav.waypoints == [land]


def test_out_of_touch_uavs_are_met_instead_of_landing_blind():
    # small map 0 with a 300 m radio: the UGV moves the landings of UAVs out of touch (detours
    # make it late). A UAV out of touch used to try landing blind, again and again.
    cfg = dataclasses.replace(small(0), target_object="car", road_unmapped_fraction=0.1, road_blocked_fraction=0.05)
    cfg = dataclasses.replace(cfg, docking=dataclasses.replace(cfg.docking, rendezvous_points_only=False))  # (the mission it was found on)
    sc = generate_scenario(cfg)
    from marsupial_search.sim.radio import RadioConfig
    res = Simulator(sc, SimConfig(radio=RadioConfig(range_m={t: 300.0 for t in RobotType}))) \
        .run(make_team(GREEDY_TEAM))
    s = res.summary()
    assert res.outcome == "found" and s["rejected"] == 0 and s["depleted"] == 0 and s["sorties"] >= 2


def test_a_landing_whose_take_off_a_re_route_put_at_the_same_node_can_still_move():
    # A re-route can put a take-off on its landing's index (the route between them skipped). The
    # UGV is there, and the landing node turns out blocked: the only place to meet is that index.
    ugv, s = _ugv_on(range(6), 1000.0)
    b = _book(ugv, s, 3, float(ugv._times(s, 0.0)[3]), slack_s=60.0)
    off = next(st for st in ugv.stops[b["off_idx"]] if st["kind"] == "takeoff")
    ugv.stops[b["off_idx"]].remove(off)
    ugv.stops[3].append(off)
    b["off_idx"], ugv.cur, b["moved"] = 3, 3, True
    from marsupial_search.core import RobotMode, RobotState
    pos = tuple(ugv.road.positions[3])
    s = RobotState("ugv0", RobotType.UGV, pos, RobotMode.ACTIVE, 1e5, 1e5, False, 3, 3, (), (), None)
    ugv._check_landings(s, 30.0)  # used to fail on an empty range of meeting points
    assert b["land_idx"] == 3
    # The landing comes first: the UGV used to wait there for the take-off of a UAV not yet on the dock.
    assert [st["kind"] for st in ugv.stops[3]] == ["land", "takeoff"]


def test_the_ugv_gives_up_on_a_landing_that_started_and_never_ended():
    # A UAV that runs out of energy while it lands sends nothing more: the UGV used to wait for it for good.
    ugv, s = _ugv_on(range(6), 1000.0)
    b = _book(ugv, s, 1, float(ugv._times(s, 0.0)[1]), slack_s=60.0)
    ugv.cur = 1
    ugv.stops[1][0]["started"] = 100.0
    dock = ugv.setup.docking.dock_duration_s
    ugv._give_up_late(s, 100.0 + dock + ugv.cfg.max_late_s - 1.0)
    assert "uav0" in ugv.bookings
    ugv._give_up_late(s, 100.0 + dock + ugv.cfg.max_late_s + 1.0)
    assert "uav0" not in ugv.bookings and not any(ugv.stops.values())


def test_a_found_road_node_no_robot_has_looked_at_is_a_frontier_worth_some_road():
    from marsupial_search.controllers.sortie_planner import SortieConfig, SortiePlanner
    from marsupial_search.core import BeliefMap
    sc = _mismatch_line()
    prior = sc.prior.copy()
    prior[20, :] *= 10.0  # the mapped road's row (y = 500) is likelier
    sc = dataclasses.replace(sc, prior=prior / prior.sum())
    setup = Simulator(sc).setup
    on = SortiePlanner(setup, setup.robots["ugv0"], setup.robots["uav0"], SortieConfig(frontier_length_m=200.0))
    off = SortiePlanner(setup, setup.robots["ugv0"], setup.robots["uav0"], SortieConfig(frontier_length_m=0.0))
    assert on.road_density > 0
    roads = GraphKnowledge(setup.graphs[RobotType.UGV])
    roads.add(new_nodes=dict(sc.road_mismatch.new_nodes), new_edges=sc.road_mismatch.new_edges)  # 20 seen, 21 its far end
    for P in (on, off):
        P.set_road(roads.graph)
    belief = BeliefMap(setup.grid, setup.prior, setup.layer_fractions)
    belief.looked[:, 22, 5] = 0.0  # a look searched node 20's cell (125, 550), not 21's (125, 600)
    assert on.frontiers(belief) == [21]
    extra = on.searchable_mass(belief) - off.searchable_mass(belief)
    cell = 24 * setup.grid.cols + 5  # node 21's
    assert extra[:, cell].sum() == pytest.approx(extra.sum()) and 0 < extra.sum() <= on.road_density * 200.0
    belief.looked[:, 24, 5] = 0.0  # now a robot has looked there: its road beyond is known
    assert on.frontiers(belief) == [] and np.allclose(on.searchable_mass(belief), off.searchable_mass(belief))


def test_a_blockage_call_also_searches_round_the_frontiers_near_the_cut_off_roads():
    from marsupial_search.controllers.uav_near_scout import NearScoutUav, NearScoutUavConfig
    sc = _mismatch_line()
    setup = Simulator(sc).setup
    for r, expect in ((150.0, True), (0.0, False)):
        uav = NearScoutUav(NearScoutUavConfig(trace_frontiers_m=r))
        uav.reset("uav0", setup)
        uav.roads.add(new_nodes=dict(sc.road_mismatch.new_nodes), new_edges=sc.road_mismatch.new_edges)
        uav.planner.set_road(uav.roads.graph)
        uav.belief.looked[:, 22, 5] = 0.0  # node 20 looked at, its far end 21 (125, 600) not: a frontier
        near, far = np.array([[125.0, 500.0]]), np.array([[600.0, 500.0]])  # 100 m and 480 m from it
        pts = uav._scout_points(near)
        assert (len(pts) == 2 and np.allclose(pts[1], uav.planner.road.positions[21])) == expect
        assert len(uav._scout_points(far)) == 1  # too far from the cut-off roads


def test_a_uav_tracing_frontiers_follows_a_road_it_finds_while_it_can_land_on_time():
    from marsupial_search.controllers.dock_booking import BookingUavConfig
    from marsupial_search.controllers.uav_greedy_tour import GreedyTourUav
    from marsupial_search.core import RobotMode, RobotState
    sc = _mismatch_line()  # missing road off node 2 (125, 500): 20 at (125, 550), 21 at (125, 600)
    sim = Simulator(sc, SimConfig())
    uav = GreedyTourUav(BookingUavConfig(trace_frontiers_m=120.0))
    uav.reset("uav0", sim.setup)
    uav.roads.add(new_nodes=dict(sc.road_mismatch.new_nodes), new_edges=sc.road_mismatch.new_edges)
    uav.road = uav.roads.graph
    uav.planner.set_road(uav.road)
    land = (475.0, 500.0)
    uav.phase, uav.booking, uav.waypoints, uav.tour = "sortie", {"t_land": 200.0, "land_node": 9}, [(300.0, 450.0), land], [7]
    s = RobotState("uav0", RobotType.UAV, (125.0, 500.0), RobotMode.ACTIVE, 1500.0, 2000.0, False, None, None, (), (), None)
    uav._trace_frontier(s, 0.0)
    assert uav.waypoints[0] == (125.0, 550.0) and uav.tour == [-1, 7] and uav.traced == {20}  # the nearer one first
    uav._trace_frontier(s, 0.0)
    assert len(uav.waypoints) == 3  # on its way to one: no other
    uav.waypoints.pop(0), uav.tour.pop(0)  # got there and looked
    uav.belief.looked[:, 22, 5] = 0.0
    s = dataclasses.replace(s, position=(125.0, 550.0))
    uav._trace_frontier(s, 10.0)
    assert uav.waypoints[0] == (125.0, 600.0) and uav.traced == {20, 21}
    uav.waypoints.pop(0), uav.tour.pop(0)
    uav.traced.clear()  # 21 again, but a detour there leaves too little time to land: it keeps its tour
    uav.booking["t_land"] = 10.0 + 38.0  # 380 m to fly at 10 m/s: straight to land is 353 m, via 21 at least 414 m
    before = list(uav.waypoints)
    uav._trace_frontier(s, 10.0)
    assert uav.waypoints == before and uav.traced == set()


def test_a_ugv_tracing_frontiers_drives_to_a_road_it_finds_while_no_uav_waits_past_its_slack():
    from marsupial_search.controllers.ugv_timed_route import TimedRouteUgv, UgvTimedRouteConfig
    from marsupial_search.core import RobotMode, RobotState
    sc = _mismatch_line()  # missing road off node 2 (125, 500): 20 at (125, 550), 21 at (125, 600)

    def ugv_at(start, slack_s=None):
        ugv = TimedRouteUgv(UgvTimedRouteConfig(trace_frontiers_m=120.0))
        ugv.reset("ugv0", Simulator(sc, SimConfig(target=False)).setup)
        ugv.nodes, ugv.extend_failed = list(range(start, 20)), True  # keep the route as given
        xy = tuple(ugv.road.positions[start])
        s = RobotState("ugv0", RobotType.UGV, xy, RobotMode.ACTIVE, 1e5, 1e5, False, start, start, (), (), None)
        b = _book(ugv, s, 5, float(ugv._times(s, 0.0)[5]), slack_s) if slack_s is not None else None
        ugv.roads.add(new_nodes=dict(sc.road_mismatch.new_nodes), new_edges=sc.road_mismatch.new_edges)
        ugv._check_map(s, 0.0)  # (new roads wait for the next re-plan)
        return ugv, s, b

    ugv, s, _ = ugv_at(1)  # no stop ahead: the way to the nearer frontier (100 m by road) replaces the route
    ugv._maybe_trace(s, 0.0)
    assert ugv.nodes[:3] == [1, 2, 20] and ugv.traced == {20} and ugv.trace_end == 2
    ugv._replan_tail(1.0, s)  # a re-plan keeps it
    assert ugv.nodes[:3] == [1, 2, 20]

    ugv, s, b = ugv_at(2, slack_s=1.0)  # 100 m there and back would keep the UAV waiting past its slack
    before = list(ugv.nodes)
    ugv._maybe_trace(s, 0.0)
    assert ugv.nodes == before and ugv.traced == set()

    ugv, s, b = ugv_at(2, slack_s=1000.0)
    t_land = b["t_land"]
    ugv._maybe_trace(s, 0.0)
    assert ugv.nodes[:4] == [2, 20, 2, 3] and ugv.traced == {20}
    assert b["land_idx"] == 7 and ugv.nodes[7] == 7 and [st["kind"] for st in ugv.stops[7]] == ["land"]
    assert b["t_land"] > t_land
    # At 20 it sees how the road goes on: 21, the next frontier, it drives to as well.
    ugv.cur, ugv.belief.looked[:, 22, 5] = 1, 0.0
    s = dataclasses.replace(s, position=(125.0, 550.0), node=20, last_node=20)
    ugv._maybe_trace(s, 10.0)
    assert ugv.nodes[:6] == [2, 20, 21, 20, 2, 3] and ugv.traced == {20, 21} and b["land_idx"] == 9
