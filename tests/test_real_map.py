"""Real maps: the local frame, building a map folder from OSM data (a synthetic Overpass reply, no
network), the road graph from lines, the edit layer, and missions on the result."""

import json

import numpy as np
import pytest
import yaml

from marsupial_search.controllers import DEFAULT_TEAM, GREEDY_TEAM, make_team
from marsupial_search.core import RobotType, Terrain
from marsupial_search.realmap import build_map, map_report
from marsupial_search.realmap.osm import assemble_rings, building_height, parse
from marsupial_search.sim import SCENARIO_BASES, SimConfig, Simulator, generate_scenario
from marsupial_search.sim.geo import LocalFrame
from marsupial_search.sim.map_dir import clip_polyline, road_graph_from_lines, write_geojson

CENTER, SIZE = (47.0, 8.0), 600.0
FRAME = LocalFrame.around(*CENTER, (SIZE, SIZE))


def _ll(pts):
    """Local (x, y) points -> Overpass geometry (lat/lon dicts)."""
    lonlat = FRAME.inverse_xy(np.asarray(pts, dtype=float))
    return [{"lat": float(la), "lon": float(lo)} for lo, la in np.round(lonlat, 7)]


def _square(x0, y0, w, h):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)]


def _osm_doc():
    els, nid = [], [0]

    def way(pts, **tags):
        nid[0] += 1
        els.append({"type": "way", "id": nid[0], "tags": tags, "geometry": _ll(pts)})

    # a junction at (300, 300): the east-west road is two ways meeting there; the north-south road passes
    # through it (a shared vertex)
    way([(0, 300), (150, 300), (300, 300)], highway="residential")
    way([(300, 300), (600, 300)], highway="secondary")
    way([(300, 0), (300, 300), (300, 450), (300, 600)], highway="tertiary")
    way([(300, 450), (450, 450), (450, 520)], highway="service")  # a dead-end spur
    # a bridge crossing the east-west road with no shared vertex: it must not join it
    way([(100, 0), (100, 600)], highway="trunk", bridge="yes")
    way([(500, 0), (500, 250)], highway="residential", tunnel="yes")
    way([(200, 0), (200, 250)], highway="footway")
    way([(550, 350), (550, 600)], highway="service", access="private")
    # buildings in the north-east quadrant: a town
    for x in range(330, 600, 40):
        for y in range(330, 600, 40):
            way(_square(x, y, 25, 25), building="house", **({"building:levels": "4"} if x > 450 else {}))
    way(_square(0, 0, 250, 250), natural="wood")  # trees in the south-west
    way(_square(400, 50, 100, 100), natural="water")  # a pond
    way(_square(150, 330, 100, 100), amenity="parking")
    # a forest multipolygon with a clearing (outer ring split over two ways), north-west
    outer1, outer2 = [(0, 350), (250, 350), (250, 600)], [(250, 600), (0, 600), (0, 350)]
    hole = _square(75, 425, 100, 100)
    els.append({"type": "relation", "id": 900, "tags": {"type": "multipolygon", "landuse": "forest"},
                "members": [{"type": "way", "role": "outer", "geometry": _ll(outer1)},
                            {"type": "way", "role": "outer", "geometry": _ll(outer2)},
                            {"type": "way", "role": "inner", "geometry": _ll(hole)}]})
    return {"osm3s": {"timestamp_osm_base": "2026-01-01T00:00:00Z"}, "elements": els}


def _build(tmp_path, **area):
    folder = tmp_path / "tiny"
    folder.mkdir(exist_ok=True)
    doc = {"name": "tiny", "center": list(CENTER), "size_m": [SIZE, SIZE], "cell_m": 25, **area}
    (folder / "area.yaml").write_text(yaml.safe_dump(doc))
    build_map(folder / "area.yaml", osm_doc=_osm_doc())
    return folder


def _scenario(folder, **over):
    cfg = SCENARIO_BASES["real"](0)
    cfg.map_dir = str(folder)
    for k, v in over.items():
        setattr(cfg, k, v)
    return generate_scenario(cfg)


def _edits(folder, *features):
    write_geojson(folder / "edits.geojson", [
        {"type": "Feature", "properties": {"edit": kind}, "geometry": geom} for kind, geom in features])


def _pt(x, y):
    return {"type": "Point", "coordinates": FRAME.inverse_xy([[x, y]])[0].tolist()}


def _line(*pts):
    return {"type": "LineString", "coordinates": FRAME.inverse_xy(pts).tolist()}


def _poly(*pts):
    return {"type": "Polygon", "coordinates": [FRAME.inverse_xy(list(pts) + [pts[0]]).tolist()]}


def _near(road, xy, r=1.0):
    return np.flatnonzero(np.linalg.norm(road.positions - np.asarray(xy, dtype=float), axis=1) < r)


# ------------------------------------------------------------------ frame and OSM parsing


def test_local_frame_matches_utm_and_round_trips():
    utm31 = LocalFrame(lat_0=0.0, lon_0=3.0, false_easting=500000.0, scale=0.9996)
    x, y = utm31.forward(3.0, 45.0)
    assert x == pytest.approx(500000.0) and y == pytest.approx(4982950.40, abs=0.01)
    x, y = utm31.forward(0.0, 0.0)
    assert x == pytest.approx(166021.44, abs=0.01) and y == pytest.approx(0.0, abs=1e-6)
    lon, lat = np.random.default_rng(0).uniform([7, 46], [9, 48], (200, 2)).T
    lo2, la2 = FRAME.inverse(*FRAME.forward(lon, lat))
    assert np.abs(lo2 - lon).max() < 1e-9 and np.abs(la2 - lat).max() < 1e-9
    assert FRAME.forward(CENTER[1], CENTER[0]) == pytest.approx((SIZE / 2, SIZE / 2))


def test_parse_assembles_multipolygons_and_reads_heights():
    data = parse(_osm_doc())
    forest = next(a for a in data.areas if a.osm_id == "r900")
    assert len(forest.polygons) == 1 and len(forest.polygons[0]) == 2  # outline (from two ways) and the clearing
    assert not any(a.tags.get("highway") for a in data.areas)
    assert len(assemble_rings([np.array([[0, 0], [1, 0]]), np.array([[1, 0], [0, 0]])])) == 0  # (too short to close)
    assert building_height({"height": "12 m"}, 3, 2) == 12
    assert building_height({"height": "30'"}, 3, 2) == pytest.approx(9.144)
    assert building_height({"building:levels": "5"}, 3, 2) == 15
    assert building_height({}, 3, 2) == 6


def test_clip_polyline_keeps_the_pieces_inside():
    pieces = clip_polyline(np.array([[-50, 50], [50, 50], [50, 150], [50, 250]]), (100, 200))
    assert len(pieces) == 1
    np.testing.assert_allclose(pieces[0][[0, -1]], [[0, 50], [50, 200]])
    out_in = clip_polyline(np.array([[10, 10], [10, -10], [20, -10], [20, 10]]), (100, 100))
    assert len(out_in) == 2


def test_lines_join_only_at_shared_vertices():
    cross = [np.array([[0, 100], [200, 100]]), np.array([[100, 0], [100, 200]])]  # cross with no shared vertex
    g, stats = road_graph_from_lines(cross, 55.0, 0.0, (200, 200))
    assert stats["road_nodes_dropped"] > 0  # two parts: one is dropped
    shared = [np.array([[0, 100], [100, 100], [200, 100]]), np.array([[100, 0], [100, 100], [100, 200]])]
    g, stats = road_graph_from_lines(shared, 55.0, 0.0, (200, 200))
    assert stats["road_nodes_dropped"] == 0 and g.n_components() == 1
    assert g.lengths.max() <= 55.0 + 1e-9
    assert np.diff(g.csr.indptr)[_near(g, (100, 100))[0]] == 4


# ------------------------------------------------------------------ build and load


def test_build_writes_a_map_folder_that_loads(tmp_path):
    folder = _build(tmp_path)
    for name in ("map.yaml", "layers.npz", "roads.geojson", "edits.geojson", "map.prj", "terrain_preview.png"):
        assert (folder / name).exists(), name
    meta = yaml.safe_load((folder / "map.yaml").read_text())
    assert meta["shape"] == [24, 24] and meta["built"]["osm_timestamp"].startswith("2026")
    highways = {f["properties"]["highway"] for f in json.loads((folder / "roads.geojson").read_text())["features"]}
    assert "footway" not in highways

    sc = _scenario(folder)
    g, road = sc.grid, sc.graphs[RobotType.UGV]
    assert g.shape == (24, 24) and sc.meta["config"].size_m == (SIZE, SIZE)
    assert road.n_components() == 1 and road.lengths.max() <= 55.0 + 1e-9
    assert len(_near(road, (300, 300))) == 1  # the junction
    assert not len(_near(road, (100, 150), 20))  # the bridge does not join the road it crosses (dropped) ...
    assert np.diff(road.csr.indptr)[_near(road, (100, 300), 30)].max() == 2  # ... nor makes a junction on it
    assert not len(_near(road, (500, 100), 20))  # the tunnel and ...
    assert not len(_near(road, (550, 500), 20))  # ... the private road are left out
    t = sc.terrain
    assert (t[15:, 15:] == int(Terrain.URBAN)).mean() > 0.5  # the buildings make a town
    assert (t[:10, :10] != int(Terrain.URBAN)).all()
    assert t[g.world_to_cell(300, 100)] == int(Terrain.ROAD)
    canopy = sc.meta["tree_cover"]
    assert canopy[g.world_to_cell(100, 100)] > 0.5  # the wood
    assert canopy[g.world_to_cell(50, 400)] > 0.5 and canopy[g.world_to_cell(125, 475)] < 0.05  # forest, clearing
    assert sc.meta["map_no_target_fraction"] > 0
    assert sc.meta["target_distribution"][g.world_to_cell(450, 100)] == 0  # the pond
    assert sc.meta["map_edits"] == []
    text, _ = map_report(sc)
    assert "Road graph" in text and "Rendezvous points" in text


def test_extra_labels_and_a_map_prior(tmp_path):
    folder = _build(tmp_path)
    sc = _scenario(folder, prior_labels=("parking",), prior_segmentation_error=0.0, prior_mask_blur_m=0.0)
    lm = sc.meta["label_mask"]
    assert lm[sc.grid.world_to_cell(200, 380)] and lm.sum() <= 25
    assert sc.prior[sc.grid.world_to_cell(200, 380)] > 10 * sc.prior[sc.grid.world_to_cell(500, 500)]

    with pytest.raises(ValueError, match="prior.npy"):
        _scenario(folder, prior_model="map")
    p = np.zeros(sc.grid.shape)
    p[:, 12:] = 1.0  # the east half
    np.save(folder / "prior.npy", p)
    sc2 = _scenario(folder, prior_model="map")
    assert sc2.prior[:, 12:].sum() > 0.97
    # the target is still drawn from the true labels (road and urban for a car), not the prior
    np.testing.assert_array_equal(sc2.meta["label_mask"], _scenario(folder).meta["label_mask"])


def test_target_label_weights_draw_the_target_apart_from_the_prior(tmp_path):
    folder = _build(tmp_path)
    base = _scenario(folder, prior_segmentation_error=0.0)
    sc = _scenario(folder, prior_segmentation_error=0.0, target_label_weights={"parking": 3.0, "road": 1.0})
    td, g = sc.meta["target_distribution"], sc.grid
    park, road = td[g.world_to_cell(200, 380)], td[g.world_to_cell(300, 150)]
    assert park == 3.0 and road in (1.0, 4.0)  # a cell's weight: the sum over the labels it carries
    assert td[g.world_to_cell(450, 100)] == 0  # the pond: no label
    np.testing.assert_array_equal(sc.prior, base.prior)  # the prior is unchanged
    assert sc.graphs[RobotType.UGV].n_nodes == base.graphs[RobotType.UGV].n_nodes
    for seed in range(6):  # always on a weighted cell
        t = _scenario(folder, seed=seed, target_label_weights={"parking": 1.0})
        assert t.meta["target_distribution"][g.world_to_cell(*t.target_xy)] > 0
    with pytest.raises(ValueError, match="no cell carries"):
        _scenario(folder, target_label_weights={"farmland": 1.0})
    with pytest.raises(ValueError, match="semantic or map"):
        _scenario(folder, prior_model="gaussian_mixture", target_label_weights={"road": 1.0})


def test_label_edits_add_and_take_away_labels(tmp_path):
    folder = _build(tmp_path)
    lot = (500, 100)  # south-east, no parking in OSM
    over = dict(prior_labels=("parking", "road"), prior_segmentation_error=0.0, prior_mask_blur_m=0.0)
    g = _scenario(folder, **over).grid
    assert not _scenario(folder, **over).meta["label_mask"][g.world_to_cell(*lot)]
    write_geojson(folder / "edits.geojson", [
        {"type": "Feature", "properties": {"edit": "label", "label": "parking"},
         "geometry": _poly((475, 75), (550, 75), (550, 150), (475, 150))},
        {"type": "Feature", "properties": {"edit": "label", "label": "parking", "remove": True},
         "geometry": _poly((150, 330), (250, 330), (250, 430), (150, 430))},  # OSM's lot
        {"type": "Feature", "properties": {"edit": "label"}, "geometry": _poly((0, 0), (50, 0), (50, 50))}])
    sc = _scenario(folder, **over)
    lm = sc.meta["label_mask"]
    assert lm[g.world_to_cell(*lot)] and not lm[g.world_to_cell(200, 380)]
    log = sc.meta["map_edits"]
    assert "added to" in log[0] and "removed from" in log[1] and "ignored" in log[2]


def test_edits_change_the_map_on_load(tmp_path):
    folder = _build(tmp_path)
    base = _scenario(folder).graphs[RobotType.UGV]
    spur_end = _near(base, (450, 520), 2)
    assert len(spur_end)
    _edits(folder,
           ("road", _line((150, 300.5), (150, 150), (250, 150))),  # joins the east-west road at its vertex
           ("remove", _pt(450, 521)),  # the spur's last node
           ("remove", _poly((280, 560), (320, 560), (320, 610), (280, 610))),  # the north end of the north-south road
           ("rendezvous", _pt(300, 310)),
           ("no_rendezvous", _poly((0, 290), (60, 290), (60, 310), (0, 310))),
           ("no_target", _poly((0, 0), (100, 0), (100, 100), (0, 100))),
           ("remove", _pt(10, 10)),  # misses
           ("bogus", _pt(1, 1)))
    sc = _scenario(folder)
    road = sc.graphs[RobotType.UGV]
    assert len(_near(road, (250, 150), 2)) == 1 and road.n_components() == 1  # the new road, joined
    assert not len(_near(road, (450, 520), 2))
    assert not len(_near(road, (300, 590), 25))
    assert road.rendezvous[_near(road, (300, 300), 15)].all()
    assert not road.rendezvous[_near(road, (0, 300), 60)].any()
    assert sc.meta["target_distribution"][:4, :4].sum() == 0
    log = "\n".join(sc.meta["map_edits"])
    assert "ignored" in log and "bogus" in log and "1 line(s) added, 1 of their 2 ends joined" in log
    _, warnings = map_report(sc)
    assert any("no road node within" in w for w in warnings)


def test_rebuild_refuses_to_overwrite_edited_roads(tmp_path):
    folder = _build(tmp_path)
    roads = folder / "roads.geojson"
    roads.write_text(roads.read_text().replace('"residential"', '"unclassified"'))
    with pytest.raises(RuntimeError, match="edits.geojson"):
        build_map(folder / "area.yaml", osm_doc=_osm_doc())
    build_map(folder / "area.yaml", osm_doc=_osm_doc(), force=True)
    _edits(folder, ("remove", _pt(450, 521)))
    build_map(folder / "area.yaml", osm_doc=_osm_doc())  # a rebuild keeps the edits
    assert "remove" in (folder / "edits.geojson").read_text()


def test_seeds_change_the_target_not_the_map(tmp_path):
    folder = _build(tmp_path)
    a, b = _scenario(folder, seed=0), _scenario(folder, seed=1)
    np.testing.assert_array_equal(a.terrain, b.terrain)
    np.testing.assert_array_equal(a.graphs[RobotType.UGV].positions, b.graphs[RobotType.UGV].positions)
    assert a.target_xy != b.target_xy or a.init["ugv0"] != b.init["ugv0"]


@pytest.mark.parametrize("team", ["joint_planner", DEFAULT_TEAM, GREEDY_TEAM])
def test_a_mission_runs_on_a_real_map(tmp_path, team):
    folder = _build(tmp_path)
    sc = _scenario(folder, docking=SCENARIO_BASES["real"](0).docking.__class__(rendezvous_points_only=False))
    res = Simulator(sc, SimConfig(max_time_s=1800)).run(make_team(team))
    assert res.outcome in ("found", "ugv_depleted", "timeout")
    assert res.time_s > 0
