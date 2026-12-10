"""The map builder (scripts/map_builder.py): the edit kinds it writes (move, remove_edge, blocked, canopy,
obstruction) round-trip through edits.geojson into the map a mission loads, the server checks and keeps
edits, its preview, a new map's area.yaml, and build jobs (offline, from a cached OSM download)."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml
from PIL import Image

from marsupial_search.core import OcclusionType, RobotType
from marsupial_search.realmap.build import AreaConfig
from marsupial_search.realmap.ui import MapService, UserError, make_server
from marsupial_search.realmap.ui.service import JobRunner
from marsupial_search.sim import SCENARIO_BASES
from marsupial_search.sim.map_dir import edit_problem, read_geojson
from test_real_map import FRAME, _build, _line, _near, _osm_doc, _poly, _pt, _scenario

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


def _f(kind, geometry, **props):
    return {"type": "Feature", "properties": {"edit": kind, "source": "ui", **props}, "geometry": geometry}


def _ll(x, y):
    return FRAME.inverse_xy([[x, y]])[0].tolist()


@pytest.fixture
def svc(tmp_path):
    folder = _build(tmp_path)
    return MapService(folder.parent, ROOT / "scripts"), folder.name, folder


def _with_obstruction(folder, open_box=None):
    """An obstruction.png over the whole map (600 m at 1 m), obstructed everywhere but ``open_box``, and the
    map.yaml imagery section that turns the raster rule on."""
    obs = np.full((600, 600), 255, dtype=np.uint8)
    if open_box:
        x0, y0, x1, y1 = open_box
        obs[600 - y1:600 - y0, x0:x1] = 0
    Image.fromarray(obs).save(folder / "obstruction.png")
    doc = yaml.safe_load((folder / "map.yaml").read_text())
    doc["imagery"] = {"obstruction_m": 1.0, "landing": {"radius_m": 8.0, "max_obstructed": 0.05, "in_towns": True},
                      "canopy_source": "osm"}
    (folder / "map.yaml").write_text(yaml.safe_dump(doc))


# ------------------------------------------------------------------ edits round-trip into the loaded map


def test_move_and_remove_edge_change_the_road_graph(svc):
    service, name, folder = svc
    road0 = _scenario(folder).graphs[RobotType.UGV]
    end = road0.positions[_near(road0, (450, 520), 2)[0]]
    # the edge on the spur's last stretch: its two nodes nearest (450, 470) and (450, 520)
    a = road0.positions[_near(road0, (450, 520), 2)[0]]
    nbrs = road0.csr[_near(road0, (450, 520), 2)[0]].indices
    b = road0.positions[nbrs[0]]
    service.save_edits(name, [
        _f("move", {"type": "Point", "coordinates": _ll(300, 70)}, **{"from": _ll(300, 0)}),  # the south end
        _f("remove_edge", {"type": "LineString", "coordinates": [_ll(*a), _ll(*b)]}),
    ])
    sc = _scenario(folder)
    road = sc.graphs[RobotType.UGV]
    assert len(_near(road, (300, 70), 1)) == 1 and not len(_near(road, (300, 0), 5))
    assert not len(_near(road, end, 2))  # cut off by the removed edge, and dropped with the rest of its part
    assert road.lengths.max() <= 55.0 + 1e-9  # a moved node's long edges are split again
    log = "\n".join(sc.meta["map_edits"])
    assert "edit 0: move: node" in log and "edit 1: remove_edge: between nodes" in log and "cut off" in log


def test_blocked_nodes_stay_on_the_map_but_cannot_be_traversed(svc):
    service, name, folder = svc
    service.save_edits(name, [_f("blocked", _pt(300, 150)), _f("blocked", _pt(5, 5))])  # the second misses
    sc = _scenario(folder)
    prior = sc.graphs[RobotType.UGV]
    j = _near(prior, (300, 150), 30)
    assert len(j)  # still on the robots' map ...
    blocked = set(sc.road_mismatch.blocked)
    assert len(blocked) == 1 and blocked <= set(j.tolist())  # ... but blocked in truth
    assert sc.meta["road_blocked_nodes"] == 1
    assert sc.init["ugv0"].node not in blocked
    assert "ignored" in sc.meta["map_edits"][1]
    # a blocked area, and random blockages on top of the edited ones
    service.save_edits(name, [_f("blocked", _poly((280, 100), (320, 100), (320, 200), (280, 200)))])
    sc = _scenario(folder, road_blocked_fraction=0.1, road_cutoff_fraction=0.5)  # (the edited ones cut off a dead end)
    inside = set(_near(sc.graphs[RobotType.UGV], (300, 150), 51).tolist())
    fixed = {i for i in inside if 100 <= sc.graphs[RobotType.UGV].positions[i][1] <= 200}
    assert fixed and fixed <= set(sc.road_mismatch.blocked)
    assert len(sc.road_mismatch.blocked) > len(fixed)


def test_no_blocked_edits_leaves_the_random_draw_unchanged(svc):
    _, _, folder = svc
    a = _scenario(folder, road_blocked_fraction=0.1)
    cfg = SCENARIO_BASES["real"](0)
    cfg.map_dir, cfg.road_blocked_fraction = str(folder), 0.1
    from marsupial_search.sim.generator import _map_mismatch
    from marsupial_search.sim.map_dir import load_world

    world, cfg = load_world(cfg)
    _, mm = _map_mismatch(world.road, cfg, np.random.default_rng([cfg.seed, 2]), None, np.zeros((0, 2)))
    assert mm.blocked == a.road_mismatch.blocked and len(mm.blocked) > 0


def test_canopy_edits_set_the_tree_cover(svc):
    service, name, folder = svc
    g = _scenario(folder).grid
    cell = g.world_to_cell(500, 220)  # east of the pond, no trees in OSM
    assert _scenario(folder).meta["tree_cover"][cell] < 0.05
    service.save_edits(name, [_f("canopy", _poly((450, 175), (575, 175), (575, 270), (450, 270)), canopy=0.9),
                              _f("canopy", _poly((0, 0), (240, 0), (240, 240), (0, 240)), canopy=0.0)])
    sc = _scenario(folder, occlusion=True)
    tree = sc.meta["tree_cover"]
    assert tree[cell] == pytest.approx(0.9)
    assert tree[g.world_to_cell(100, 100)] == 0.0  # the wood, cleared
    trees = sc.occlusion.occlusion_type == int(OcclusionType.TREE)
    assert np.allclose(np.where(trees, sc.occlusion.degree, 0.0), tree)  # what the sensors see
    assert "cell(s) set to 0.90" in sc.meta["map_edits"][0]


def test_obstruction_edits_open_ground_for_rendezvous_points(svc):
    service, name, folder = svc
    _with_obstruction(folder)
    assert _scenario(folder).graphs[RobotType.UGV].rendezvous.sum() == 0  # all obstructed
    service.save_edits(name, [_f("obstruction", _poly((270, 120), (330, 120), (330, 180), (270, 180)), obstructed=False)])
    road = _scenario(folder).graphs[RobotType.UGV]
    rv = road.positions[road.rendezvous]
    assert len(rv) >= 1 and (np.abs(rv[:, 0] - 300) < 1).all() and ((rv[:, 1] > 125) & (rv[:, 1] < 175)).all()
    # and the other way: open ground everywhere, then a patch marked obstructed
    _with_obstruction(folder, open_box=(0, 0, 600, 600))
    n_open = _scenario(folder).graphs[RobotType.UGV].rendezvous.sum()
    service.save_edits(name, [_f("obstruction", _poly((0, 0), (600, 0), (600, 320), (0, 320)), obstructed=True)])
    road = _scenario(folder).graphs[RobotType.UGV]
    assert 0 < road.rendezvous.sum() < n_open and (road.positions[road.rendezvous][:, 1] > 310).all()


def test_obstruction_edits_without_imagery_are_reported_and_ignored(svc):
    service, name, folder = svc
    service.save_edits(name, [_f("obstruction", _poly((0, 0), (100, 0), (100, 100)), obstructed=False)])
    assert "no obstruction.png" in _scenario(folder).meta["map_edits"][0]


# ------------------------------------------------------------------ the service


def test_save_edits_checks_each_edit_and_keeps_the_old_file(svc):
    service, name, folder = svc
    good = [_f("road", _line((150, 300.5), (150, 150))), _f("rendezvous", _pt(300, 310))]
    service.save_edits(name, good)
    before = (folder / "edits.geojson").read_text()
    bad = [
        _f("bogus", _pt(1, 1)),
        _f("move", _pt(1, 1)),  # no 'from'
        _f("canopy", _poly((0, 0), (10, 0), (10, 10)), canopy=1.5),
        _f("obstruction", _poly((0, 0), (10, 0), (10, 10))),
        _f("remove_edge", _line((0, 0), (1, 1), (2, 2))),
        _f("no_target", _pt(1, 1)),
        _f("label", _poly((0, 0), (10, 0), (10, 10))),
    ]
    for f in bad:
        assert edit_problem(f), f
        with pytest.raises(UserError):
            service.save_edits(name, good + [f])
    assert (folder / "edits.geojson").read_text() == before  # nothing written
    service.save_edits(name, good[:1])
    assert len(read_geojson(folder / "edits.geojson")) == 1
    hist = sorted((folder / "edits_history").glob("edits-*.geojson"))
    assert len(hist) == 2 and json.loads(hist[-1].read_text())["features"] == good
    assert service.get_edits(name) == [good[0]]


def test_preview_is_the_map_a_mission_loads(svc):
    service, name, folder = svc
    service.save_edits(name, [_f("blocked", _pt(300, 150)), _f("remove", _pt(10, 10))])
    p = service.preview(name)
    sc = _scenario(folder)
    road = sc.graphs[RobotType.UGV]
    assert p["stats"]["nodes"] == road.n_nodes and len(p["edges"]) == len(road.edges)
    np.testing.assert_allclose(np.array(p["nodes"]), FRAME.inverse_xy(road.positions), atol=1e-7)
    assert p["blocked"] == list(sc.road_mismatch.blocked)
    assert p["rendezvous"] == np.flatnonzero(road.rendezvous).tolist()
    assert not p["edit_outcomes"][0]["ignored"] and p["edit_outcomes"][1]["ignored"]
    assert p["rasters"]["prior"].startswith("data:image/png;base64,")
    (s, w), (n, e) = p["bounds"]
    lon, lat = np.array(p["nodes"]).T
    tol = 1e-7  # (nodes are sent to 8 decimals)
    assert (s - tol <= lat).all() and (lat <= n + tol).all() and (w - tol <= lon).all() and (lon <= e + tol).all()
    assert service.preview(name) is p  # cached until a file changes
    service.save_edits(name, [])
    assert service.preview(name)["blocked"] == []


def test_create_map_writes_an_area_the_build_reads(svc, monkeypatch):
    service, _, _ = svc
    started = []
    monkeypatch.setattr(service, "build", lambda name, refetch=False, force=False: started.append(name) or
                        type("J", (), {"to_dict": lambda self: {"id": 0}})())
    (w, s), (e, n) = FRAME.inverse_xy([[0, 0], [1000, 800]]).tolist()
    out = service.create_map({"name": "new_area", "bbox": [w, s, e, n], "cell_m": 25, "imagery": "usgs_naip_plus",
                              "canopy_source": "imagery", "landing_in_towns": True})
    assert started == ["new_area"] and out["size_m"] == [1000.0, 800.0]
    area = yaml.safe_load((service.maps_dir / "new_area" / "area.yaml").read_text())
    cfg = AreaConfig.from_dict(area)
    assert cfg.imagery == {"preset": "usgs_naip_plus"} and cfg.canopy_source == "imagery" and cfg.landing["in_towns"]
    frame, size = cfg.frame()
    assert size == (1000.0, 800.0)  # the drawn box, to whole cells (a lon/lat box is a little wider at its south edge)
    np.testing.assert_allclose(frame.inverse_xy([[500, 400]])[0], FRAME.inverse_xy([[500, 400]])[0], atol=1e-6)
    for req, msg in [({"name": "new_area", "bbox": [w, s, e, n]}, "exists"),
                     ({"name": "../evil", "bbox": [w, s, e, n]}, "map name"),
                     ({"name": "huge", "bbox": [w, s, w + 0.5, s + 0.5]}, "keep each side"),
                     ({"name": "flipped", "bbox": [e, s, w, n]}, "west < east"),
                     ({"name": "img", "bbox": [w, s, e, n], "imagery": "google"}, "imagery")]:
        with pytest.raises(UserError, match=msg):
            service.create_map(req)


def test_jobs_capture_output_and_can_be_cancelled(tmp_path):
    import sys

    jobs = JobRunner(tmp_path)
    ok = jobs.start("m", "t", [sys.executable, "-c", "print('one'); print('two')"])
    assert jobs.wait(ok.id, 30).status == "done" and ok.lines[1:3] == ["one", "two"]
    with pytest.raises(UserError, match="still running"):
        slow = jobs.start("m2", "t", [sys.executable, "-c", "import time; time.sleep(30)"])
        jobs.start("m2", "t", [sys.executable, "-c", "pass"])
    jobs.cancel(slow.id)
    assert jobs.wait(slow.id, 30).status == "cancelled"
    bad = jobs.start("m", "t", [sys.executable, "-c", "raise SystemExit(3)"])
    assert jobs.wait(bad.id, 30).status == "failed" and bad.returncode == 3


def test_a_build_job_runs_the_pipeline_from_the_cached_download(svc):
    service, name, folder = svc
    (folder / "raw").mkdir(exist_ok=True)
    (folder / "raw" / "osm.json").write_text(json.dumps(_osm_doc()))
    (folder / "map.yaml").unlink()
    job = service.jobs.wait(service.build(name).id, 300)
    assert job.status == "done", "\n".join(job.lines)
    text = "\n".join(job.lines)
    assert "OSM: the cached download" in text and "built" in text and "checked" in text
    assert (folder / "map.yaml").exists() and (folder / "report.md").exists()
    assert service.map_info(name)["built"]


# ------------------------------------------------------------------ over HTTP


@pytest.fixture
def http(svc):
    service, name, folder = svc
    server = make_server(service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", name, folder
    server.shutdown()
    server.server_close()


def _req(url, method="GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, json.loads(raw) if r.headers.get_content_type() == "application/json" else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_server_round_trips_edits_into_the_preview(http):
    base, name, folder = http
    assert b"Map builder" in _req(base + "/")[1] and b"leaflet" in _req(base + "/")[1]
    assert _req(base + "/static/app.js")[0] == 200
    st, maps = _req(base + "/api/maps")
    assert st == 200 and [m["name"] for m in maps] == [name] and maps[0]["built"]
    edits = [_f("blocked", _pt(300, 150)), _f("move", {"type": "Point", "coordinates": _ll(300, 70)},
                                              **{"from": _ll(300, 0)})]
    assert _req(f"{base}/api/maps/{name}/edits", "PUT", {"features": edits}) == (200, {"saved": 2, "kinds": {
        "move": 1, "blocked": 1}})
    assert _req(f"{base}/api/maps/{name}/edits")[1]["features"] == edits
    st, p = _req(f"{base}/api/maps/{name}/preview?seed=1&object=car")
    assert st == 200 and len(p["blocked"]) == 1 and p["seed"] == 1
    lon, lat = np.array(p["nodes"]).T
    assert np.min(np.hypot(*(FRAME.forward(lon, lat) - np.array([[300], [70]])))) < 1
    st, err = _req(f"{base}/api/maps/{name}/edits", "PUT", {"features": [_f("canopy", _pt(1, 1), canopy=0.5)]})
    assert st == 400 and "canopy" in err["error"]
    assert _req(f"{base}/api/maps/nope/preview")[0] == 404
    assert _req(f"{base}/api/maps/{name}/file/map.yaml")[0] == 200
    assert _req(f"{base}/api/maps/{name}/file/layers.npz")[0] == 404  # not served
    assert _req(f"{base}/static/..%2Fservice.py")[0] == 404
    st, err = _req(f"{base}/api/maps/{name}/edits", "PUT", {"features": []}, {"Origin": "https://evil.example"})
    assert st == 403 and len(read_geojson(folder / "edits.geojson")) == 2


def test_the_server_refuses_other_hosts():
    with pytest.raises(ValueError):
        make_server(MapService(ROOT / "maps", ROOT / "scripts"), host="0.0.0.0", port=0)


def test_a_job_over_http(http, svc):
    base, name, folder = http
    st, job = _req(f"{base}/api/maps/{name}/check", "POST", {"object": "car", "seed": 0})
    assert st == 200 and job["status"] == "running"
    t0 = time.time()
    while job["status"] == "running" and time.time() - t0 < 300:
        time.sleep(0.2)
        job = _req(f"{base}/api/jobs/{job['id']}")[1]
    assert job["status"] == "done", job["lines"]
    assert (folder / "report.md").exists()
    assert _req(f"{base}/api/maps/{name}/check", "POST", {"object": "car; rm -rf /"})[0] == 400
