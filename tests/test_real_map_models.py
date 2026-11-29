"""Real maps with imagery and local models: a fake ArcGIS image server and a fake OpenAI-compatible model
server (both local threads), so nothing here needs the network or LM Studio."""

import base64
import io
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from test_real_map import FRAME, SIZE, _build, _scenario
from marsupial_search.core import RobotType
from marsupial_search.realmap import vlm
from marsupial_search.realmap.canopy import canopy_from_imagery
from marsupial_search.realmap.imagery import crop, load_imagery
from marsupial_search.realmap.priors import import_prior
from marsupial_search.sim.map_dir import read_geojson


def _texture(w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 60, (h, w))


class _Handler(BaseHTTPRequestHandler):
    """West of the map's centre meridian: textured green (trees); east: flat grey (roofs, roads)."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        w, s, e, n = (float(v) for v in q["bbox"].split(","))
        wd, h = (int(v) for v in q["size"].split(","))
        lon = np.linspace(w, e, wd)[None, :].repeat(h, 0)
        west = lon < FRAME.lon_0
        img = np.zeros((h, wd, 3), dtype=np.uint8)
        t = _texture(wd, h)
        img[west] = np.stack([30 + t, 110 + t, 30 + t], -1)[west]
        img[~west] = (150, 150, 150)
        if q.get("bandIds") == "3,0,1":  # colour infrared: NIR high on vegetation
            img[west] = np.stack([200 + t // 2, 30 + t, 110 + t], -1)[west]
            img[~west] = (150, 150, 150)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=95)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        img = None
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "image_url":
                raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=float)
        green = img is not None and img[..., 1].mean() > img[..., 0].mean() + 20
        if "red cross" in text:  # the road check: a road under trees is hidden; on the grey east, 'no road'
            ans = {"road_at_cross": "hidden by trees or shadow" if green else "no", "surface": "unclear",
                   "blocked": False}
        elif "red circle" in text:
            ans = {"trees_in_circle": "many" if green else "none", "buildings_in_circle": False,
                   "open_for_landing": not green}
        elif "map labels" in text:
            ans = {"labels": ["road", "parking"], "reason": "cars are on roads and in parking lots"}
        else:
            ans = {"likelihood": "none" if green else "high", "visible": ["trees"] if green else ["road", "buildings"]}
        # as LM Studio does for a thinking model: the JSON in the reasoning field, content empty
        out = {"choices": [{"message": {"content": "", "reasoning_content": json.dumps(ans)}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def folder(tmp_path, server):
    return _build(tmp_path, imagery={"type": "arcgis", "url": f"{server}/ImageServer", "rgb": "0,1,2", "nir": "3,0,1",
                                     "resolution_m": 1.0, "max_px": 256},
                  canopy_source="imagery")


def test_imagery_is_fetched_onto_the_grid(folder):
    img, res = load_imagery(folder)
    assert res == 1.0 and img.shape == (600, 600, 3)
    assert img[:, :280, 1].mean() > img[:, :280, 0].mean() + 40  # west: green
    assert np.abs(img[:, 320:].astype(int) - 150).max() < 8  # east: grey
    assert (folder / "imagery.jgw").read_text().split()[:4] == ["1.0", "0", "0", "-1.0"]
    assert (folder / "nir.jpg").exists() and (folder / "imagery.prj").exists()
    with np.load(folder / "layers.npz") as z:
        canopy, osm = z["canopy"], z["canopy_osm"]
    assert canopy[:, :11].mean() > 0.8 and canopy[:, 13:].max() == 0  # trees from the imagery, west only
    assert not np.array_equal(canopy, osm)
    sc = _scenario(folder)
    assert sc.meta["tree_cover"][:, 13:].max() == 0
    np.testing.assert_array_equal(crop(img, res, (SIZE, SIZE), (-10, -10), 40)[:15, :15], 0)  # off the map: black


def test_canopy_from_rgb_alone_uses_excess_green():
    t = _texture(200, 100)
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[:, :100] = np.stack([30 + t, 110 + t, 30 + t], -1)[:, :100]  # textured green
    rgb[:, 100:] = (60, 140, 60)  # flat green: a lawn
    c = canopy_from_imagery(rgb, None, 1.0, 25.0)
    assert c[:, :4].mean() > 0.8 and c[:, 4:].max() < 0.1


def test_rendezvous_suggestions_need_accepting(folder, server):
    client = vlm.VLMClient(vlm.VLMConfig(url=f"{server}/v1", model="fake"))
    before = _scenario(folder).graphs[RobotType.UGV]
    out = vlm.rendezvous_check(folder, client, spacing_m=60.0)
    assert out["asked"] > 0 and client.calls == out["asked"]
    sugg = read_geojson(folder / "suggestions.geojson")
    assert len(sugg) == out["suggest_rendezvous"] + out["suggest_no_rendezvous"] > 0
    assert all(f["properties"]["source"] == "vlm" for f in sugg)
    # nothing changes until they are accepted
    np.testing.assert_array_equal(_scenario(folder).graphs[RobotType.UGV].rendezvous, before.rendezvous)
    vlm.rendezvous_check(folder, client, spacing_m=60.0)
    assert client.calls == out["asked"]  # all cached
    assert vlm.accept_suggestions(folder) == len(sugg)
    assert read_geojson(folder / "suggestions.geojson") == []
    after = _scenario(folder).graphs[RobotType.UGV]
    for f in sugg:
        xy = FRAME.forward_xy(f["geometry"]["coordinates"])[0]
        j = int(np.argmin(np.linalg.norm(after.positions - xy, axis=1)))
        assert after.rendezvous[j] == (f["properties"]["edit"] == "rendezvous")


def test_patch_prior_and_benchmark(folder, server):
    client = vlm.VLMClient(vlm.VLMConfig(url=f"{server}/v1", model="fake"))
    out = vlm.patch_prior(folder, client, "car", patch_m=100.0, blur_patches=0.0)
    p = np.load(out)
    assert out.name == "vlm_car.npy" and p[:, 12:].sum() > 0.99  # the model rated the grey east 'high'
    sc = _scenario(folder, prior_model="map", map_prior="vlm_car")
    assert sc.prior[:, 12:].sum() > 0.95
    with pytest.raises(FileNotFoundError, match="vlm_car"):
        _scenario(folder, prior_model="map", map_prior="nope")
    rows = vlm.benchmark(folder, ["fake"], n=10, url=f"{server}/v1")
    assert rows[0]["patches"] == 10 and 0 <= rows[0]["mean_f1"] <= 1
    ans = vlm.pick_labels(client, "car", vlm.LABEL_DESCRIPTIONS)
    assert ans["labels"] == ["road", "parking"]


def test_import_prior_from_a_georeferenced_image(folder):
    img = np.zeros((60, 60), dtype=np.uint8)
    img[:, :30] = 255  # west half, in the map frame at 10 m pixels
    Image.fromarray(img).save(folder / "outside.png")
    (folder / "outside.pgw").write_text(f"10\n0\n0\n-10\n5\n{SIZE - 5}\n")
    p = np.load(import_prior(folder, folder / "outside.png", "outside"))
    assert p[:, :12].sum() > 0.99
    lonlat_img = folder / "ll.png"
    Image.fromarray(img).save(lonlat_img)
    w, s = FRAME.inverse(0, 0)
    e, n = FRAME.inverse(SIZE, SIZE)
    (folder / "ll.pgw").write_text(f"{(e - w) / 60}\n0\n0\n{-(n - s) / 60}\n{w + (e - w) / 120}\n{n - (n - s) / 120}\n")
    p2 = np.load(import_prior(folder, lonlat_img, "ll", crs="EPSG:4326"))
    assert p2[:, :12].sum() > 0.97 and p2[:, 13:].sum() < 0.01


def test_rendezvous_points_come_from_the_obstruction_raster(folder):
    assert (folder / "obstruction.png").exists() and (folder / "obstruction.pgw").exists()
    sc = _scenario(folder)
    road = sc.graphs[RobotType.UGV]
    rv = road.positions[road.rendezvous]
    assert sc.meta["map_landing"]["radius_m"] == 8.0
    # the east-west road east of the trees and south of the town: open; nothing under the western trees
    assert len(rv) >= 3 and (rv[:, 0] > 320).all() and (np.abs(rv[:, 1] - 300) < 1).all()
    from test_real_map import _edits, _pt
    _edits(folder, ("no_rendezvous", _pt(400, 300)), ("rendezvous", _pt(100, 300)))  # edits win
    road2 = _scenario(folder).graphs[RobotType.UGV]
    near = lambda xy: int(np.argmin(np.linalg.norm(road2.positions - np.array(xy), axis=1)))
    assert not road2.rendezvous[near((400, 300))] and road2.rendezvous[near((100, 300))]
    assert road2.rendezvous.sum() == road.rendezvous.sum()


def test_road_check_suggests_removals_that_need_accepting(folder, server):
    client = vlm.VLMClient(vlm.VLMConfig(url=f"{server}/v1", model="fake"))
    before = _scenario(folder).graphs[RobotType.UGV]
    out = vlm.road_check(folder, client, spacing_m=80.0)
    assert out["asked"] == client.calls > 0 and out["hidden"] > 0 and out["suggest_remove"] == out["no_road"] > 0
    sugg = read_geojson(folder / "suggestions.geojson")
    assert len(sugg) == out["suggest_remove"] and all(f["properties"]["edit"] == "remove" for f in sugg)
    xy = FRAME.forward_xy(np.array([f["geometry"]["coordinates"] for f in sugg]))
    assert (xy[:, 0] > 280).all()  # only on the grey east: a road under the western trees is left alone
    assert _scenario(folder).graphs[RobotType.UGV].n_nodes == before.n_nodes  # nothing until accepted
    assert vlm.accept_suggestions(folder, ("rendezvous",)) == 0
    assert vlm.accept_suggestions(folder, ("remove",)) == len(sugg)
    after = _scenario(folder).graphs[RobotType.UGV]
    assert after.n_nodes < before.n_nodes
    assert sum("remove: node" in e for e in _scenario(folder).meta["map_edits"]) == len(sugg)


def test_disagreements_come_from_the_cached_patch_answers(folder, server):
    with pytest.raises(FileNotFoundError, match="prior task"):
        vlm.disagreements(folder, "fake", "car")
    client = vlm.VLMClient(vlm.VLMConfig(url=f"{server}/v1", model="fake"))
    vlm.patch_prior(folder, client, "car", patch_m=100.0)
    calls = client.calls
    out = vlm.disagreements(folder, "fake", "car", 100.0)
    assert client.calls == calls and out["patches"] == 36
    feats = read_geojson(folder / "vlm" / "disagreements.geojson")
    assert len(feats) == sum(v for k, v in out.items() if k != "patches") > 0
    assert all(f["properties"]["model"] != f["properties"]["osm"] for f in feats)


class _FakeSam:
    """Stands in for SAM 3: 'grass' is the green pixels, 'roof' the grey ones."""

    name = "fake-sam"

    def __init__(self):
        self.calls, self.asked = 0, []

    def __call__(self, image, prompts):
        self.calls += 1
        self.asked.append(list(prompts))
        f = image.astype(float)
        green = f[..., 1] > f[..., 0] + 20
        return {p: (green if p == "grass" else ~green).astype(np.float32) for p in prompts}


def test_sam3_prior_from_windows(folder):
    from marsupial_search.realmap import segment

    sam = _FakeSam()
    cfg = segment.SegmentConfig(window_m=200.0, overlap=0.5, work_m=1.0)
    shares = segment.segment_map(folder, sam, ["grass", "roof"], cfg, log=lambda *a: None)
    assert sam.calls == 25  # 600 m: windows at 0, 100, ..., 400 each way
    grass, roof = shares["grass"], shares["roof"]
    assert grass.shape == (24, 24) and grass[:, :11].mean() > 0.9 and grass[:, 13:].max() < 0.05
    np.testing.assert_allclose(grass + roof, 1.0, atol=1e-3)
    assert (folder / "sam3" / "grass.png").exists() and (folder / "sam3" / "grass.pgw").exists()
    out = segment.sam3_prior(folder, {"roof": roof}, "car")
    assert out.name == "sam3_car.npy" and np.load(out)[:, 12:].sum() > 0.99
    assert _scenario(folder, prior_model="map", map_prior="sam3_car").prior[:, 12:].sum() > 0.95
    # cached per window: a rerun asks nothing, a new prompt asks only for itself
    segment.segment_map(folder, sam, ["grass", "roof"], cfg, log=lambda *a: None)
    assert sam.calls == 25
    segment.segment_map(folder, sam, ["grass", "water"], cfg, log=lambda *a: None)
    assert sam.calls == 50 and sam.asked[-1] == ["water"]
    c = segment.compare_with_osm(folder, roof, "building")
    assert set(c) >= {"precision", "recall", "iou"} and 0 <= c["iou"] <= 1
    with pytest.raises(ValueError, match="found anywhere"):
        segment.sam3_prior(folder, {"none": np.zeros_like(roof)}, "car")
