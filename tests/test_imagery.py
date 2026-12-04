"""Imagery lands where it is: a fake ArcGIS image server that, like the real one, keeps its pixels square in degrees."""

from __future__ import annotations

import io
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from marsupial_search.realmap.imagery import fetch_imagery
from marsupial_search.sim.geo import LocalFrame

SIZE = (300.0, 300.0)
FRAME = LocalFrame.around(39.94, -75.20, SIZE)
SPOTS = [(60.0, 240.0), (150.0, 150.0), (250.0, 40.0)]  # local x, y of white squares, 6 m across
SPOTS_LONLAT = [FRAME.inverse(np.array([x]), np.array([y])) for x, y in SPOTS]


class _ArcGIS(BaseHTTPRequestHandler):
    """exportImage in EPSG:4326: a box whose pixels are not square in degrees is grown round its centre to fit."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
        w, s, e, n = (float(v) for v in q["bbox"].split(","))
        wd, h = (int(v) for v in q["size"].split(","))
        px = max((e - w) / wd, (n - s) / h)
        cx, cy = (w + e) / 2, (s + n) / 2
        w, e, s, n = cx - px * wd / 2, cx + px * wd / 2, cy - px * h / 2, cy + px * h / 2
        lon = w + (np.arange(wd) + 0.5) * px
        lat = n - (np.arange(h) + 0.5) * px
        img = np.zeros((h, wd, 3), dtype=np.uint8)
        for (slon, slat) in SPOTS_LONLAT:
            near_lon = np.abs(lon - slon[0]) < 3.0 / 85_300  # ~3 m at 40 deg north
            near_lat = np.abs(lat - slat[0]) < 3.0 / 111_000
            img[np.ix_(near_lat, near_lon)] = 255
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.end_headers()
        self.wfile.write(buf.getvalue())


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ArcGIS)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.mark.parametrize("max_px", [2000, 128])  # one request, and a mosaic of many
def test_arcgis_imagery_is_where_the_frame_says(server, tmp_path, max_px):
    cfg = {"type": "arcgis", "url": f"{server}/ImageServer", "rgb": "0,1,2", "resolution_m": 1.0, "max_px": max_px}
    img = fetch_imagery(cfg, FRAME, SIZE, tmp_path / "cache")
    assert img.shape[:2] == (300, 300)
    lab = img[..., 0] > 127
    for x, y in SPOTS:
        r, c = int(SIZE[1] - y), int(x)
        win = lab[r - 8:r + 8, c - 8:c + 8]
        ys, xs = np.nonzero(win)
        assert len(ys) > 10, f"no spot near ({x}, {y})"
        # the spot's centre within 1 m of where the frame puts it
        assert abs(ys.mean() - 8 + 0.5) <= 1.0 and abs(xs.mean() - 8 + 0.5) <= 1.0
