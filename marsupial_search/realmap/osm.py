"""OpenStreetMap through the Overpass API: the query for a box, the download, and its lines and areas.

Standard library and numpy only. The download is cached by the caller (``build.py`` keeps it in
``raw/osm.json``), so a map folder can be rebuilt offline and the same data gives the same map.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# tried in turn when the main server is busy (each with backoff)
OVERPASS_MIRRORS = ("https://overpass.private.coffee/api/interpreter",
                    "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
USER_AGENT = "MarsupialSearch-realmap/0.1 (research simulator)"

# keys whose closed ways are areas (unless area=no), and values of natural=* that are lines
AREA_KEYS = ("building", "landuse", "natural", "leisure", "amenity", "water", "waterway", "place")
LINEAR_NATURAL = {"coastline", "tree_row", "cliff", "ridge", "arete", "valley", "gorge", "earth_bank"}


def overpass_query(bbox: tuple[float, float, float, float], timeout_s: int = 180) -> str:
    """Overpass QL for everything the map is built from in ``bbox`` = (south, west, north, east)."""
    b = ",".join(f"{v:.7f}" for v in bbox)
    parts = []
    for sel in ('["highway"]', '["building"]', '["landuse"]', '["natural"]', '["leisure"]',
                '["amenity"="parking"]', '["water"]', '["waterway"="riverbank"]'):
        parts.append(f"  way{sel}({b});")
        parts.append(f'  relation{sel}["type"="multipolygon"]({b});')
    return f"[out:json][timeout:{timeout_s}];\n(\n" + "\n".join(parts) + "\n);\nout geom;\n"


def fetch(query: str, path: Path, url: str = OVERPASS_URL, timeout_s: int = 300, tries: int = 3,
          backoff_s: float = 10.0, mirrors: tuple[str, ...] = OVERPASS_MIRRORS, log=print) -> dict:
    """POST ``query`` to Overpass and save the JSON to ``path``; returns it. A busy server (429, 502,
    503, 504, a timeout) is retried with doubling waits, then the next mirror."""
    data = urllib.parse.urlencode({"data": query}).encode()
    errors = []
    for server in (url,) + tuple(m for m in mirrors if m != url):
        wait = backoff_s
        for attempt in range(tries):
            req = urllib.request.Request(server, data=data, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read()
                doc = json.loads(raw)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 502, 503, 504):
                    raise
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                err = f"{type(e).__name__}: {e}"
            else:
                if doc.get("remark") and not doc.get("elements"):
                    err = f"remark: {doc['remark'][:200]}"
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                    return doc
            errors.append(f"{server}: {err}")
            log(f"Overpass {server}: {err}" + (f"; retrying in {wait:.0f} s" if attempt + 1 < tries else ""))
            if attempt + 1 < tries:
                time.sleep(wait)
                wait *= 2
    raise RuntimeError("every Overpass server failed:\n  " + "\n  ".join(errors))


@dataclass
class Way:
    osm_id: int
    tags: dict
    coords: np.ndarray  # (n, 2) longitude, latitude


@dataclass
class Area:
    osm_id: str  # "w123" or "r456"
    tags: dict
    polygons: list = field(default_factory=list)  # each a list of rings (outline first, then holes), (n, 2) lon/lat


@dataclass
class OsmData:
    ways: list[Way]  # every way with a highway tag that is not an area
    areas: list[Area]
    timestamp: str = ""  # the data's date (Overpass's timestamp_osm_base)


def is_area(tags: dict) -> bool:
    if tags.get("area") == "no":
        return False
    if tags.get("area") == "yes":
        return True
    if "highway" in tags:
        return False
    if tags.get("natural") in LINEAR_NATURAL:
        return False
    if tags.get("waterway") and tags.get("waterway") != "riverbank":
        return False
    return any(k in tags for k in AREA_KEYS)


def _coords(geometry: list[dict]) -> np.ndarray:
    return np.array([[g["lon"], g["lat"]] for g in geometry if g], dtype=float).reshape(-1, 2)


def _closed(c: np.ndarray) -> bool:
    return len(c) >= 4 and bool(np.all(c[0] == c[-1]))


def assemble_rings(parts: list[np.ndarray]) -> list[np.ndarray]:
    """Join way geometries end to end into closed rings (a multipolygon's outer or inner members).
    Pieces that never close are dropped."""
    rings, open_ = [], [p for p in parts if len(p) >= 2]
    while open_:
        cur = open_.pop(0)
        while not _closed(cur):
            for i, p in enumerate(open_):
                if np.all(p[0] == cur[-1]):
                    cur = np.vstack([cur, p[1:]])
                elif np.all(p[-1] == cur[-1]):
                    cur = np.vstack([cur, p[::-1][1:]])
                elif np.all(p[-1] == cur[0]):
                    cur = np.vstack([p, cur[1:]])
                elif np.all(p[0] == cur[0]):
                    cur = np.vstack([p[::-1], cur[1:]])
                else:
                    continue
                open_.pop(i)
                break
            else:
                break
        if _closed(cur):
            rings.append(cur)
    return rings


def _inside(pt: np.ndarray, ring: np.ndarray) -> bool:
    x, y = pt
    inside = False
    for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def parse(doc: dict) -> OsmData:
    ways, areas = [], []
    for el in doc.get("elements", []):
        tags = el.get("tags") or {}
        if el["type"] == "way" and el.get("geometry"):
            c = _coords(el["geometry"])
            if _closed(c) and is_area(tags):
                areas.append(Area(f"w{el['id']}", tags, [[c]]))
            elif "highway" in tags and len(c) >= 2:
                ways.append(Way(int(el["id"]), tags, c))
        elif el["type"] == "relation" and tags.get("type") == "multipolygon":
            members = [m for m in el.get("members", []) if m.get("type") == "way" and m.get("geometry")]
            outer = assemble_rings([_coords(m["geometry"]) for m in members if m.get("role") in ("outer", "")])
            inner = assemble_rings([_coords(m["geometry"]) for m in members if m.get("role") == "inner"])
            polys = [[o] + [i for i in inner if _inside(i[0], o)] for o in outer]
            if polys:
                areas.append(Area(f"r{el['id']}", tags, polys))
    return OsmData(ways, areas, (doc.get("osm3s") or {}).get("timestamp_osm_base", ""))


_NUM = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*(m|ft|'|)\s*$")


def building_height(tags: dict, level_m: float, default_levels: float) -> float:
    """A building's height in metres: ``height``, else ``building:levels`` x ``level_m``, else the default."""
    h = tags.get("height") or tags.get("building:height")
    if h:
        m = _NUM.match(h)
        if m:
            v = float(m.group(1).replace(",", "."))
            return v * 0.3048 if m.group(2) in ("ft", "'") else v
    lv = tags.get("building:levels")
    if lv:
        try:
            return float(lv.replace(",", ".")) * level_m
        except ValueError:
            pass
    return default_levels * level_m
