"""Real maps: read a map folder into a :class:`~.generator.World` (``ScenarioConfig.map_dir``).

``scripts/build_real_map.py`` writes the folder from OpenStreetMap (``marsupial_search.realmap``);
this module only reads it, with numpy, scipy and PyYAML::

    maps/<name>/
      area.yaml        what was asked for (centre or box, size, cell size, OSM tag choices)
      map.yaml         the frame (geo.LocalFrame), cell size, grid shape, provenance, roads.geojson's hash
      layers.npz       per cell: terrain_base (urban / vegetation, without the roads), canopy, canyon,
                       no_target, and label_<name> masks (e.g. label_parking)
      roads.geojson    the roads the UGV can drive, as lines in longitude and latitude (generated)
      edits.geojson    your changes, applied on load (never overwritten by a rebuild)
      prior.npy        optional: a prior made elsewhere (``prior_model: map``)
      priors/<name>.npy  more of them (``prior_model: map, map_prior: <name>``): vlm_<object>, imported ones
      imagery.jpg      optional orthoimagery in the local frame (+ .jgw, .prj; nir.jpg: colour infrared)
      obstruction.png  with imagery: tree crowns and buildings at 1 m; the rendezvous points come from it
                       (no more than ``landing.max_obstructed`` of the ground within ``landing.radius_m``)
      suggestions.geojson  edits a model suggests (scripts/map_models.py), for review: not applied
      raw/             the OSM download, cached

Roads are lines, not nodes: the road graph is rebuilt on every load. Lines join only where they
share a vertex (as OSM ways do at junctions, and as lines snapped together in a GIS editor do),
so a bridge does not join the road under it. Each stretch between junctions gets nodes at most
``road_node_spacing`` apart along its curve; edges shorter than ``merge_m`` are contracted; only
the largest connected part is kept. The road cells of the terrain are drawn from this graph, so
they always match it.

``edits.geojson`` features, by their ``edit`` property (longitude and latitude, as GeoJSON is):

=================  ===================  ====================================================
``edit``           geometry             effect
=================  ===================  ====================================================
``road``           LineString           a road to add; an end within ``snap_m`` of a road
                                        vertex or line joins it there
``remove``         Point                the road node nearest it (within ``snap_m``) is removed
``remove``         Polygon              every road node inside is removed
``rendezvous``     Point                the road node nearest it (within ``rendezvous_snap_m``)
                                        is a rendezvous point whatever the cover
``no_rendezvous``  Point / Polygon      that node, or the nodes inside, are not
``no_target``      Polygon              the target is never there (no label, no prior)
``label``          Polygon              the cells inside carry the label in its ``label``
                                        property (e.g. ``parking``), as OSM's own do;
                                        ``"remove": true`` takes it away instead
``move``           Point                the road node nearest its ``from`` property
                                        (``[lon, lat]``, within ``snap_m``) moves to the point
``remove_edge``    LineString (2 pts)   the edge between the road nodes nearest its two ends
                                        (each within ``snap_m``) is removed
``blocked``        Point / Polygon      that node (within ``snap_m``), or the nodes inside, stay
                                        on the robots' map but cannot be traversed: a blockage
                                        they find by looking (``MapMismatch.blocked``, README
                                        §1.6), where ``remove`` takes the road off both
``canopy``         Polygon              tree cover in the cells inside (outside towns) is its
                                        ``canopy`` property (0 to 1): what hides things from
                                        the sensors, and without imagery the rendezvous points
``obstruction``    Polygon              with ``obstruction.png``: the ground inside is
                                        obstructed (``"obstructed": true``) or open (false)
                                        for the rendezvous rule
=================  ===================  ====================================================

``move`` and ``remove_edge`` act on the graph built from the lines, in file order (so a later one
finds a node where an earlier one moved it); edges longer than ``road_node_spacing`` after a move
are split. Then ``remove``, ``rendezvous`` / ``no_rendezvous`` and ``blocked`` act on the result.
``obstruction`` edits apply in file order. ``scripts/map_builder.py`` (a web UI) writes all of them.

Each edit's outcome (applied, or what it missed) is in ``scenario.meta["map_edits"]``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from marsupial_search.core import GridSpec, Terrain, TraversabilityGraph

from .geo import LocalFrame
from .visibility import Occlusion

MAP_FORMAT = 1
EDIT_KINDS = ("road", "remove", "rendezvous", "no_rendezvous", "no_target", "label", "move", "remove_edge",
              "blocked", "canopy", "obstruction")
_POLY = ("Polygon", "MultiPolygon")
EDIT_GEOMETRY = {  # the geometry types each edit takes
    "road": ("LineString", "MultiLineString"), "remove": ("Point",) + _POLY, "rendezvous": ("Point",),
    "no_rendezvous": ("Point",) + _POLY, "no_target": _POLY, "label": _POLY, "move": ("Point",),
    "remove_edge": ("LineString",), "blocked": ("Point",) + _POLY, "canopy": _POLY, "obstruction": _POLY,
}


@dataclasses.dataclass(frozen=True)
class RoadOptions:
    merge_m: float = 10.0  # edges shorter than this are contracted (dual junctions, tiny link stubs)
    snap_m: float = 10.0  # an added road's end joins a road within this; a remove point takes the node within this
    rendezvous_snap_m: float = 30.0  # a rendezvous edit takes the road node within this


# ------------------------------------------------------------------ files


def read_map_yaml(folder: Path) -> dict:
    import yaml

    with open(folder / "map.yaml") as f:
        doc = yaml.safe_load(f)
    if doc.get("format") != MAP_FORMAT:
        raise ValueError(f"{folder}/map.yaml: format {doc.get('format')!r}; this code reads format {MAP_FORMAT}")
    return doc


def read_geojson(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        doc = json.load(f)
    return list(doc.get("features", []))


def write_geojson(path: Path, features: list[dict]) -> str:
    """Write a FeatureCollection; returns its sha256 (map.yaml keeps the generated roads' one)."""
    text = json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":"))
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha256(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def map_frame(doc: dict) -> LocalFrame:
    return LocalFrame(**doc["projection"])


def map_grid(doc: dict) -> GridSpec:
    return GridSpec(origin=(0.0, 0.0), resolution=float(doc["cell_m"]), shape=tuple(int(v) for v in doc["shape"]))


def edit_problem(feature: dict) -> Optional[str]:
    """What is wrong with an ``edits.geojson`` feature (None: it can be applied), as far as the file alone
    tells: its kind, its geometry type, and the properties it needs."""
    if not isinstance(feature, dict) or feature.get("type") != "Feature":
        return "not a GeoJSON Feature"
    props, geom = feature.get("properties") or {}, feature.get("geometry") or {}
    kind = props.get("edit")
    if kind not in EDIT_GEOMETRY:
        return f"unknown edit {kind!r} (one of {', '.join(EDIT_KINDS)})"
    if geom.get("type") not in EDIT_GEOMETRY[kind]:
        return f"{kind}: needs a {' or '.join(EDIT_GEOMETRY[kind])}, not {geom.get('type')!r}"
    if not isinstance(geom.get("coordinates"), list) or not geom["coordinates"]:
        return f"{kind}: no coordinates"
    if kind == "remove_edge" and len(geom["coordinates"]) != 2:
        return "remove_edge: needs a line of exactly 2 points (the edge's ends)"
    if kind == "move" and not (isinstance(props.get("from"), list) and len(props["from"]) >= 2):
        return "move: needs a 'from' property, [lon, lat] of the node to move"
    if kind == "label" and not props.get("label"):
        return "label: needs a 'label' property"
    if kind == "canopy" and not (isinstance(props.get("canopy"), (int, float)) and 0 <= props["canopy"] <= 1):
        return "canopy: needs a 'canopy' property from 0 to 1"
    if kind == "obstruction" and not isinstance(props.get("obstructed"), bool):
        return "obstruction: needs an 'obstructed' property, true or false"
    return None


# ------------------------------------------------------------------ geometry


def points_in_polygon(xy: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """Per point of ``xy`` (n, 2): inside the polygon (its first ring the outline, the others holes)?
    Even-odd rule over all rings, which is the same for a valid polygon."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    inside = np.zeros(len(xy), dtype=bool)
    x, y = xy[:, 0], xy[:, 1]
    for ring in rings:
        ring = np.asarray(ring, dtype=float)
        x0, y0 = ring[:, 0], ring[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        for ax, ay, bx, by in zip(x0, y0, x1, y1):
            if ay == by:
                continue
            crosses = (ay > y) != (by > y)
            xc = ax + (y - ay) * (bx - ax) / (by - ay)
            inside ^= crosses & (x < xc)
    return inside


def _polygons(geom: dict, frame: LocalFrame) -> list[list[np.ndarray]]:
    """A (Multi)Polygon's polygons, each a list of rings in the local frame."""
    if geom["type"] == "Polygon":
        polys = [geom["coordinates"]]
    elif geom["type"] == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        return []
    return [[frame.forward_xy(np.asarray(r, dtype=float)[:, :2]) for r in poly] for poly in polys]


def _lines(geom: dict, frame: LocalFrame) -> list[np.ndarray]:
    if geom["type"] == "LineString":
        parts = [geom["coordinates"]]
    elif geom["type"] == "MultiLineString":
        parts = geom["coordinates"]
    else:
        return []
    return [frame.forward_xy(np.asarray(p, dtype=float)[:, :2]) for p in parts if len(p) >= 2]


def clip_polyline(line: np.ndarray, extent: tuple[float, float]) -> list[np.ndarray]:
    """The pieces of a polyline inside the rectangle [0, W] x [0, H] (Liang-Barsky per segment)."""
    W, H = extent
    pieces: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        t0, t1, ok = 0.0, 1.0, True
        for pk, qk in ((-d[0], p[0]), (d[0], W - p[0]), (-d[1], p[1]), (d[1], H - p[1])):
            if pk == 0:
                if qk < 0:
                    ok = False
                    break
                continue
            r = qk / pk
            if pk < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
        if not ok or t0 > t1:
            if cur:
                pieces.append(cur)
                cur = []
            continue
        a, b = p + t0 * d, p + t1 * d
        if not cur:
            cur = [a]
        elif np.any(cur[-1] != a):  # (re-entered: a new piece)
            pieces.append(cur)
            cur = [a]
        cur.append(b)
        if t1 < 1.0:
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)
    return [np.array(pc) for pc in pieces if len(pc) >= 2 and np.linalg.norm(np.diff(pc, axis=0), axis=1).sum() > 0]


def _key(p: np.ndarray) -> tuple[int, int]:
    """A vertex's identity: its position to the centimetre (lines join where they share one)."""
    return int(round(p[0] * 100.0)), int(round(p[1] * 100.0))


def _snap_ends(lines: list[np.ndarray], base: list[np.ndarray], snap_m: float) -> tuple[list[np.ndarray], list[int]]:
    """Join each end of ``lines`` to the nearest vertex of ``base`` within ``snap_m``, else to the nearest
    point on a ``base`` segment within it (inserting that point into the base line). Returns the lines and
    how many ends of each line joined."""
    joined: list[int] = []
    base = [b.copy() for b in base]
    out = []
    for line in lines:
        line = line.copy()
        joined.append(0)
        for end in (0, -1):
            if not base:
                break
            verts = np.concatenate(base)
            d, i = cKDTree(verts).query(line[end])
            if d <= snap_m:
                line[end] = verts[i]
                joined[-1] += 1
                continue
            best = (np.inf, None, None, None)
            for bi, b in enumerate(base):
                a, c = b[:-1], b[1:]
                ac = c - a
                t = np.clip(((line[end] - a) * ac).sum(1) / np.maximum((ac * ac).sum(1), 1e-12), 0.0, 1.0)
                proj = a + t[:, None] * ac
                dd = np.linalg.norm(proj - line[end], axis=1)
                k = int(np.argmin(dd))
                if dd[k] < best[0]:
                    best = (dd[k], bi, k, proj[k])
            if best[0] <= snap_m:
                _, bi, k, pt = best
                base[bi] = np.insert(base[bi], k + 1, pt, axis=0)
                line[end] = pt
                joined[-1] += 1
        out.append(line)
    return base + out, joined


def road_graph_from_lines(lines: list[np.ndarray], spacing: float, merge_m: float,
                          extent: tuple[float, float]) -> tuple[TraversabilityGraph, dict]:
    """The road graph of polylines (local frame), clipped to the map: see the module docstring.
    Returns the graph and counts for the report."""
    pieces = [pc for line in lines for pc in clip_polyline(np.asarray(line, dtype=float), extent)]
    count: dict[tuple[int, int], int] = {}
    for pc in pieces:
        for p in pc[1:-1]:
            count[_key(p)] = count.get(_key(p), 0) + 1
        for p in (pc[0], pc[-1]):
            count[_key(p)] = count.get(_key(p), 0) + 2  # an end always keeps its node
    node_of: dict[tuple[int, int], int] = {}
    pos: list[np.ndarray] = []
    edges: list[tuple[int, int]] = []

    def node(p) -> int:
        k = _key(p)
        if k not in node_of:
            node_of[k] = len(pos)
            pos.append(np.asarray(p, dtype=float))
        return node_of[k]

    for pc in pieces:
        cuts = [0] + [i for i in range(1, len(pc) - 1) if count[_key(pc[i])] >= 2] + [len(pc) - 1]
        for i0, i1 in zip(cuts[:-1], cuts[1:]):
            chain = pc[i0:i1 + 1]
            seg = np.linalg.norm(np.diff(chain, axis=0), axis=1)
            L = float(seg.sum())
            if L <= 0:
                continue
            n = max(int(np.ceil(L / spacing)), 1)
            s = np.r_[0.0, np.cumsum(seg)]
            inner = [np.array([np.interp(t, s, chain[:, 0]), np.interp(t, s, chain[:, 1])])
                     for t in L * np.arange(1, n) / n]
            prev = node(chain[0])
            for q in inner:
                pos.append(q)
                cur = len(pos) - 1
                edges.append((prev, cur))
                prev = cur
            edges.append((prev, node(chain[-1])))
    if not pos:
        raise ValueError("no road inside the map")
    P = np.array(pos)
    E = np.array(edges, dtype=int).reshape(-1, 2)
    n_raw = len(P)
    P, E = _contract_short(P, E, merge_m)
    P, E = _split_long(P, E, spacing)
    P, E, dropped = _largest_part(P, E)
    stats = {"road_lines": len(lines), "road_pieces": len(pieces), "road_nodes_raw": n_raw,
             "road_nodes_dropped": dropped}
    return TraversabilityGraph(P, E, name="road"), stats


def _contract_short(P: np.ndarray, E: np.ndarray, merge_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Contract edges shorter than ``merge_m`` (union-find along edges only: never across a gap)."""
    if merge_m <= 0 or not len(E):
        return P, E
    parent = np.arange(len(P))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    for (a, b), l in zip(E, L):
        if l < merge_m:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(len(P))])
    uniq, remap = np.unique(roots, return_inverse=True)
    deg = np.bincount(E.ravel(), minlength=len(P))
    # each merged node sits at its members' highest-degree node (a junction stays where it is)
    newP = np.empty((len(uniq), 2))
    best = np.full(len(uniq), -1)
    for i in range(len(P)):
        g = remap[i]
        if deg[i] > best[g]:
            best[g], newP[g] = deg[i], P[i]
    E2 = remap[E]
    E2 = E2[E2[:, 0] != E2[:, 1]]
    return newP, np.unique(np.sort(E2, axis=1), axis=0)


def _split_long(P: np.ndarray, E: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Split any edge longer than ``spacing`` into equal straight parts."""
    pos, edges = list(P), []
    for a, b in E:
        n = int(np.ceil(np.linalg.norm(P[b] - P[a]) / spacing - 1e-9))
        prev = a
        for k in range(1, n):
            pos.append(P[a] + (P[b] - P[a]) * k / n)
            edges.append((prev, len(pos) - 1))
            prev = len(pos) - 1
        edges.append((prev, b))
    return np.array(pos), np.array(edges, dtype=int).reshape(-1, 2)


def _largest_part(P: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    g = TraversabilityGraph(P, E)
    ncomp, labels = connected_components(g.csr, directed=False)
    if ncomp <= 1:
        return P, E, 0
    keep = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    idx = -np.ones(len(P), dtype=int)
    idx[keep] = np.arange(len(keep))
    e = idx[E]
    return P[keep], e[(e >= 0).all(axis=1)], len(P) - len(keep)


def _remove_nodes(P: np.ndarray, E: np.ndarray, drop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.flatnonzero(~drop)
    idx = -np.ones(len(P), dtype=int)
    idx[keep] = np.arange(len(keep))
    e = idx[E]
    return P[keep], e[(e >= 0).all(axis=1)]


def _node_edits(road: TraversabilityGraph, edits: list[dict], frame: LocalFrame, opts: RoadOptions, spacing: float,
                stats: dict, log: list[str]) -> TraversabilityGraph:
    """``move`` and ``remove_edge`` edits on the graph built from the lines, in file order (module docstring)."""
    if not edits:
        return road
    P, E = road.positions.copy(), road.edges.copy()
    for f in edits:
        props, g, i = f.get("properties") or {}, f["geometry"], f["_i"]
        kind = props["edit"]
        if kind == "move":
            src = props.get("from")
            if g["type"] != "Point" or not isinstance(src, (list, tuple)) or len(src) < 2:
                log.append(f"edit {i}: move: needs a Point and a 'from' property ([lon, lat]): ignored")
                continue
            a = frame.forward_xy(np.asarray(src, dtype=float)[:2])[0]
            b = frame.forward_xy(np.asarray(g["coordinates"], dtype=float)[:2])[0]
            d, j = cKDTree(P).query(a)
            if d > opts.snap_m:
                log.append(f"edit {i}: move: no road node within {opts.snap_m:g} m of 'from' (nearest {d:.0f} m): ignored")
                continue
            log.append(f"edit {i}: move: node {j} moved {np.linalg.norm(b - P[j]):.0f} m")
            P[j] = b
        else:
            coords = g.get("coordinates") or []
            if g["type"] != "LineString" or len(coords) != 2:
                log.append(f"edit {i}: remove_edge: needs a LineString of 2 points: ignored")
                continue
            d, (j0, j1) = cKDTree(P).query(frame.forward_xy(np.asarray(coords, dtype=float)[:, :2]))
            if d.max() > opts.snap_m or j0 == j1:
                log.append(f"edit {i}: remove_edge: no two road nodes within {opts.snap_m:g} m of its ends "
                           f"(nearest {d.max():.0f} m): ignored")
                continue
            hit = ((E[:, 0] == j0) & (E[:, 1] == j1)) | ((E[:, 0] == j1) & (E[:, 1] == j0))
            if not hit.any():
                log.append(f"edit {i}: remove_edge: nodes {j0} and {j1} share no edge: ignored")
                continue
            E = E[~hit]
            log.append(f"edit {i}: remove_edge: between nodes {j0} and {j1}")
    P, E = _split_long(P, E, spacing)
    P, E, cut = _largest_part(P, E)
    if cut:
        stats["road_nodes_dropped"] += cut
        log.append(f"move / remove_edge: {cut} road node(s) cut off from the rest were dropped")
    return TraversabilityGraph(P, E, name="road")


def cells_in_polygons(grid: GridSpec, polygons: list[list[np.ndarray]]) -> np.ndarray:
    X, Y = grid.cell_centers()
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    out = np.zeros(len(pts), dtype=bool)
    for rings in polygons:
        out |= points_in_polygon(pts, rings)
    return out.reshape(grid.shape)


def obstruction_raster(folder: Path, doc: dict,
                       overrides: Optional[list[tuple[list[list[np.ndarray]], bool]]] = None) -> tuple[np.ndarray, float]:
    """``obstruction.png`` (True: tree crown or building; rows top-down) and its pixel size, with
    ``overrides`` (polygons in the local frame, obstructed or not) drawn on in order."""
    from PIL import Image, ImageDraw

    obs = np.asarray(Image.open(folder / "obstruction.png")) > 127
    res = float((doc.get("imagery") or {}).get("obstruction_m", 1.0))
    if overrides:
        obs = obs.copy()
        H = obs.shape[0] * res
        for polys, value in overrides:
            img = Image.new("L", (obs.shape[1], obs.shape[0]), 0)
            draw = ImageDraw.Draw(img)
            for rings in polys:
                for k, ring in enumerate(rings):
                    if len(ring) >= 3:
                        draw.polygon([(x / res, (H - y) / res) for x, y in ring], fill=0 if k else 1)
            obs[np.asarray(img, dtype=bool)] = value
    return obs, res


def landing_open(folder: Path, doc: dict, xy: np.ndarray, landing: dict, terrain_base: np.ndarray,
                 grid: GridSpec, overrides: Optional[list] = None) -> np.ndarray:
    """Per point: at most ``max_obstructed`` of the ground within ``radius_m`` is tree crown or building
    (``obstruction.png``, with ``obstruction`` edits as ``overrides``), and (unless ``in_towns``) not in a
    town cell."""
    obs, res = obstruction_raster(folder, doc, overrides)
    H = obs.shape[0] * res
    rad = float(landing.get("radius_m", 8.0))
    k = int(np.ceil(rad / res))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    disk = (dx * res) ** 2 + (dy * res) ** 2 <= rad ** 2
    pad = np.pad(obs, k, constant_values=True)  # past the map's edge counts as obstructed
    out = np.zeros(len(xy), dtype=bool)
    for i, (x, y) in enumerate(xy):
        c, r = int(x / res) + k, int((H - y) / res) + k
        win = pad[r - k:r + k + 1, c - k:c + k + 1]
        out[i] = win.shape == disk.shape and win[disk].mean() <= float(landing.get("max_obstructed", 0.05))
    if not landing.get("in_towns", False):
        rr = np.clip((xy[:, 1] / grid.resolution).astype(int), 0, grid.rows - 1)
        cc = np.clip((xy[:, 0] / grid.resolution).astype(int), 0, grid.cols - 1)
        out &= terrain_base[rr, cc] != int(Terrain.URBAN)
    return out


# ------------------------------------------------------------------ load


def load_world(cfg):
    """The world in ``cfg.map_dir``, and ``cfg`` with the map's size and cell size."""
    from . import generator as gen

    folder = Path(cfg.map_dir)
    if not (folder / "map.yaml").exists():
        raise FileNotFoundError(f"map_dir {folder}: no map.yaml (build one with scripts/build_real_map.py)")
    doc = read_map_yaml(folder)
    frame, grid = map_frame(doc), map_grid(doc)
    size = (grid.cols * grid.resolution, grid.rows * grid.resolution)
    cfg = dataclasses.replace(cfg, size_m=size, cell_m=grid.resolution)
    opts = RoadOptions(**(doc.get("road_options") or {}))
    with np.load(folder / "layers.npz") as z:
        layers = {k: z[k] for k in z.files}

    edit_log: list[str] = []
    base_lines = [ln for f in read_geojson(folder / "roads.geojson") for ln in _lines(f["geometry"], frame)]
    edits = read_geojson(folder / "edits.geojson")
    by_kind: dict[str, list[dict]] = {k: [] for k in EDIT_KINDS}
    for i, f in enumerate(edits):
        kind = (f.get("properties") or {}).get("edit")
        if kind not in by_kind:
            edit_log.append(f"edit {i}: unknown edit {kind!r} (one of {', '.join(EDIT_KINDS)}): ignored")
            continue
        by_kind[kind].append(dict(f, _i=i))

    added = [(f["_i"], ln) for f in by_kind["road"] for ln in _lines(f["geometry"], frame)]
    lines = base_lines
    if added:
        lines, joined = _snap_ends([ln for _, ln in added], base_lines, opts.snap_m)
        for (i, _), n in zip(added, joined):
            edit_log.append(f"edit {i}: road: added, {n} of its 2 ends joined a road" +
                            ("" if n else f" (none within {opts.snap_m:g} m: it is dropped unless it joins another)"))
        edit_log.append(f"road: {len(added)} line(s) added, {sum(joined)} of their {2 * len(added)} ends joined a road")
    road, stats = road_graph_from_lines(lines, gen.road_node_spacing(cfg), opts.merge_m, size)
    road = _node_edits(road, sorted(by_kind["move"] + by_kind["remove_edge"], key=lambda f: f["_i"]), frame, opts,
                       gen.road_node_spacing(cfg), stats, edit_log)

    P, E = road.positions, road.edges
    drop = np.zeros(len(P), dtype=bool)
    for f in by_kind["remove"]:
        g = f["geometry"]
        if g["type"] == "Point":
            xy = frame.forward_xy(np.asarray(g["coordinates"])[:2])[0]
            d, j = cKDTree(P).query(xy)
            if d <= opts.snap_m:
                drop[j] = True
                edit_log.append(f"edit {f['_i']}: remove: node {j} ({d:.0f} m away)")
            else:
                edit_log.append(f"edit {f['_i']}: remove: no road node within {opts.snap_m:g} m (nearest {d:.0f} m): ignored")
        else:
            inside = np.zeros(len(P), dtype=bool)
            for rings in _polygons(g, frame):
                inside |= points_in_polygon(P, rings)
            drop |= inside
            edit_log.append(f"edit {f['_i']}: remove: {int(inside.sum())} road node(s) inside")
    if drop.any():
        P, E = _remove_nodes(P, E, drop)
        P, E, cut = _largest_part(P, E)
        stats["road_nodes_removed"] = int(drop.sum())
        stats["road_nodes_dropped"] += cut
        if cut:
            edit_log.append(f"remove: {cut} more road node(s) cut off from the rest were dropped")
        road = TraversabilityGraph(P, E, name="road")

    force, ban = [], []
    landing = (doc.get("imagery") or {}).get("landing")
    has_obstruction = bool(landing) and (folder / "obstruction.png").exists()
    overrides = []
    for f in by_kind["obstruction"]:
        value = (f.get("properties") or {}).get("obstructed")
        polys = _polygons(f["geometry"], frame)
        if not has_obstruction:
            edit_log.append(f"edit {f['_i']}: obstruction: the map has no obstruction.png (built without imagery): "
                            "ignored")
        elif not isinstance(value, bool) or not polys:
            edit_log.append(f"edit {f['_i']}: obstruction: needs a Polygon and 'obstructed' true or false: ignored")
        else:
            overrides.append((polys, value))
            edit_log.append(f"edit {f['_i']}: obstruction: ground inside marked {'obstructed' if value else 'open'}")
    if has_obstruction:
        open_ = landing_open(folder, doc, road.positions, landing, layers["terrain_base"], grid, overrides)
        force.extend(road.positions[open_])
        ban.extend(road.positions[~open_])
        stats["rendezvous_from_imagery"] = int(open_.sum())
    n_imagery = (len(force), len(ban))
    for kind, dest in (("rendezvous", force), ("no_rendezvous", ban)):
        for f in by_kind[kind]:
            g = f["geometry"]
            if g["type"] == "Point":
                xy = frame.forward_xy(np.asarray(g["coordinates"])[:2])[0]
                d, j = cKDTree(road.positions).query(xy)
                if d <= opts.rendezvous_snap_m:
                    dest.append(road.positions[j])
                    edit_log.append(f"edit {f['_i']}: {kind}: road node at {d:.0f} m")
                else:
                    edit_log.append(f"edit {f['_i']}: {kind}: no road node within {opts.rendezvous_snap_m:g} m "
                                    f"(nearest {d:.0f} m): ignored")
            else:
                inside = np.zeros(road.n_nodes, dtype=bool)
                for rings in _polygons(g, frame):
                    inside |= points_in_polygon(road.positions, rings)
                dest.extend(road.positions[inside])
                edit_log.append(f"edit {f['_i']}: {kind}: {int(inside.sum())} road node(s) inside")

    if n_imagery != (0, 0):
        f_img, b_img = np.array(force[:n_imagery[0]]).reshape(-1, 2), np.array(ban[:n_imagery[1]]).reshape(-1, 2)
        f_ed, b_ed = np.array(force[n_imagery[0]:]).reshape(-1, 2), np.array(ban[n_imagery[1]:]).reshape(-1, 2)
        named = np.concatenate([f_ed, b_ed])

        def drop(a):
            if not len(named) or not len(a):
                return a
            d, _ = cKDTree(named).query(a)
            return a[d > 1e-6]

        force = list(drop(f_img)) + list(f_ed)
        ban = list(drop(b_img)) + list(b_ed)
    blocked = []
    for f in by_kind["blocked"]:
        g = f["geometry"]
        if g["type"] == "Point":
            xy = frame.forward_xy(np.asarray(g["coordinates"])[:2])[0]
            d, j = cKDTree(road.positions).query(xy)
            if d <= opts.snap_m:
                blocked.append(road.positions[j])
                edit_log.append(f"edit {f['_i']}: blocked: road node at {d:.0f} m")
            else:
                edit_log.append(f"edit {f['_i']}: blocked: no road node within {opts.snap_m:g} m "
                                f"(nearest {d:.0f} m): ignored")
        else:
            inside = np.zeros(road.n_nodes, dtype=bool)
            for rings in _polygons(g, frame):
                inside |= points_in_polygon(road.positions, rings)
            blocked.extend(road.positions[inside])
            edit_log.append(f"edit {f['_i']}: blocked: {int(inside.sum())} road node(s) inside")

    no_target = layers.get("no_target", np.zeros(grid.shape, dtype=bool)).astype(bool)
    for f in by_kind["no_target"]:
        polys = _polygons(f["geometry"], frame)
        cells = cells_in_polygons(grid, polys) if polys else np.zeros(grid.shape, dtype=bool)
        no_target = no_target | cells
        edit_log.append(f"edit {f['_i']}: no_target: {int(cells.sum())} cell(s)")

    # terrain: the base (urban / vegetation) with the road cells drawn from the graph, as the generator does
    terrain = layers["terrain_base"].astype(np.int8).copy()
    r, c = gen._road_cells(grid, road, cfg.cell_m / 4)
    keep = terrain[r, c] != int(Terrain.URBAN)
    terrain[r[keep], c[keep]] = int(Terrain.ROAD)
    veg, urban = terrain == int(Terrain.VEGETATION), terrain == int(Terrain.URBAN)
    canopy = np.where(veg, np.clip(layers.get("canopy", np.zeros(grid.shape)), 0.0, 1.0), 0.0)
    on_road = terrain == int(Terrain.ROAD)
    source = (doc.get("imagery") or {}).get("canopy_source", "osm")
    if on_road.any():
        # OSM tags woods, not what overhangs a road: a share of the trees round it, as the generator does.
        # Imagery measures the crowns over the road's cell: keep that (with "max", the larger of the two).
        osm_c = np.where(veg, np.clip(layers.get("canopy_osm", layers.get("canopy", np.zeros(grid.shape))), 0, 1), 0.0)
        formula = cfg.road_canopy * gen._trees_round(osm_c, terrain)[on_road]
        if source == "osm" or "canopy_imagery" not in layers:
            canopy[on_road] = formula
        else:
            measured = np.clip(layers["canopy_imagery"][on_road], 0.0, 1.0)
            canopy[on_road] = measured if source == "imagery" else np.maximum(formula, measured)
    for f in by_kind["canopy"]:
        value = (f.get("properties") or {}).get("canopy")
        polys = _polygons(f["geometry"], frame)
        if not isinstance(value, (int, float)) or not polys:
            edit_log.append(f"edit {f['_i']}: canopy: needs a Polygon and a 'canopy' property (0 to 1): ignored")
            continue
        cells = cells_in_polygons(grid, polys) & ~urban
        canopy[cells] = float(np.clip(value, 0.0, 1.0))
        edit_log.append(f"edit {f['_i']}: canopy: {int(cells.sum())} cell(s) set to {float(value):.2f}")
    canyon = np.where(urban, layers.get("canyon", np.ones(grid.shape)), 0.0)
    tv = gen.TARGET_VISIBILITY.get(cfg.target_object, gen.TargetVisibility(0.0, 0.0, 1.0, 1.0))
    cover = Occlusion(canopy=canopy, canyon=canyon, ground_veg_occlusion=cfg.ground_veg_occlusion,
                      air_p=tv.air_p, ground_p=tv.ground_p)

    labels = {k[len("label_"):]: v.astype(bool) for k, v in layers.items() if k.startswith("label_")}
    for f in by_kind["label"]:
        props = f.get("properties") or {}
        name = props.get("label")
        polys = _polygons(f["geometry"], frame)
        if not name or not polys:
            edit_log.append(f"edit {f['_i']}: label: needs a Polygon and a 'label' property: ignored")
            continue
        cells = cells_in_polygons(grid, polys)
        have = labels.get(name, np.zeros(grid.shape, dtype=bool))
        labels[name] = have & ~cells if props.get("remove") else have | cells
        edit_log.append(f"edit {f['_i']}: label {name}: {'removed from' if props.get('remove') else 'added to'} "
                        f"{int(cells.sum())} cell(s)")
    prior_path = folder / "priors" / f"{cfg.map_prior}.npy" if cfg.map_prior else folder / "prior.npy"
    if cfg.map_prior and not prior_path.exists():
        have = sorted(q.stem for q in (folder / "priors").glob("*.npy"))
        raise FileNotFoundError(f"map_prior {cfg.map_prior!r}: no {prior_path}; the folder has {have}")
    prior = np.load(prior_path) if prior_path.exists() else None
    world = gen.World(
        grid=grid, size_m=size, terrain=terrain, road=road, cover=cover, rng=np.random.default_rng(cfg.seed),
        labels=labels, prior=prior, no_target=no_target if no_target.any() else None,
        rendezvous_force=np.array(force).reshape(-1, 2), rendezvous_ban=np.array(ban).reshape(-1, 2),
        road_blocked=np.array(blocked).reshape(-1, 2) if blocked else None,
        meta={"map_dir": str(folder), "map_name": doc.get("name", folder.name), "map_frame": frame.proj4(),
              "map_edits": edit_log, "map_road_stats": stats,
              "map_landing": landing if landing and (folder / "obstruction.png").exists() else None,
              "map_no_target_fraction": float(no_target.mean()),
              "map_imagery_source": (doc.get("imagery") or {}).get("attribution") or None},
    )
    return world, cfg
