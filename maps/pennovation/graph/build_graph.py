"""The Pennovation traversability graph: the supplied waypoints, filled in and connected, written as ``roads.geojson``.

    python maps/pennovation/graph/build_graph.py      # (conda env air-ground) rewrites ../roads.geojson and graph/*

The map folder's ``roads.geojson`` is this graph, not OSM's roads: one straight line per edge, so the loader
(``sim/map_dir.py``) rebuilds exactly these nodes (``road_options: {merge_m: 0.5}`` in map.yaml keeps the short
edges). A rebuild with ``build_real_map.py`` refuses to overwrite it (``--force`` would put OSM's roads back:
run this again after one).

Inputs, all in the map folder:

* ``waypoints.json`` / ``waypoints_overlay.jpg``: the supplied graph (400 waypoints) and its picture, from which
  the supplied traversability mask (not supplied as a file) is read back: the pink of the overlay.
* ``composed_tiles.jpg``: the imagery (0.114 m/px, north up), georeferenced by the waypoints' own pixel and
  lon/lat pairs (an affine fit, residual 0.04 px).
* ``graph/osm.json``: OpenStreetMap round the area (building footprints, water), as downloaded for the review.
* ``graph/review_annotations.webp``: the review: red areas dropped, blue bars connected.

Steps:

1. Traversable ground: the supplied mask, plus ground that looks paved, gravel or dirt (grey or beige, not
   green), minus building footprints (OSM, and one roof OSM lacks), water and the red areas of the review;
   plus the mowed tracks of the lower meadow (traced by hand, ``TRACKS``) and the review's blue bars, 1.6 m wide.
2. Nodes: the supplied waypoints, except those on a roof or in a red area (one within 1 m of the ground is moved
   onto it); then the supplied generator's rule on the ground they leave uncovered: an 8.37 m lattice, a node
   at the centroid of each cell's uncovered ground when that is 10 % of the cell, 4.72 m coverage, no two
   nodes closer than 4.18 m.
3. Edges: each node to its neighbours within 1.5 lattice sides, when a path on the ground (0.46 m grid) is at
   most 1.6 times the straight line; each blue bar's end nodes joined along it.
4. Parts the ground leaves apart are joined to the largest along the cheapest path (off the ground costs 4 times
   as much; roofs, water and red areas cannot be crossed), with a node every lattice side.
5. An edge whose path is over 1.4 times its straight line (round a tree island, say) gets a node at the path's
   bend, so the straight edges the loader draws stay on the ground and near its length.

The roof OSM lacks (``UNMAPPED_ROOFS``) is also in ``../edits.geojson`` as an ``obstruction`` edit, so the landing
rule does not count it as open ground (OSM's footprints and the imagery's tree crowns make ``obstruction.png``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
sys.path.insert(0, str(MAP.parent.parent))
from marsupial_search.realmap import osm  # noqa: E402
from marsupial_search.sim.map_dir import write_geojson  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

# Mowed tracks in the lower meadow, traced by hand on composed_tiles.jpg (pixels: column, row)
TRACKS = {
    "main_diagonal": [(1415, 1485), (1395, 1530), (1370, 1600), (1347, 1650), (1328, 1700), (1308, 1750),
                      (1292, 1810), (1275, 1850), (1255, 1900), (1235, 1950), (1215, 2000), (1203, 2045),
                      (1192, 2100), (1183, 2160)],
    "east_diagonal": [(1585, 1550), (1562, 1600), (1546, 1650), (1532, 1700), (1520, 1750), (1508, 1800),
                      (1497, 1850), (1488, 1900), (1476, 1950), (1465, 2000), (1455, 2050), (1450, 2085)],
    "cross_diagonal": [(1203, 2045), (1250, 2020), (1300, 1985), (1345, 1962), (1400, 1940), (1450, 1905),
                       (1497, 1855)],
    "tree_row": [(1165, 1630), (1175, 1655), (1210, 1710), (1240, 1760), (1292, 1810), (1320, 1870), (1350, 1925),
                 (1375, 1960), (1400, 2000), (1425, 2040), (1445, 2080), (1455, 2110)],
    "east_west_west": [(1160, 1400), (1230, 1420), (1290, 1448), (1330, 1460)],
    "east_west_east": [(1550, 1530), (1600, 1545), (1650, 1558), (1700, 1570)],
}
TRACK_WIDTH_M = 1.6
# connections asked for after the review, beside the annotated ones (pixels): the top of the right meadow path
EXTRA_BARS = [[(1580.0, 910.0), (1505.0, 848.0)]]
# a roof OSM lacks (top left; pixels)
UNMAPPED_ROOFS = [[(50, 0), (305, 0), (300, 165), (55, 130)]]
DS = 4  # path search on 4 x 4 pixel blocks (0.46 m)
BEND_DETOUR = 1.4


def main() -> None:
    d = json.loads((MAP / "waypoints.json").read_text())
    st = d["settings"]
    SX = d["scale_m_per_px"]["x"]
    SIDE, RCOV, MINSEP, MAXDET = (st["grid_cell_side_m"], st["coverage_radius_m"], st["min_separation_m"],
                                  st["max_detour_ratio"])
    W, H = d["source"]["image_size_px"]["width"], d["source"]["image_size_px"]["height"]
    wp = d["waypoints"]

    # georeference: lon/lat -> pixel, fitted to the waypoints
    ll = np.array([[p["lon"], p["lat"], 1.0] for p in wp])
    P0 = np.array([[p["px"], p["py"]] for p in wp])
    A = np.linalg.lstsq(ll, P0, rcond=None)[0]

    def ll2px(c):
        c = np.asarray(c, float)[:, :2]
        return np.c_[c, np.ones(len(c))] @ A

    def px2ll(p):
        return (np.asarray(p, float) - A[2]) @ np.linalg.inv(A[:2])

    data = osm.parse(json.loads((HERE / "osm.json").read_text()))

    def poly_mask(pred, polys_px=()):
        img = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(img)
        for a in data.areas:
            if pred(a.tags):
                for rings in a.polygons:
                    for k, r in enumerate(rings):
                        dr.polygon([tuple(q) for q in ll2px(r)], fill=0 if k else 1)
        for poly in polys_px:
            dr.polygon(poly, fill=1)
        return np.asarray(img, bool)

    # ------------------------------------------------------------ 1. traversable ground
    ov = np.asarray(Image.open(MAP / "waypoints_overlay.jpg").convert("RGB"), int)
    supplied = ndi.binary_closing((ov[..., 0] - ov[..., 2] > 35) & (np.abs(ov[..., 1] - ov[..., 2]) < 30), iterations=3)
    img = np.asarray(Image.open(MAP / "composed_tiles.jpg").convert("RGB"), float)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    V = img.max(2)
    veg = ndi.median_filter((2 * G - R - B > 18) | ((G / (R + G + B + 1) > 0.37) & (V < 200)), 5)
    paved = ndi.binary_opening(~veg & (V > 60) & ((V - img.min(2)) / (V + 1) < 0.35), iterations=3)
    roofs = poly_mask(lambda t: "building" in t, UNMAPPED_ROOFS)
    water = poly_mask(lambda t: t.get("natural") == "water")
    red, bars = review_annotations(HERE / "review_annotations.webp", W, H)
    bars = bars + EXTRA_BARS
    blocked = ndi.binary_dilation(roofs, iterations=3) | water | red
    T = (supplied | ndi.binary_opening(paved, iterations=3)) & ~blocked
    T = ndi.binary_closing(T, iterations=4) & ~blocked
    tr = Image.new("L", (W, H), 0)
    width = int(round(TRACK_WIDTH_M / SX))
    for pts in TRACKS.values():
        ImageDraw.Draw(tr).line(pts, fill=1, width=width, joint="curve")
    for (ax, ay), (bx, by) in bars:  # 2 m longer at both ends, to meet the ground they join
        u = np.array([bx - ax, by - ay]) / np.hypot(bx - ax, by - ay) * 2.0 / SX
        ImageDraw.Draw(tr).line([(ax - u[0], ay - u[1]), (bx + u[0], by + u[1])], fill=1, width=width)
    track = np.asarray(tr, bool) & ~blocked
    T = T | track
    lab, n = ndi.label(T)
    sizes = ndi.sum(T, lab, range(1, n + 1))
    r0, c0 = P0[:, 1].round().astype(int).clip(0, H - 1), P0[:, 0].round().astype(int).clip(0, W - 1)
    with_wp = np.unique(lab[r0, c0])
    T = np.isin(lab, np.union1d(1 + np.flatnonzero(sizes * SX * SX >= 25.0), with_wp[with_wp > 0]))
    print(f"traversable ground: {T.sum() * SX * SX:.0f} m2")

    # ------------------------------------------------------------ 2. nodes
    dist, (ir, ic) = ndi.distance_transform_edt(~T, return_indices=True)
    nodes, origin, src_id, dropped = [], [], [], []
    for i, (x, y) in enumerate(P0):
        r, c = r0[i], c0[i]
        if T[r, c]:
            nodes.append((x, y))
        elif dist[r, c] * SX <= 1.0:
            nodes.append((float(ic[r, c]), float(ir[r, c])))
        elif not blocked[r, c]:
            nodes.append((x, y))
        else:
            dropped.append(i)
            continue
        origin.append("supplied")
        src_id.append(i)
    print(f"supplied waypoints: {len(nodes)} kept, {len(dropped)} dropped (roofs, red areas)")
    rc = RCOV / SX
    yy, xx = np.mgrid[0:H, 0:W]
    cov = np.zeros((H, W), bool)
    for x, y in nodes:
        x0, x1, y0, y1 = int(max(x - rc, 0)), int(min(x + rc + 1, W)), int(max(y - rc, 0)), int(min(y + rc + 1, H))
        cov[y0:y1, x0:x1] |= (xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2 <= rc ** 2
    side = SIDE / SX
    new = []
    for j in range(int(np.ceil(H / side))):  # rows from the bottom
        for i in range(int(np.ceil(W / side))):
            x0, x1 = int(i * side), int(min((i + 1) * side, W))
            y1, y0 = int(H - j * side), int(max(H - (j + 1) * side, 0))
            cell = T[y0:y1, x0:x1] & ~cov[y0:y1, x0:x1]
            if cell.size == 0 or cell.mean() < st["cell_fill"]:
                continue
            ys, xs = np.nonzero(cell)
            cx, cy = xs.mean() + x0, ys.mean() + y0
            if not T[int(cy), int(cx)]:
                k = np.argmin((xs + x0 - cx) ** 2 + (ys + y0 - cy) ** 2)
                cx, cy = xs[k] + x0, ys[k] + y0
            pts = np.array(nodes + new)
            if np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) * SX < MINSEP:
                continue
            new.append((float(cx), float(cy)))
    nodes += new
    origin += ["track" if track[int(y), int(x)] and not supplied[int(y), int(x)] else "fill" for x, y in new]
    src_id += [None] * len(new)
    NP = np.array(nodes)
    print(f"fill: {len(new)} new nodes")

    # ------------------------------------------------------------ 3. edges along the ground
    hc, wc = H // DS, W // DS
    Tc = T[:hc * DS, :wc * DS].reshape(hc, DS, wc, DS).mean((1, 3)) >= 0.5
    blk = blocked[:hc * DS, :wc * DS].reshape(hc, DS, wc, DS).mean((1, 3)) >= 0.5

    def grid_graph(cost):
        idx = np.arange(hc * wc).reshape(hc, wc)
        rows, cols, vals = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = idx[0:hc - dr, max(0, -dc):wc - max(0, dc)].ravel()
            b = idx[dr:hc, max(0, dc):wc + min(0, dc)].ravel()
            w = 0.5 * (cost.ravel()[a] + cost.ravel()[b]) * np.hypot(dr, dc) * DS * SX
            ok = np.isfinite(w)
            rows.append(a[ok]); cols.append(b[ok]); vals.append(w[ok])
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        return coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(hc * wc, hc * wc)).tocsr()

    def node_pix(p):
        r, c = int(min(p[1] // DS, hc - 1)), int(min(p[0] // DS, wc - 1))
        if not Tc[r, c]:
            ys, xs = np.nonzero(Tc[max(r - 4, 0):r + 5, max(c - 4, 0):c + 5])
            if len(ys):
                k = np.argmin((ys + max(r - 4, 0) - r) ** 2 + (xs + max(c - 4, 0) - c) ** 2)
                r, c = ys[k] + max(r - 4, 0), xs[k] + max(c - 4, 0)
        return r * wc + c

    def path_px(pred, src, dst):
        out, k = [], dst
        while k != src and k >= 0:
            out.append(k)
            k = pred[k]
        out = np.array([src] + out[::-1])
        return np.c_[(out % wc + 0.5) * DS, (out // wc + 0.5) * DS]

    G_T = grid_graph(np.where(Tc, 1.0, np.inf))
    NPIX = np.array([node_pix(p) for p in NP])
    tree = cKDTree(NP * SX)
    pairs = set()
    for i, p in enumerate(NP * SX):
        dd, jj = tree.query(p, k=9, distance_upper_bound=1.5 * SIDE + 1e-6)
        pairs |= {(min(i, j), max(i, j)) for dij, j in zip(dd[1:], jj[1:]) if np.isfinite(dij)}
    by_src: dict[int, list[int]] = {}
    for a, b in pairs:
        by_src.setdefault(a, []).append(b)
    edges: dict[tuple[int, int], dict] = {}
    srcs = sorted(by_src)
    for s0 in range(0, len(srcs), 64):
        chunk = srcs[s0:s0 + 64]
        D, PR = dijkstra(G_T, indices=NPIX[chunk], return_predecessors=True, limit=MAXDET * 1.5 * SIDE + 3)
        for k, a in enumerate(chunk):
            for b in by_src[a]:
                L, straight = D[k, NPIX[b]], np.hypot(*(NP[a] - NP[b])) * SX
                if np.isfinite(L) and L <= MAXDET * straight + 1.0:
                    pts = path_px(PR[k], NPIX[a], NPIX[b])
                    edges[(a, b)] = {"len": float(L), "path": simplify(np.r_[NP[a][None], pts[1:-1], NP[b][None]], 0.5 / SX),
                                     "kind": "ground"}

    def adjacency(weighted: bool):
        e = np.array(list(edges), dtype=int).reshape(-1, 2)
        w = np.array([v["len"] for v in edges.values()]) if weighted else np.ones(len(e))
        return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(NP), len(NP))).tocsr()

    kd = cKDTree(NP)
    for bar in bars:
        ia, ib = (int(kd.query(q)[1]) for q in bar)
        D, PR = dijkstra(G_T, indices=NPIX[ia], return_predecessors=True)
        L = D[NPIX[ib]]
        if np.isfinite(L) and dijkstra(adjacency(True), indices=ia)[ib] > 1.3 * L:
            pts = simplify(np.r_[NP[ia][None], path_px(PR, NPIX[ia], NPIX[ib])[1:-1], NP[ib][None]], 0.5 / SX)
            edges[(min(ia, ib), max(ia, ib))] = {"len": float(L), "path": pts if ia < ib else pts[::-1], "kind": "ground"}

    # ------------------------------------------------------------ 4. join the parts
    G_X = grid_graph(np.where(Tc, 1.0, np.where(blk, np.inf, 4.0)))
    links = []
    while True:
        ncomp, labels = connected_components(adjacency(False), directed=False)
        if ncomp == 1:
            break
        main_ = np.argmax(np.bincount(labels))
        D, PR, SRC = dijkstra(G_X, indices=NPIX[labels == main_], return_predecessors=True, min_only=True)
        k = min((m for m in range(len(NP)) if labels[m] != main_), key=lambda m: D[NPIX[m]])
        if not np.isfinite(D[NPIX[k]]):
            raise RuntimeError(f"part with node {k} cannot be joined")
        chain, pix = [], NPIX[k]
        while pix != SRC[NPIX[k]]:
            chain.append(pix)
            pix = PR[pix]
        chain = np.array(chain + [pix])
        j = [i for i in np.flatnonzero(labels == main_) if NPIX[i] == SRC[NPIX[k]]][0]
        pts = np.c_[(chain % wc + 0.5) * DS, (chain // wc + 0.5) * DS]
        pts[0], pts[-1] = NP[k], NP[j]
        off = ~Tc.ravel()[chain]
        seg = np.hypot(*np.diff(pts, axis=0).T) * SX
        Lm = seg.sum()
        nseg = max(int(np.ceil(Lm / SIDE)), 1)
        s = np.r_[0, np.cumsum(seg)]
        cuts = [int(np.searchsorted(s, Lm * q / nseg)) for q in range(1, nseg)]
        ids = [k]
        for ci in cuts:
            NP = np.r_[NP, pts[ci][None]]
            NPIX = np.r_[NPIX, chain[ci]]
            origin.append("link")
            src_id.append(None)
            ids.append(len(NP) - 1)
        ids.append(j)
        bounds = [0] + cuts + [len(pts) - 1]
        for (a, b), (i0, i1) in zip(zip(ids[:-1], ids[1:]), zip(bounds[:-1], bounds[1:])):
            sub = pts[i0:i1 + 1]
            edges[(min(a, b), max(a, b))] = {"len": float(np.hypot(*np.diff(sub, axis=0).T).sum() * SX),
                                             "path": simplify(sub if a < b else sub[::-1], 0.5 / SX),
                                             "kind": "link" if off[i0:i1 + 1].any() else "ground"}
        links.append({"from": int(k), "to": int(j), "length_m": round(float(Lm), 1),
                      "off_ground_m": round(float((seg * off[1:]).sum()), 1), "nodes_added": len(cuts)})
    n_reviewed = len(NP)
    print(f"joined {len(links)} parts; {n_reviewed} nodes, {len(edges)} edges (as reviewed)")

    # ------------------------------------------------------------ 5. bends
    final = []  # (a, b, kind, path)
    for (a, b), e in edges.items():
        straight = np.hypot(*(NP[a] - NP[b])) * SX
        path = e["path"]
        if e["len"] > BEND_DETOUR * straight and len(path) > 2:
            ab = path[-1] - path[0]
            dev = np.abs(ab[0] * (path[1:-1, 1] - path[0, 1]) - ab[1] * (path[1:-1, 0] - path[0, 0]))
            m = 1 + int(np.argmax(dev))
            NP = np.r_[NP, path[m][None]]
            origin.append("bend")
            src_id.append(None)
            c = len(NP) - 1
            final += [(a, c, e["kind"], path[:m + 1]), (c, b, e["kind"], path[m:])]
        else:
            final.append((a, b, e["kind"], path))
    print(f"bends: {len(NP) - n_reviewed} nodes added on edges over {BEND_DETOUR} times their straight line")

    # ------------------------------------------------------------ outputs
    LL = px2ll(NP)  # lon, lat
    xy = np.c_[NP[:, 0] * SX, (H - NP[:, 1]) * SX]  # metres from the image's bottom-left corner
    roads = [{"type": "Feature", "properties": {"edge": [int(a), int(b)], "kind": k},
              "geometry": {"type": "LineString", "coordinates": [LL[a].tolist(), LL[b].tolist()]}}
             for a, b, k, _ in final]
    write_geojson(MAP / "roads.geojson", roads)
    write_geojson(HERE / "nodes.geojson", [
        {"type": "Feature", "properties": {"id": i, "origin": o, "supplied_id": s},
         "geometry": {"type": "Point", "coordinates": LL[i].tolist()}} for i, (o, s) in enumerate(zip(origin, src_id))])
    write_geojson(HERE / "edges_paths.geojson", [
        {"type": "Feature", "properties": {"edge": [int(a), int(b)], "kind": k},
         "geometry": {"type": "LineString", "coordinates": px2ll(p).tolist()}} for a, b, k, p in final])
    Image.fromarray((T * 255).astype(np.uint8)).save(HERE / "traversable.png")
    c00, c10, c01 = px2ll(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    (HERE / "traversable.pgw").write_text("\n".join(f"{v:.12f}" for v in (
        c10[0] - c00[0], c10[1] - c00[1], c01[0] - c00[0], c01[1] - c00[1], c00[0], c00[1])) + "\n")
    counts = {o: origin.count(o) for o in ("supplied", "fill", "track", "link", "bend")}
    (HERE / "summary.json").write_text(json.dumps({
        "nodes": len(NP), "edges": len(final), "node_origin": counts, "supplied_dropped": dropped,
        "links": links, "traversable_m2": round(float(T.sum() * SX * SX)), "edge_length_m": {
            "min": round(float(min(np.hypot(*(NP[a] - NP[b])) for a, b, _, _ in final) * SX), 2),
            "max": round(float(max(np.hypot(*(NP[a] - NP[b])) for a, b, _, _ in final) * SX), 2)},
        "frame": "metres from the image's bottom-left corner (waypoints.json's x_east / y_north)",
        "nodes_xy_m": np.round(xy, 2).tolist()}, indent=1))
    render(img, T, red, bars, NP, origin, final, P0, dropped, HERE / "graph.jpg")
    print(f"wrote {MAP / 'roads.geojson'}: {len(NP)} nodes {counts}, {len(final)} edges")


def review_annotations(path: Path, W: int, H: int):
    """The review image (the graph picture, scaled): red areas (drop) and blue bars (connect), in pixels."""
    a = np.asarray(Image.open(path).convert("RGB"), int)
    fx, fy = W / a.shape[1], H / a.shape[0]
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    red = (R > 200) & (G < 50) & (B < 50)
    lab, n = ndi.label(red)
    sz = ndi.sum(red, lab, range(1, n + 1))
    red = ndi.binary_fill_holes(np.isin(lab, 1 + np.flatnonzero(sz > 1500)))
    red = np.asarray(Image.fromarray(red.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    blue = (B > 180) & (G > 120) & (G < 200) & (R < 80)
    lab, n = ndi.label(blue)
    sz = ndi.sum(blue, lab, range(1, n + 1))
    bars = []
    for k in np.flatnonzero(sz > 150):
        ys, xs = np.nonzero(lab == k + 1)
        c = np.c_[xs * fx, ys * fy]
        m = c.mean(0)
        ax = np.linalg.svd(c - m, full_matrices=False)[2][0]
        t = (c - m) @ ax
        bars.append([tuple(m + t.min() * ax), tuple(m + t.max() * ax)])
    return red, bars


def simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L = np.hypot(*ab)
    dd = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L if L > 0 else np.hypot(*(pts - a).T)
    k = int(np.argmax(dd))
    if dd[k] <= tol:
        return np.array([a, b])
    return np.r_[simplify(pts[:k + 1], tol)[:-1], simplify(pts[k:], tol)]


def render(img, T, red, bars, NP, origin, final, P0, dropped, path: Path) -> None:
    out = img * 0.75
    out[T] = out[T] * 0.55 + np.array([255, 105, 180]) * 0.45
    out[red] = out[red] * 0.5 + np.array([255, 0, 0]) * 0.5
    im = Image.fromarray(out.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for a, b, k, _ in final:
        dr.line([tuple(NP[a]), tuple(NP[b])], fill=(255, 150, 0) if k == "link" else (0, 230, 0), width=3)
    for i in dropped:
        x, y = P0[i]
        dr.line([x - 10, y - 10, x + 10, y + 10], fill=(255, 0, 0), width=5)
        dr.line([x - 10, y + 10, x + 10, y - 10], fill=(255, 0, 0), width=5)
    col = {"supplied": (255, 255, 0), "fill": (0, 200, 255), "track": (180, 0, 255), "link": (255, 120, 0),
           "bend": (255, 255, 255)}
    for (x, y), o in zip(NP, origin):
        dr.ellipse([x - 8, y - 8, x + 8, y + 8], fill=col[o], outline=(0, 0, 0), width=2)
    H = im.size[1]
    items = [("supplied waypoint", col["supplied"]), ("fill: traversable ground", col["fill"]),
             ("meadow tracks, review connections", col["track"]), ("joins separate parts", col["link"]),
             ("bend of a winding edge", col["bend"]), ("supplied waypoint dropped", (255, 0, 0))]
    dr.rectangle([10, H - 40 * len(items) - 30, 620, H - 10], fill=(255, 255, 255))
    for k, (t, c) in enumerate(items):
        y = H - 40 * len(items) - 10 + k * 40
        dr.ellipse([25, y, 49, y + 24], fill=c, outline=(0, 0, 0), width=2)
        dr.text((65, y), t, fill=(0, 0, 0), font_size=30)
    im.save(path, quality=88)


if __name__ == "__main__":
    main()
