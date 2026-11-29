"""Build a map folder (``sim/map_dir.py``) from OpenStreetMap, as ``area.yaml`` asks.

``area.yaml`` (every key but the place optional)::

    name: my_area
    center: [47.99, 7.88]         # latitude, longitude ... (or bbox: [west, south, east, north])
    size_m: [2000, 2000]          # ... and the map's width and height (with center)
    cell_m: 25
    ugv_highways: [...]           # highway=* values the UGV drives (DEFAULT_UGV_HIGHWAYS)
    no_access: [no, private]      # access / vehicle / motor_vehicle values that rule a road out
    tunnels: false                # true: keep roads in tunnels (the UGV sees nothing from one)
    urban: {building_fraction: 0.12, smoothing_m: 50, min_cells: 4, landuse: [residential, ...]}
    canopy: {natural=wood: 0.8, landuse=forest: 0.8, ...}   # tree cover per OSM tag (CANOPY)
    buildings: {level_m: 3.0, default_levels: 2, street_width_m: 12}
    labels: {parking: [amenity=parking], ...}               # label masks for prior_labels (LABEL_TAGS)
    label_fraction: 0.3           # share of a cell a label must cover
    water: [natural=water, waterway=riverbank, landuse=reservoir, landuse=basin]
    water_fraction: 0.5           # share of a cell water must cover for the target never to be there
    overpass_url: https://overpass-api.de/api/interpreter
    imagery: {preset: usgs_naip_plus}   # orthoimagery (imagery.py): imagery.jpg / nir.jpg in the folder
    canopy_source: osm            # osm | imagery | max: where the tree cover comes from (canopy.py)
    landing: {radius_m: 8, max_obstructed: 0.05, in_towns: false}   # with imagery: rendezvous points (below)

How each layer is made, per cell (25 m by default), from polygons drawn at a tenth of a cell:

* ``terrain_base``: urban where buildings cover ``building_fraction`` of the ground round it
  (Gaussian, ``smoothing_m``), or half that inside built-up landuse; towns under ``min_cells``
  are dropped. Everything else is vegetation; the road cells come from the road graph on load.
* ``canopy``: the share of the cell under each tree tag times its density, summed, at most 1.
* ``canyon``: the mean building height round the cell (Gaussian, ``smoothing_m``) over
  ``street_width_m``, clipped to [0.25, 4].
* ``no_target``: water over ``water_fraction`` of the cell.
* ``label_<name>``: the label's tags cover ``label_fraction`` of the cell.

With imagery, ``obstruction.png`` (1 m; with a world file) marks tree crowns (``canopy.tree_mask``) and
OSM building footprints. On load it replaces the generator's cell rule for rendezvous points (no cell
within 25 m over 10 % tree cover, which suits its smooth synthetic canopy but rules out nearly every real
street with trees along it): a road node is one when at most ``landing.max_obstructed`` of the ground
within ``landing.radius_m`` is obstructed. Edits still win.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, label as label_components

from marsupial_search.core import Terrain
from marsupial_search.sim.geo import LocalFrame
from marsupial_search.sim.map_dir import MAP_FORMAT, file_sha256, write_geojson

from . import osm
from .canopy import canopy_from_imagery, tree_mask
from .imagery import fetch_imagery, imagery_config, save_georeferenced

DEFAULT_UGV_HIGHWAYS = (
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service", "road", "track",
)
BUILT_UP = ("residential", "commercial", "industrial", "retail", "garages", "construction")
CANOPY = {
    "natural=wood": 0.8, "landuse=forest": 0.8, "natural=scrub": 0.4, "landuse=orchard": 0.4,
    "natural=heath": 0.1, "landuse=vineyard": 0.2, "leisure=park": 0.25, "leisure=garden": 0.2,
    "landuse=cemetery": 0.2, "landuse=allotments": 0.2,
}
LABEL_TAGS = {
    "parking": ("amenity=parking",),
    "building": ("building=*",),
    "park": ("leisure=park", "leisure=garden", "landuse=recreation_ground", "landuse=village_green"),
    "farmland": ("landuse=farmland", "landuse=meadow", "landuse=grass", "landuse=farmyard", "landuse=orchard",
                 "landuse=vineyard"),
    "forest": ("natural=wood", "landuse=forest"),
}
OBSTRUCTION_M = 1.0  # obstruction.png's pixel size
WATER = ("natural=water", "waterway=riverbank", "landuse=reservoir", "landuse=basin", "water=*")


@dataclasses.dataclass
class AreaConfig:
    name: str
    center: Optional[tuple[float, float]] = None  # (lat, lon)
    size_m: Optional[tuple[float, float]] = None  # (width, height)
    bbox: Optional[tuple[float, float, float, float]] = None  # (west, south, east, north)
    cell_m: float = 25.0
    ugv_highways: tuple[str, ...] = DEFAULT_UGV_HIGHWAYS
    no_access: tuple[str, ...] = ("no", "private")
    tunnels: bool = False  # keep roads in tunnels (they would join nothing above them, and see nothing)
    urban: dict = dataclasses.field(default_factory=lambda: {
        "building_fraction": 0.12, "smoothing_m": 50.0, "min_cells": 4, "landuse": list(BUILT_UP)})
    canopy: dict = dataclasses.field(default_factory=lambda: dict(CANOPY))
    buildings: dict = dataclasses.field(default_factory=lambda: {
        "level_m": 3.0, "default_levels": 2.0, "street_width_m": 12.0})
    labels: dict = dataclasses.field(default_factory=lambda: {k: list(v) for k, v in LABEL_TAGS.items()})
    label_fraction: float = 0.3
    water: tuple[str, ...] = WATER
    water_fraction: float = 0.5
    road_options: dict = dataclasses.field(default_factory=dict)  # map_dir.RoadOptions overrides
    overpass_url: str = osm.OVERPASS_URL
    imagery: Optional[dict] = None  # imagery.imagery_config: a preset name and/or its keys
    canopy_source: str = "osm"  # osm | imagery | max
    # with imagery: a road node is a rendezvous point when tree crowns and buildings cover at most max_obstructed
    # of the ground within radius_m of it (obstruction.png, 1 m); in_towns: false keeps them out of towns
    landing: dict = dataclasses.field(default_factory=lambda: {"radius_m": 8.0, "max_obstructed": 0.05,
                                                               "in_towns": False})

    @classmethod
    def from_dict(cls, doc: dict) -> "AreaConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(doc) - names
        if unknown:
            raise ValueError(f"area.yaml: unknown keys {sorted(unknown)}; valid: {sorted(names)}")
        base = cls(name=doc["name"])
        out = {}
        for k, v in doc.items():
            cur = getattr(base, k)
            out[k] = {**cur, **v} if isinstance(cur, dict) and isinstance(v, dict) else \
                tuple(v) if isinstance(v, list) else v
        cfg = cls(**out)
        if cfg.canopy_source not in ("osm", "imagery", "max"):
            raise ValueError(f"area.yaml: canopy_source {cfg.canopy_source!r}; choose osm, imagery or max")
        if cfg.canopy_source != "osm" and not cfg.imagery:
            raise ValueError("area.yaml: canopy_source from imagery needs an imagery section")
        if (cfg.center is None or cfg.size_m is None) and cfg.bbox is None:
            raise ValueError("area.yaml: give center and size_m, or bbox")
        return cfg

    def frame(self) -> tuple[LocalFrame, tuple[float, float]]:
        """The local frame, and the map's (width, height) rounded up to whole cells."""
        if self.bbox is not None:
            w, s, e, n = self.bbox
            lat, lon = (s + n) / 2, (w + e) / 2
            probe = LocalFrame(lat, lon)
            xs, ys = probe.forward(np.array([w, e, e, w]), np.array([s, s, n, n]))
            size = (float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        else:
            (lat, lon), size = self.center, tuple(float(v) for v in self.size_m)
        size = tuple(float(np.ceil(v / self.cell_m) * self.cell_m) for v in size)
        return LocalFrame.around(lat, lon, size), size


def _match(tags: dict, spec: str) -> bool:
    k, _, v = spec.partition("=")
    return k in tags and (v in ("", "*") or tags[k] == v)


class _Raster:
    """Polygons in the local frame drawn at ``ss`` pixels per cell, read back as per-cell shares."""

    def __init__(self, shape: tuple[int, int], cell_m: float, ss: int):
        self.rows, self.cols, self.ss = shape[0], shape[1], ss
        self.px = cell_m / ss
        self.H = self.rows * cell_m

    def _xy(self, ring: np.ndarray) -> list[tuple[float, float]]:
        return [(x / self.px, (self.H - y) / self.px) for x, y in ring]

    def new(self, mode: str = "L") -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new(mode, (self.cols * self.ss, self.rows * self.ss), 0)
        return img, ImageDraw.Draw(img)

    def draw(self, draw: ImageDraw.ImageDraw, polygons: list[list[np.ndarray]], value) -> None:
        for rings in polygons:
            if len(rings[0]) >= 3:
                draw.polygon(self._xy(rings[0]), fill=value)
                for hole in rings[1:]:
                    if len(hole) >= 3:
                        draw.polygon(self._xy(hole), fill=0)

    def cells(self, img: Image.Image, scale: float = 1.0) -> np.ndarray:
        """Per cell, the mean pixel value (rows up, as GridSpec arrays are)."""
        a = np.asarray(img, dtype=np.float64)[::-1] * scale
        return a.reshape(self.rows, self.ss, self.cols, self.ss).mean(axis=(1, 3))

    def share(self, polygons: list[list[np.ndarray]]) -> np.ndarray:
        img, d = self.new()
        self.draw(d, polygons, 1)
        return self.cells(img)


def _road_ok(tags: dict, area: AreaConfig) -> bool:
    if tags.get("highway") not in area.ugv_highways or tags.get("area") == "yes":
        return False
    if not area.tunnels and tags.get("tunnel") not in (None, "no"):
        return False
    return not any(tags.get(k) in area.no_access for k in ("access", "vehicle", "motor_vehicle"))


def build_layers(data: osm.OsmData, area: AreaConfig, frame: LocalFrame, size: tuple[float, float]) -> dict:
    """The per-cell layers (``layers.npz``) from OSM areas."""
    cell = area.cell_m
    shape = (int(round(size[1] / cell)), int(round(size[0] / cell)))
    ras = _Raster(shape, cell, ss=max(1, int(round(cell / 2.5))))
    local = [(a, [[frame.forward_xy(r) for r in poly] for poly in a.polygons]) for a in data.areas]

    def polys(*specs: str) -> list[list[np.ndarray]]:
        return [p for a, ps in local if any(_match(a.tags, s) for s in specs) for p in ps]

    # buildings: footprint share and mean height
    b = area.buildings
    img_cov, d_cov = ras.new("L")
    img_h, d_h = ras.new("I")
    for a, ps in local:
        if "building" in a.tags:
            h = osm.building_height(a.tags, b["level_m"], b["default_levels"])
            ras.draw(d_cov, ps, 1)
            ras.draw(d_h, ps, int(round(h * 10)))
    cover = ras.cells(img_cov)
    height_sum = ras.cells(img_h, 0.1)  # metres x share
    u = area.urban
    sigma = u["smoothing_m"] / cell
    dense = gaussian_filter(cover, sigma) if sigma > 0 else cover
    built = ras.share(polys(*[f"landuse={v}" for v in u["landuse"]]))
    urban = (dense >= u["building_fraction"]) | ((built >= 0.5) & (dense >= u["building_fraction"] / 2))
    lab, n = label_components(urban)
    if n:
        small = np.bincount(lab.ravel())[1:] < u["min_cells"]
        urban &= ~np.isin(lab, 1 + np.flatnonzero(small))
    terrain = np.where(urban, int(Terrain.URBAN), int(Terrain.VEGETATION)).astype(np.int8)

    mean_h = gaussian_filter(height_sum, sigma) / np.maximum(gaussian_filter(cover, sigma), 1e-9)
    mean_h = np.where(gaussian_filter(cover, sigma) > 1e-6, mean_h, b["default_levels"] * b["level_m"])
    canyon = np.where(urban, np.clip(mean_h / b["street_width_m"], 0.25, 4.0), 0.0)

    canopy = np.zeros(shape)
    for spec, density in area.canopy.items():
        p = polys(spec)
        if p:
            canopy += density * ras.share(p)
    canopy = np.clip(canopy, 0.0, 1.0)

    water = ras.share(polys(*area.water)) if polys(*area.water) else np.zeros(shape)
    layers = {"terrain_base": terrain, "canopy": canopy.astype(np.float32), "canyon": canyon.astype(np.float32),
              "no_target": water >= area.water_fraction, "building_cover": cover.astype(np.float32)}
    for name, specs in area.labels.items():
        p = polys(*specs)
        layers[f"label_{name}"] = (ras.share(p) >= area.label_fraction) if p else np.zeros(shape, dtype=bool)
    return layers


def building_mask(data: osm.OsmData, frame: LocalFrame, size: tuple[float, float], res: float) -> np.ndarray:
    """OSM building footprints at ``res`` (rows top-down, as images are)."""
    rows, cols = int(round(size[1] / res)), int(round(size[0] / res))
    ras = _Raster((rows, cols), res, 1)
    img, d = ras.new("L")
    for a in data.areas:
        if "building" in a.tags:
            ras.draw(d, [[frame.forward_xy(r) for r in poly] for poly in a.polygons], 255)
    return np.asarray(img) > 0


def _road_features(data: osm.OsmData, area: AreaConfig) -> list[dict]:
    feats = []
    for w in data.ways:
        if _road_ok(w.tags, area):
            props = {"osm_id": w.osm_id, "highway": w.tags["highway"]}
            for k in ("name", "surface", "tracktype", "bridge", "tunnel"):
                if k in w.tags:
                    props[k] = w.tags[k]
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "LineString", "coordinates": np.round(w.coords, 7).tolist()}})
    return feats


def _terrain_preview(folder: Path, layers: dict, frame: LocalFrame, cell: float) -> None:
    """A georeferenced terrain picture (PNG + world file + .prj) to check the map against imagery in a GIS."""
    colors = {int(Terrain.ROAD): (181, 174, 160), int(Terrain.VEGETATION): (156, 194, 138),
              int(Terrain.URBAN): (163, 169, 184)}
    t = layers["terrain_base"][::-1]
    rgb = np.zeros(t.shape + (3,), dtype=np.uint8)
    for k, c in colors.items():
        rgb[t == k] = c
    canopy = layers["canopy"][::-1]
    rgb = (rgb * (1 - 0.5 * canopy[..., None]) + np.array([20, 90, 30]) * 0.5 * canopy[..., None]).astype(np.uint8)
    rgb[layers["no_target"][::-1]] = (110, 160, 220)
    Image.fromarray(rgb).save(folder / "terrain_preview.png")
    rows = t.shape[0]
    (folder / "terrain_preview.pgw").write_text(f"{cell}\n0\n0\n{-cell}\n{cell / 2}\n{rows * cell - cell / 2}\n")
    (folder / "terrain_preview.prj").write_text(frame.wkt())


def build_map(area_path: Path, refetch: bool = False, force: bool = False,
              osm_doc: Optional[dict] = None, log=None) -> Path:
    """Write the map folder next to ``area_path`` (its directory). ``osm_doc``: use this Overpass JSON
    instead of the cache or a download (tests). Refuses to overwrite a ``roads.geojson`` edited since
    the last build unless ``force``. ``log``: called with a line per step (progress)."""
    log = log or (lambda _msg: None)
    folder = area_path.parent
    with open(area_path) as f:
        area = AreaConfig.from_dict(yaml.safe_load(f))
    frame, size = area.frame()
    corners = frame.inverse_xy(np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]))
    bbox = (corners[:, 1].min(), corners[:, 0].min(), corners[:, 1].max(), corners[:, 0].max())  # S, W, N, E

    roads_path, map_path = folder / "roads.geojson", folder / "map.yaml"
    if roads_path.exists() and map_path.exists() and not force:
        with open(map_path) as f:
            old = yaml.safe_load(f) or {}
        if old.get("roads_sha256") and file_sha256(roads_path) != old["roads_sha256"]:
            raise RuntimeError(f"{roads_path} was edited since it was built; put road changes in edits.geojson, "
                               "or pass --force to overwrite it")

    raw = folder / "raw" / "osm.json"
    query = osm.overpass_query(bbox)
    if osm_doc is None:
        if raw.exists() and not refetch:
            log(f"OSM: the cached download ({raw})")
            osm_doc = json.loads(raw.read_text())
        else:
            log(f"OSM: downloading {size[0]:.0f} m x {size[1]:.0f} m from the Overpass API (can take minutes)")
            osm_doc = osm.fetch(query, raw, area.overpass_url, log=log)
    data = osm.parse(osm_doc)
    log(f"OSM: {len(data.ways)} ways, {len(data.areas)} areas; building the layers")

    layers = build_layers(data, area, frame, size)
    icfg = imagery_config(area.imagery)
    imagery_doc = None
    if icfg is not None:
        cache = folder / "raw" / "imagery"
        res = float(icfg["resolution_m"])
        log(f"imagery: fetching {icfg['url']} at {res:g} m (cached in {cache})")
        rgb = fetch_imagery(icfg, frame, size, cache)
        save_georeferenced(folder, "imagery", rgb, res, size, frame)
        nir = None
        if icfg.get("nir"):
            log("imagery: fetching the near-infrared band")
            nir = fetch_imagery(icfg, frame, size, cache, layer_key="nir")
            save_georeferenced(folder, "nir", nir, res, size, frame)
        layers["canopy_osm"] = layers["canopy"]
        layers["canopy_imagery"] = canopy_from_imagery(rgb, nir, res, area.cell_m).astype(np.float32)
        if area.canopy_source == "imagery":
            layers["canopy"] = layers["canopy_imagery"]
        elif area.canopy_source == "max":
            layers["canopy"] = np.maximum(layers["canopy_osm"], layers["canopy_imagery"])
        log("imagery: tree cover and the obstruction raster")
        trees = tree_mask(rgb, nir, res)
        k = max(1, int(round(OBSTRUCTION_M / res)))
        r_, c_ = trees.shape[0] // k, trees.shape[1] // k
        trees = trees[:r_ * k, :c_ * k].reshape(r_, k, c_, k).mean(axis=(1, 3)) > 0.25
        blocked = trees | building_mask(data, frame, size, OBSTRUCTION_M)[:r_, :c_]
        Image.fromarray((blocked * 255).astype(np.uint8)).save(folder / "obstruction.png")
        (folder / "obstruction.pgw").write_text(
            f"{OBSTRUCTION_M}\n0\n0\n{-OBSTRUCTION_M}\n{OBSTRUCTION_M / 2}\n{size[1] - OBSTRUCTION_M / 2}\n")
        (folder / "obstruction.prj").write_text(frame.wkt())
        imagery_doc = {"source": icfg["url"], "resolution_m": res, "nir": bool(icfg.get("nir")),
                       "obstruction_m": OBSTRUCTION_M, "landing": dict(area.landing),
                       "attribution": icfg.get("attribution", ""), "canopy_source": area.canopy_source}
    np.savez_compressed(folder / "layers.npz", **layers)
    roads = _road_features(data, area)
    if not roads:
        raise ValueError(f"{area.name}: OSM has no road the UGV can drive in this area")
    sha = write_geojson(roads_path, roads)
    edits = folder / "edits.geojson"
    if not edits.exists():
        write_geojson(edits, [])
    (folder / "map.prj").write_text(frame.wkt())
    _terrain_preview(folder, layers, frame, area.cell_m)

    rows, cols = layers["terrain_base"].shape
    doc = {
        "format": MAP_FORMAT,
        "name": area.name,
        "projection": frame.to_dict(),
        "proj4": frame.proj4(),
        "cell_m": float(area.cell_m),
        "shape": [int(rows), int(cols)],
        "size_m": [float(size[0]), float(size[1])],
        "bbox_lonlat": [float(bbox[1]), float(bbox[0]), float(bbox[3]), float(bbox[2])],
        "road_options": dict(area.road_options),
        "roads_sha256": sha,
        "built": {
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "osm_timestamp": data.timestamp,
            "overpass_url": area.overpass_url,
            "attribution": "Map data (c) OpenStreetMap contributors, ODbL 1.0 (openstreetmap.org/copyright)",
            "road_lines": len(roads),
            "osm_areas": len(data.areas),
        },
    }
    if imagery_doc is not None:
        doc["imagery"] = imagery_doc
    with open(map_path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    return folder
