"""Orthoimagery on a map's grid: fetched from a WMS, an ArcGIS image or map service, or XYZ tiles,
cached per request, and resampled into the map's local frame (north up, ``resolution_m`` pixels).

``area.yaml``::

    imagery:
      preset: usgs_naip_plus      # a PRESETS entry (its keys can be overridden below), or give them all:
      type: arcgis                # arcgis (ImageServer/MapServer export) | wms | xyz
      url: https://.../ImageServer
      rgb: "0,1,2"                # arcgis: bandIds | wms: layer name | xyz: (unused)
      nir: "3,0,1"                # optional: colour infrared, near-infrared in the first band (arcgis bandIds / wms layer)
      resolution_m: 0.5
      max_px: 2000                # largest request side
      attribution: ...

No source is the default: commercial basemaps (Google, Esri World Imagery, Mapbox, Bing) restrict
caching and use as model input, so the presets are open data only.

The map folder gets ``imagery.jpg`` (and ``nir.jpg``), each with a world file (``.jgw``) and the
frame's ``.prj``, so a GIS shows them in place under ``roads.geojson`` and ``edits.geojson``.
"""

from __future__ import annotations

import hashlib
import io
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from marsupial_search.sim.geo import LocalFrame

from .osm import USER_AGENT

Image.MAX_IMAGE_PIXELS = 400_000_000

PRESETS = {
    # USGS The National Map: NAIP (1 m, leaf-on) and high-resolution orthoimagery (to 0.15 m in many US cities),
    # 4 bands (R, G, B, NIR). Public domain.
    "usgs_naip_plus": {
        "type": "arcgis", "url": "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer",
        "rgb": "0,1,2", "nir": "3,0,1", "resolution_m": 0.5, "max_px": 2000,
        "attribution": "USGS, USDA: The National Map, NAIP Plus orthoimagery (public domain)",
    },
    # North Rhine-Westphalia (Germany) digital orthophotos, 0.1-0.2 m; RGB and colour infrared. dl-de/zero-2-0.
    "nrw_dop": {
        "type": "wms", "url": "https://www.wms.nrw.de/geobasis/wms_nw_dop", "rgb": "nw_dop_rgb", "nir": "nw_dop_cir",
        "resolution_m": 0.5, "max_px": 2000,
        "attribution": "Geobasis NRW, Datenlizenz Deutschland - Zero - 2.0",
    },
}


def imagery_config(spec: Optional[dict]) -> Optional[dict]:
    if not spec:
        return None
    spec = dict(spec)
    preset = spec.pop("preset", None)
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"imagery preset {preset!r}; known: {sorted(PRESETS)}")
    cfg = {"resolution_m": 0.5, "max_px": 2000, "nir": None, "attribution": "", **(PRESETS.get(preset) or {}), **spec}
    if cfg.get("type") not in ("arcgis", "wms", "xyz") or not cfg.get("url"):
        raise ValueError(f"imagery: give a preset, or type (arcgis | wms | xyz) and url; got {cfg}")
    return cfg


def _get(url: str, cache: Path, tries: int = 4, backoff_s: float = 5.0, timeout_s: int = 120) -> Image.Image:
    """An image from ``url``, cached under ``cache`` by the URL's hash."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".img")
    if path.exists():
        return Image.open(path).convert("RGB")
    wait, last = backoff_s, None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw))
            img.load()
            path.write_bytes(raw)
            return img.convert("RGB")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            if attempt + 1 < tries:
                time.sleep(wait)
                wait *= 2
    raise RuntimeError(f"imagery request failed after {tries} tries: {last}\n  {url}")


def _lonlat_box(frame: LocalFrame, size: tuple[float, float], pad_m: float = 20.0):
    """(west, south, east, north) round the map's outline (sampled along each side), padded."""
    W, H = size
    t = np.linspace(0, 1, 9)
    xs = np.r_[t * (W + 2 * pad_m), np.full(9, W + 2 * pad_m), t * (W + 2 * pad_m), np.zeros(9)] - pad_m
    ys = np.r_[np.zeros(9), t * (H + 2 * pad_m), np.full(9, H + 2 * pad_m), t * (H + 2 * pad_m)] - pad_m
    lon, lat = frame.inverse(xs, ys)
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


def _mosaic_lonlat(cfg: dict, layer: str, box, res_m: float, cache: Path) -> tuple[np.ndarray, tuple]:
    """A lon/lat-aligned mosaic over ``box`` (west, south, east, north) at about ``res_m``; returns the
    array (rows top-down) and its bounds."""
    w, s, e, n = box
    lat_c = math.radians((s + n) / 2)
    m_per_deg_lat = 111_132.954 - 559.822 * math.cos(2 * lat_c)
    m_per_deg_lon = 111_412.84 * math.cos(lat_c)
    if cfg["type"] == "arcgis":
        # An ArcGIS export keeps its pixels square in the request's units (here degrees): given a box and a
        # size whose pixels are not, it grows the box round its centre to fit and says so only with f=json, so
        # an image with square metre pixels comes back squashed north-south. Ask for square degree pixels (the
        # latitude's metres; finer in longitude) over a box grown to whole pixels.
        d = res_m / m_per_deg_lat
        nx, ny = int(math.ceil((e - w) / d)), int(math.ceil((n - s) / d))
        e, s = w + nx * d, n - ny * d
    else:  # WMS 1.1.1 stretches the image to the box
        nx = int(math.ceil((e - w) * m_per_deg_lon / res_m))
        ny = int(math.ceil((n - s) * m_per_deg_lat / res_m))
    dlon, dlat = (e - w) / nx, (n - s) / ny
    out = np.zeros((ny, nx, 3), dtype=np.uint8)
    step = int(cfg["max_px"])
    for r0 in range(0, ny, step):
        for c0 in range(0, nx, step):
            h, wd = min(step, ny - r0), min(step, nx - c0)
            tw, te = w + c0 * dlon, w + (c0 + wd) * dlon
            tn, ts = n - r0 * dlat, n - (r0 + h) * dlat
            if cfg["type"] == "arcgis":
                q = {"bbox": f"{tw:.8f},{ts:.8f},{te:.8f},{tn:.8f}", "bboxSR": 4326, "imageSR": 4326,
                     "size": f"{wd},{h}", "format": "jpg", "f": "image"}
                if "ImageServer" in cfg["url"]:
                    q["bandIds"] = layer
                    url = cfg["url"].rstrip("/") + "/exportImage?" + urllib.parse.urlencode(q)
                else:
                    q.update(dpi=96, transparent="false")
                    url = cfg["url"].rstrip("/") + "/export?" + urllib.parse.urlencode(q)
            else:  # WMS 1.1.1: lon,lat axis order
                q = {"SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap", "LAYERS": layer, "STYLES": "",
                     "SRS": "EPSG:4326", "BBOX": f"{tw:.8f},{ts:.8f},{te:.8f},{tn:.8f}", "WIDTH": wd, "HEIGHT": h,
                     "FORMAT": cfg.get("format", "image/jpeg")}
                url = cfg["url"] + ("&" if "?" in cfg["url"] else "?") + urllib.parse.urlencode(q)
            tile = _get(url, cache)
            if tile.size != (wd, h):
                tile = tile.resize((wd, h), Image.BILINEAR)
            out[r0:r0 + h, c0:c0 + wd] = np.asarray(tile)
    return out, (w, s, e, n)


def _mosaic_xyz(cfg: dict, box, res_m: float, cache: Path) -> tuple[np.ndarray, int, int, int]:
    """Web Mercator tiles over ``box``: the mosaic, its zoom and its top-left global pixel."""
    w, s, e, n = box
    lat_c = math.radians((s + n) / 2)
    z = int(cfg.get("zoom") or min(22, math.ceil(math.log2(156543.034 * math.cos(lat_c) / res_m))))

    def px(lon, lat):
        k = 256 * 2 ** z
        return (lon + 180) / 360 * k, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * k

    x0, y0 = px(w, n)
    x1, y1 = px(e, s)
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    out = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = cfg["url"].format(z=z, x=tx, y=ty, s="abc"[(tx + ty) % 3])
            tile = _get(url, cache)
            if tile.size != (256, 256):
                tile = tile.resize((256, 256), Image.BILINEAR)
            out[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = np.asarray(tile)
    return out, z, tx0 * 256, ty0 * 256


def _bilinear(src: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    H, W = src.shape[:2]
    r = np.clip(r, 0, H - 1.001)
    c = np.clip(c, 0, W - 1.001)
    r0, c0 = r.astype(int), c.astype(int)
    fr, fc = (r - r0)[..., None], (c - c0)[..., None]
    a, b = src[r0, c0].astype(np.float32), src[r0, c0 + 1].astype(np.float32)
    cc, d = src[r0 + 1, c0].astype(np.float32), src[r0 + 1, c0 + 1].astype(np.float32)
    return ((a * (1 - fc) + b * fc) * (1 - fr) + (cc * (1 - fc) + d * fc) * fr).round().astype(np.uint8)


def fetch_imagery(cfg: dict, frame: LocalFrame, size: tuple[float, float], cache: Path,
                  layer_key: str = "rgb") -> np.ndarray:
    """The image over the map in its local frame: (rows top-down, cols, 3) uint8 at ``cfg['resolution_m']``."""
    res = float(cfg["resolution_m"])
    box = _lonlat_box(frame, size)
    if cfg["type"] == "xyz":
        src, z, gx0, gy0 = _mosaic_xyz(cfg, box, res, cache)
    else:
        src, (w, s, e, n) = _mosaic_lonlat(cfg, cfg[layer_key], box, res, cache)
    W, H = size
    nx, ny = int(round(W / res)), int(round(H / res))
    out = np.zeros((ny, nx, 3), dtype=np.uint8)
    xs = (np.arange(nx) + 0.5) * res
    for i0 in range(0, ny, 256):
        rows = np.arange(i0, min(i0 + 256, ny))
        X, Y = np.meshgrid(xs, H - (rows + 0.5) * res)
        lon, lat = frame.inverse(X, Y)
        if cfg["type"] == "xyz":
            k = 256 * 2 ** z
            c = (lon + 180) / 360 * k - gx0 - 0.5
            r = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * k - gy0 - 0.5
        else:
            c = (lon - w) / (e - w) * src.shape[1] - 0.5
            r = (n - lat) / (n - s) * src.shape[0] - 0.5
        out[rows] = _bilinear(src, r, c)
    return out


def save_georeferenced(folder: Path, name: str, img: np.ndarray, res: float, size: tuple[float, float],
                       frame: LocalFrame, quality: int = 88) -> Path:
    path = folder / f"{name}.jpg"
    Image.fromarray(img).save(path, quality=quality)
    (folder / f"{name}.jgw").write_text(f"{res}\n0\n0\n{-res}\n{res / 2}\n{size[1] - res / 2}\n")
    (folder / f"{name}.prj").write_text(frame.wkt())
    return path


def load_imagery(folder: Path, name: str = "imagery") -> Optional[tuple[np.ndarray, float]]:
    """A map folder's image (rows top-down) and its resolution, or None."""
    path = folder / f"{name}.jpg"
    if not path.exists():
        return None
    res = float((folder / f"{name}.jgw").read_text().split()[0])
    return np.asarray(Image.open(path).convert("RGB")), res


def crop(img: np.ndarray, res: float, size: tuple[float, float], xy, side_m: float) -> np.ndarray:
    """A square of ``side_m`` centred on local ``xy`` (padded with black past the map's edge)."""
    H = size[1]
    half = int(round(side_m / res / 2))
    c, r = int(round(xy[0] / res)), int(round((H - xy[1]) / res))
    out = np.zeros((2 * half, 2 * half, 3), dtype=np.uint8)
    r0, r1, c0, c1 = r - half, r + half, c - half, c + half
    sr0, sr1, sc0, sc1 = max(r0, 0), min(r1, img.shape[0]), max(c0, 0), min(c1, img.shape[1])
    if sr1 > sr0 and sc1 > sc0:
        out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = img[sr0:sr1, sc0:sc1]
    return out
