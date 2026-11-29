"""Priors made outside this code (LMPath with SAM 3, a hand-painted raster, ...), brought onto a map's grid.

``import_prior`` takes a ``.npy`` already on the grid (rows up, as GridSpec arrays are), or an image with a
world file (``.pgw`` / ``.jgw`` / ``.tfw`` / ``.wld``) in the map's local frame (``crs="map"``) or in
longitude and latitude (``crs="EPSG:4326"``). Brightness is the weight (greyscale, or the first band); each
cell gets the mean over its area. The result is ``priors/<name>.npy``: run it with ``prior_model: map,
map_prior: <name>``. The target is still drawn from the OSM labels, so the prior's errors cost what they would.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from marsupial_search.sim.map_dir import map_frame, map_grid, read_map_yaml

Image.MAX_IMAGE_PIXELS = 400_000_000


def _world_file(path: Path) -> Path:
    for ext in (".pgw", ".jgw", ".tfw", ".wld", path.suffix + "w"):
        cand = path.with_suffix(ext)
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{path}: no world file (.pgw/.jgw/.tfw/.wld) beside it")


def import_prior(folder: Path, source: Path, name: str, crs: str = "map", samples: int = 4) -> Path:
    doc = read_map_yaml(folder)
    grid, frame = map_grid(doc), map_frame(doc)
    if source.suffix == ".npy":
        a = np.asarray(np.load(source), dtype=float)
        if a.shape != grid.shape:
            raise ValueError(f"{source}: shape {a.shape}; the map's grid is {grid.shape}")
    else:
        img = np.asarray(Image.open(source).convert("F") if Image.open(source).mode not in ("RGB", "RGBA")
                         else Image.open(source).convert("RGB"), dtype=float)
        if img.ndim == 3:
            img = img[..., 0]
        A, D, B, E, C, F = (float(v) for v in _world_file(source).read_text().split()[:6])
        # sample points inside each cell, in the local frame
        off = (np.arange(samples) + 0.5) / samples
        X, Y = grid.cell_centers()
        acc = np.zeros(grid.shape)
        for dy in off:
            for dx in off:
                x = X + (dx - 0.5) * grid.resolution
                y = Y + (dy - 0.5) * grid.resolution
                if crs == "map":
                    u, v = x, y
                elif crs.upper() == "EPSG:4326":
                    u, v = frame.inverse(x, y)
                else:
                    raise ValueError(f"crs {crs!r}: 'map' or 'EPSG:4326'")
                # world file: u = A*col + B*row + C, v = D*col + E*row + F (pixel centres)
                det = A * E - B * D
                col = (E * (u - C) - B * (v - F)) / det
                row = (-D * (u - C) + A * (v - F)) / det
                ci = np.clip(np.round(col).astype(int), 0, img.shape[1] - 1)
                ri = np.clip(np.round(row).astype(int), 0, img.shape[0] - 1)
                inside = (col > -0.5) & (col < img.shape[1] - 0.5) & (row > -0.5) & (row < img.shape[0] - 0.5)
                acc += np.where(inside, img[ri, ci], 0.0)
        a = acc / samples ** 2
    a = np.clip(a, 0.0, None)
    if not a.sum() > 0:
        raise ValueError(f"{source}: no weight on the map")
    out = folder / "priors" / f"{name}.npy"
    out.parent.mkdir(exist_ok=True)
    np.save(out, a / a.sum())
    return out
