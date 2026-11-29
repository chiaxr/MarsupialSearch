"""Tree cover per cell from orthoimagery (``canopy_source: imagery`` or ``max`` in ``area.yaml``).

A pixel is vegetation when its vegetation index clears a threshold: NDVI from the near-infrared
band where the source has one (``nir.jpg``, colour infrared: NIR, red, green), else the excess
green of the RGB image. Of vegetation, trees are told from grass and fields by texture: crowns and
their shadows make the brightness vary over a few metres, a lawn or a field does not. A cell's
tree cover is the share of its pixels that are trees.

A heuristic, tuned on NAIP over Philadelphia (maps/philly_wissahickon: OSM forest cells 0.73, OSM parks and
fields 0.39, many of them wooded): texture tells crowns from lawns only so far. Shadows of buildings, dark water and
leaf-off imagery fool it. ``report.md`` compares it with the OSM tree tags.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter

NDVI_MIN = 0.2  # NDVI over this is vegetation (8-bit JPEG NAIP: median 0.3, trees 0.3-0.6, roofs and roads < 0.05)
EXG_MIN = 0.05  # without NIR: excess green (2g - r - b) / (r + g + b) over this
TEXTURE_M = 3.0  # window for the texture (metres)
TEXTURE_MIN = 9.0  # brightness std (0-255) over the window above which vegetation is trees


def vegetation_index(rgb: np.ndarray, nir: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
    """Per pixel, the index and its vegetation threshold."""
    f = rgb.astype(np.float32)
    if nir is not None:
        n, r = nir[..., 0].astype(np.float32), f[..., 0]
        return (n - r) / np.maximum(n + r, 1.0), NDVI_MIN
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (2 * g - r - b) / np.maximum(r + g + b, 1.0), EXG_MIN


def tree_mask(rgb: np.ndarray, nir: Optional[np.ndarray], res: float) -> np.ndarray:
    idx, t = vegetation_index(rgb, nir)
    veg = idx > t
    gray = rgb.astype(np.float32).mean(axis=2)
    w = max(3, int(round(TEXTURE_M / res)) | 1)
    m = uniform_filter(gray, w)
    std = np.sqrt(np.maximum(uniform_filter(gray * gray, w) - m * m, 0.0))
    # a crown's shadow is dark and textured, and next to vegetation: count it when vegetation is round it
    near_veg = uniform_filter(veg.astype(np.float32), w) > 0.5
    return (veg | (near_veg & (gray < 70))) & (std > TEXTURE_MIN)


def canopy_from_imagery(rgb: np.ndarray, nir: Optional[np.ndarray], res: float, cell_m: float) -> np.ndarray:
    """Per cell (rows up, as GridSpec arrays are), the share of tree pixels."""
    trees = tree_mask(rgb, nir, res)
    k = int(round(cell_m / res))
    rows, cols = trees.shape[0] // k, trees.shape[1] // k
    share = trees[:rows * k, :cols * k].reshape(rows, k, cols, k).mean(axis=(1, 3))
    return share[::-1].copy()
