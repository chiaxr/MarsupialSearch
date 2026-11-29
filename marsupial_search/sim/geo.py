"""A real map's local metric frame: a transverse Mercator projection on the WGS84 ellipsoid.

A map folder (``map_dir.py``) keeps its rasters on a grid whose lower-left corner is (0, 0)
in this frame, as every scenario's ``GridSpec`` is, and its road lines and edits in longitude
and latitude (GeoJSON), so a GIS editor such as QGIS shows them over any imagery. The frame is
centred on the map (scale 1 there), so over a few kilometres distances in it are true to a few
parts per million. ``LocalFrame.wkt`` / ``proj4`` describe it for a GIS.

Numpy only (Krüger's series to fourth order: sub-millimetre within a few hundred km of the
central meridian).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563

_n = WGS84_F / (2.0 - WGS84_F)
_A = WGS84_A / (1.0 + _n) * (1.0 + _n**2 / 4.0 + _n**4 / 64.0)
_ALPHA = (
    _n / 2 - 2 * _n**2 / 3 + 5 * _n**3 / 16 + 41 * _n**4 / 180,
    13 * _n**2 / 48 - 3 * _n**3 / 5 + 557 * _n**4 / 1440,
    61 * _n**3 / 240 - 103 * _n**4 / 140,
    49561 * _n**4 / 161280,
)
_BETA = (
    _n / 2 - 2 * _n**2 / 3 + 37 * _n**3 / 96 - _n**4 / 360,
    _n**2 / 48 + _n**3 / 15 - 437 * _n**4 / 1440,
    17 * _n**3 / 480 - 37 * _n**4 / 840,
    4397 * _n**4 / 161280,
)
_DELTA = (
    2 * _n - 2 * _n**2 / 3 - 2 * _n**3 + 116 * _n**4 / 45,
    7 * _n**2 / 3 - 8 * _n**3 / 5 - 227 * _n**4 / 45,
    56 * _n**3 / 15 - 136 * _n**4 / 35,
    4279 * _n**4 / 630,
)
_K = 2.0 * np.sqrt(_n) / (1.0 + _n)


def _xi_eta(lon: np.ndarray, lat: np.ndarray, lon_0: float) -> tuple[np.ndarray, np.ndarray]:
    phi, dlam = np.radians(lat), np.radians(lon - lon_0)
    s = np.sin(phi)
    t = np.sinh(np.arctanh(s) - _K * np.arctanh(_K * s))
    xi_p = np.arctan2(t, np.cos(dlam))
    eta_p = np.arctanh(np.sin(dlam) / np.sqrt(1.0 + t * t))
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a in enumerate(_ALPHA, start=1):
        xi = xi + a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta = eta + a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    return xi, eta


@dataclass(frozen=True)
class LocalFrame:
    """Transverse Mercator: ``(lon, lat)`` in degrees <-> ``(x, y)`` in metres."""

    lat_0: float
    lon_0: float
    false_easting: float = 0.0
    false_northing: float = 0.0
    scale: float = 1.0

    @classmethod
    def around(cls, lat: float, lon: float, size_m: tuple[float, float]) -> "LocalFrame":
        """A frame centred on (lat, lon) whose map of ``size_m`` (width, height) spans (0, 0) to ``size_m``."""
        return cls(lat_0=float(lat), lon_0=float(lon), false_easting=size_m[0] / 2.0, false_northing=size_m[1] / 2.0)

    def forward(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        xi, eta = _xi_eta(lon, lat, self.lon_0)
        xi0, _ = _xi_eta(np.asarray(self.lon_0), np.asarray(self.lat_0), self.lon_0)
        k = self.scale * _A
        return self.false_easting + k * eta, self.false_northing + k * (xi - xi0)

    def inverse(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        xi0, _ = _xi_eta(np.asarray(self.lon_0), np.asarray(self.lat_0), self.lon_0)
        k = self.scale * _A
        xi = (y - self.false_northing) / k + xi0
        eta = (x - self.false_easting) / k
        xi_p, eta_p = xi.copy(), eta.copy()
        for j, b in enumerate(_BETA, start=1):
            xi_p = xi_p - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
            eta_p = eta_p - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
        phi = chi.copy()
        for j, d in enumerate(_DELTA, start=1):
            phi = phi + d * np.sin(2 * j * chi)
        lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))
        return self.lon_0 + np.degrees(lam), np.degrees(phi)

    def forward_xy(self, lonlat: np.ndarray) -> np.ndarray:
        """``forward`` for an (n, 2) array of (lon, lat): an (n, 2) array of (x, y)."""
        lonlat = np.asarray(lonlat, dtype=float).reshape(-1, 2)
        return np.stack(self.forward(lonlat[:, 0], lonlat[:, 1]), axis=1)

    def inverse_xy(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return np.stack(self.inverse(xy[:, 0], xy[:, 1]), axis=1)

    def proj4(self) -> str:
        return (f"+proj=tmerc +lat_0={self.lat_0!r} +lon_0={self.lon_0!r} +k={self.scale!r} "
                f"+x_0={self.false_easting!r} +y_0={self.false_northing!r} +ellps=WGS84 +units=m +no_defs")

    def wkt(self) -> str:
        """ESRI-style WKT (a ``.prj`` beside a raster or shapefile)."""
        return ('PROJCS["MarsupialSearch local TM",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
                'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
                'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
                f'PARAMETER["False_Easting",{self.false_easting!r}],PARAMETER["False_Northing",{self.false_northing!r}],'
                f'PARAMETER["Central_Meridian",{self.lon_0!r}],PARAMETER["Scale_Factor",{self.scale!r}],'
                f'PARAMETER["Latitude_Of_Origin",{self.lat_0!r}],UNIT["Meter",1.0]]')

    def to_dict(self) -> dict:
        return {"lat_0": self.lat_0, "lon_0": self.lon_0, "false_easting": self.false_easting,
                "false_northing": self.false_northing, "scale": self.scale}
