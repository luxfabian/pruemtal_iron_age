"""Area of interest: the smallest square containing a RADIUS_M circle around Prüm
(i.e. a 2*RADIUS_M x 2*RADIUS_M square centred on Prüm), in ETRS89 / UTM 32N.
A 1 km tile belongs to the AOI if it intersects that square."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from pyproj import Transformer

CRS = "EPSG:25832"
PRUEM_LONLAT = (6.4206, 50.2076)  # town centre (Basilika St. Salvator)
RADIUS_M = 10_000
TILE_M = 1000

_to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
CENTER_E, CENTER_N = _to_utm.transform(*PRUEM_LONLAT)

# e.g. dgm1_32_315_5564_1_rp_2025.tif -> lower-left corner in km
TILE_RE = re.compile(r"(?P<prod>[a-z0-9]+)_32_(?P<e>\d{3})_(?P<n>\d{4})_1_rp_(?P<year>\d{4})\.tif$")


@dataclass(frozen=True)
class TileId:
    e_km: int
    n_km: int

    @property
    def bounds(self):
        e, n = self.e_km * TILE_M, self.n_km * TILE_M
        return e, n, e + TILE_M, n + TILE_M

    def __str__(self) -> str:
        return f"{self.e_km}_{self.n_km}"


def parse_tile_name(name: str):
    m = TILE_RE.search(name)
    if not m:
        return None
    return m["prod"], TileId(int(m["e"]), int(m["n"])), int(m["year"])


def tile_distance(t: TileId, e=CENTER_E, n=CENTER_N) -> float:
    """Distance from (e, n) to the nearest point of the tile."""
    x0, y0, x1, y1 = t.bounds
    dx = max(x0 - e, 0, e - x1)
    dy = max(y0 - n, 0, n - y1)
    return math.hypot(dx, dy)


def aoi_bounds(radius_m: float = RADIUS_M):
    return (CENTER_E - radius_m, CENTER_N - radius_m,
            CENTER_E + radius_m, CENTER_N + radius_m)


def in_aoi(t: TileId, radius_m: float = RADIUS_M) -> bool:
    """True if the tile intersects the square of half-side radius_m around Prüm."""
    x0, y0, x1, y1 = t.bounds
    ax0, ay0, ax1, ay1 = aoi_bounds(radius_m)
    return x0 < ax1 and x1 > ax0 and y0 < ay1 and y1 > ay0
