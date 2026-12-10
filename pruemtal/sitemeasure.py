"""Measure the enclosure at a candidate site from the 1 m DGM: outline, axes, area, wall profile.

Outline: the wall is traced as a closed path in polar coordinates around a centre.
For 120 directions and radii 30-160 m, the wall strength is the Hessian ridge strength
(scales 2, 3, 5 m) times how squarely the ridge line crosses the ray. Dynamic programming
finds the closed path r(theta) with the highest mean strength, allowing at most 4 m of
radius change per 3° step (a smooth ring, bridging gates and destroyed stretches).
The centre is searched on a 10 m grid within 60 m of the CNN window centre.

Checked on the Burgring Weinsheim/Willwerath against the hand-traced outline of the
earlier project (143 x 81 m, 0.84 ha): traced 101 x 78 m, 0.62 ha, overlap (IoU) 0.71;
the faint west tip of the ring is cut off. Treat dimensions as indicative.
A promontory fort is not a closed ring: its outline follows the spur edge and is rough.

Wall measures per direction, at the outline radius r:
  crest   highest point within r ± 6 m
  rise    crest minus the interior at r - 15 m   (> 0: a bank stands above the interior)
  drop    crest minus the outside at r + 20 m    (height of the scarp / outer face)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import Polygon

from . import mosaic, terrain
from .detect import OUT, load_inputs, to_lonlat

NT = 120
RS = np.arange(30.0, 161.0, 1.0)
SCALES = (2.0, 3.0, 5.0)
HALF = 320
LAM, MAXJ = 0.15, 4
PRUEM = (315950.0, 5564897.0)      # AOI centre = Prüm (UTM 32N)
_cache = {}


def canopy():
    if not _cache:
        _, _, can, tr = load_inputs(OUT / "cache")
        _cache.update(canopy=can, tr2=tr)
    return _cache["canopy"], _cache["tr2"]


def window(e, n, half=HALF):
    z, tr = mosaic.read_window("dgm1", (e - half, n - half, e + half, n + half))
    z = mosaic.fill_nan(z)
    R, ang = terrain.ridge_filter(z, SCALES, 1.0)
    return z, R, ang, tr


def polar(R, ang, r0, c0):
    th = np.linspace(-math.pi, math.pi, NT, endpoint=False)
    dr, dc = -np.sin(th), np.cos(th)                       # north = -row
    rr = r0 + dr[:, None] * RS; cc = c0 + dc[:, None] * RS
    v = ndimage.map_coordinates(R, [rr, cc], order=1, mode="nearest")
    a = ndimage.map_coordinates(ang, [rr, cc], order=0, mode="nearest")
    cos = np.abs(np.cos(a) * dr[:, None] + np.sin(a) * dc[:, None])
    return th, np.minimum(v, 1.5) * np.clip(1 - cos / 0.8, 0, 1)


def closed_path(P, lam=LAM, maxj=MAXJ):
    """Best smooth closed path through a polar strength image (three turns, middle kept)."""
    n, m = P.shape
    P3 = np.vstack([P, P, P])
    cost = P3[0].copy(); back = np.zeros((3 * n, m), int)
    idx = np.arange(m)
    for i in range(1, 3 * n):
        best = np.full(m, -1e9); arg = np.zeros(m, int)
        for d in range(-maxj, maxj + 1):
            sh = np.roll(cost, d)
            if d > 0:
                sh[:d] = -1e9
            elif d < 0:
                sh[d:] = -1e9
            v = sh - lam * abs(d)
            u = v > best; best[u] = v[u]; arg[u] = (idx - d)[u]
        cost = best + P3[i]; back[i] = arg
    j = int(cost.argmax()); path = np.zeros(3 * n, int); path[-1] = j
    for i in range(3 * n - 1, 0, -1):
        j = back[i, j]; path[i - 1] = j
    p = path[n:2 * n]
    return p, P[np.arange(n), p]


@dataclass
class Site:
    e: float
    n: float
    lat: float = 0.0
    lon: float = 0.0
    wall_score: float = 0.0        # mean wall strength along the outline
    coverage: float = 0.0          # share of the outline on a distinct wall (strength > 0.15)
    area_ha: float = 0.0
    perimeter_m: float = 0.0
    long_m: float = 0.0
    short_m: float = 0.0
    long_bearing: float = 0.0      # long axis, degrees from north (0-180)
    z_top: float = 0.0             # highest ground inside (m above sea level, DHHN2016)
    z_wall_min: float = 0.0
    z_wall_max: float = 0.0
    relative_height: float = 0.0   # highest interior point above the median ground 250-320 m out
    rise_med: float = 0.0
    rise_p75: float = 0.0
    drop_med: float = 0.0
    drop_p75: float = 0.0
    outer_slope: float = 0.0       # median slope 10-60 m outside the wall (deg)
    steep_share: float = 0.0       # share of the circuit with > 15° outside slope
    forest: float = 0.0            # share of the interior under trees (DOM - DGM > 3 m)
    dist_pruem_km: float = 0.0
    bearing_pruem: str = ""
    theta: np.ndarray = field(default=None, repr=False)
    radii: np.ndarray = field(default=None, repr=False)
    strength: np.ndarray = field(default=None, repr=False)
    outline_ll: list = field(default_factory=list, repr=False)
    poly: object = field(default=None, repr=False)
    win: tuple = field(default=None, repr=False)


def measure(e, n, search_m=60, step_m=10) -> Site:
    z, R, ang, tr = window(e, n)
    c_, r_ = (~tr) * (e, n)
    best = None
    for dy in range(-search_m, search_m + 1, step_m):
        for dx in range(-search_m, search_m + 1, step_m):
            if dx * dx + dy * dy > search_m * search_m:
                continue
            th, P = polar(R, ang, r_ + dy, c_ + dx)
            p, st = closed_path(P)
            rad = RS[p]
            q = st.mean() - 0.1 * rad.std() / rad.mean()
            if best is None or q > best[0]:
                best = (q, r_ + dy, c_ + dx, th, rad, st)
    _, r0, c0, th, rad, st = best
    ce, cn = tr * (c0, r0)
    s = Site(e=float(ce), n=float(cn), theta=th, radii=rad, strength=st, win=(z, tr))
    s.lon, s.lat = to_lonlat().transform(ce, cn)
    s.wall_score = float(st.mean()); s.coverage = float((st > 0.15).mean())

    xs = ce + rad * np.cos(th); ys = cn + rad * np.sin(th)
    poly = Polygon(np.column_stack([xs, ys]))
    s.poly = poly if poly.is_valid else poly.buffer(0)
    s.area_ha = s.poly.area / 1e4
    s.perimeter_m = float(s.poly.length)
    Pc = np.column_stack([xs - xs.mean(), ys - ys.mean()])
    _, V = np.linalg.eigh(np.cov(Pc.T))
    s.long_m = float(np.ptp(Pc @ V[:, 1])); s.short_m = float(np.ptp(Pc @ V[:, 0]))
    s.long_bearing = float(math.degrees(math.atan2(V[0, 1], V[1, 1])) % 180)
    lons, lats = to_lonlat().transform(xs, ys)
    s.outline_ll = [[round(a, 6), round(b, 6)] for a, b in zip(lons, lats)]

    H, W = z.shape
    def at(img, radius):
        rr = r0 - np.sin(th) * radius; cc = c0 + np.cos(th) * radius
        return img[np.clip(np.rint(rr).astype(int), 0, H - 1), np.clip(np.rint(cc).astype(int), 0, W - 1)]
    crest = np.max([at(z, rad + d) for d in range(-6, 7)], axis=0)
    rise = crest - at(z, np.maximum(rad - 15, 0)); drop = crest - at(z, rad + 20)
    h = st > 0.15
    h = h if h.sum() >= 10 else np.ones(NT, bool)
    s.rise_med, s.rise_p75 = float(np.median(rise[h])), float(np.percentile(rise[h], 75))
    s.drop_med, s.drop_p75 = float(np.median(drop[h])), float(np.percentile(drop[h], 75))
    s.z_wall_min, s.z_wall_max = float(crest.min()), float(crest.max())
    sl = terrain.slope_deg(terrain.gauss(z, 2.0, 1.0), 1.0)
    outer = np.median([at(sl, rad + d) for d in range(10, 61, 10)], axis=0)
    s.outer_slope = float(np.median(outer)); s.steep_share = float((outer > 15).mean())

    rr, cc = np.mgrid[0:H:2, 0:W:2]
    ex, ny = tr * (cc + 0.5, rr + 0.5)
    inside = contains_xy(s.poly, ex, ny)
    s.z_top = float(z[rr[inside], cc[inside]].max())
    d = np.hypot(ex - ce, ny - cn); far = (d > 250) & (d < 320)
    s.relative_height = float(s.z_top - np.median(z[rr[far], cc[far]]))
    can, tr2 = canopy()
    c2, r2 = (~tr2) * (ex[inside], ny[inside])
    s.forest = float((can[r2.astype(int), c2.astype(int)] > 3).mean())

    de, dn = ce - PRUEM[0], cn - PRUEM[1]
    s.dist_pruem_km = math.hypot(de, dn) / 1000
    b = math.degrees(math.atan2(de, dn)) % 360
    s.bearing_pruem = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                       "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"][int((b + 11.25) // 22.5) % 16]
    return s
