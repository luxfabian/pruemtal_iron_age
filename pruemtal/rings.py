"""Radial enclosure scan: find heights that are ringed by a sharp, contour-parallel
break of slope / bank – the signature of eroded ring walls and spur forts.

Calibrated on the Burgring Weinsheim/Willwerath, whose wall survives mostly as a
sharp convex scarp (interior still rising behind it) rather than a free-standing
bank, so a "higher than both sides" test misses it.

For every seed (local high of the smoothed terrain) cast N_RAYS rays and record
the first "wall" pixel each ray meets between R_MIN and R_MAX:
  wall pixel = ridge strength > RIDGE_MIN (sharp convex across, linear along)
               and ridge tangent crossing the ray at > ~37° (|cos| < MAX_COS);
               oval forts are met obliquely from their centre, and walls may sit
               on rock ridges higher than the interior, so no height condition.
Seeds: a regular grid on elevated ground (fort centres are rarely the summit).
Site features: share of rays that meet a wall (coverage), smoothness of the hit
radius between neighbouring rays (continuity), height spread of the hits relative
to their depth below the seed (contour-following), enclosed area.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import terrain
from .detect import OUT, PX, Params, load_inputs, to_lonlat

N_RAYS = 72
R_MIN_M, R_MAX_M = 15.0, 260.0
RIDGE_MIN = 0.25
MAX_COS = 0.8
SEED_STEP_M = 24.0
SEED_MIN_TPI = 2.0


@dataclass
class Ring:
    e: float
    n: float
    lon: float
    lat: float
    score: float
    coverage: float      # share of rays meeting a wall
    continuity: float    # share of neighbouring rays whose hits lie on the same connected
                         # wall line at a similar radius (a coherent ring, not texture)
    main_line_frac: float  # share of rays hitting the two most-hit wall lines
    radius_med_m: float
    area_ha: float       # polygon through the hits (rays without hit use median radius)
    drop_m: float        # seed height minus median hit height
    hit_z_iqr_m: float   # height spread of the hits
    canopy_frac: float
    seed_tpi_m: float
    hit_ridge_med: float = 0.0  # median ridge strength at the hits (m); modern edges are sharp
    built_frac: float = 0.0     # roof-like DOM pixels within 150 m of the seed


def seeds(z, p: Params):
    """Grid points on elevated ground (TPI vs. 250 m surroundings)."""
    zs = terrain.gauss(z, 8, PX)
    tpi = zs - terrain.gauss(z, p.tpi_outer_m, PX)
    k = int(SEED_STEP_M / PX)
    r, c = np.mgrid[k // 2:z.shape[0]:k, k // 2:z.shape[1]:k]
    r, c = r.ravel(), c.ravel()
    ok = tpi[r, c] > SEED_MIN_TPI
    return r[ok], c[ok], tpi[r[ok], c[ok]], zs


def scan(z, zs, R, ang, canopy, rows, cols, tpis, tr, batch=400, built=None, lines=None):
    th = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)
    dr, dc = -np.sin(th), np.cos(th)              # map north = -row
    steps = np.arange(R_MIN_M / PX, R_MAX_M / PX)
    H, W = z.shape
    rows, cols, tpis = np.asarray(rows), np.asarray(cols), np.asarray(tpis)
    res = []
    for b0 in range(0, len(rows), batch):
        r0 = rows[b0:b0 + batch, None, None]; c0 = cols[b0:b0 + batch, None, None]
        ri = np.clip(np.rint(r0 + dr[None, :, None] * steps).astype(np.int32), 0, H - 1)
        ci = np.clip(np.rint(c0 + dc[None, :, None] * steps).astype(np.int32), 0, W - 1)
        a = ang[ri, ci]
        cosang = np.abs(np.cos(a) * dr[None, :, None] + np.sin(a) * dc[None, :, None])
        hit = (R[ri, ci] > RIDGE_MIN) & (cosang < MAX_COS)
        has = hit.any(2)
        first = hit.argmax(2)
        for j in np.nonzero(has.mean(1) >= 0.4)[0]:
            k = np.nonzero(has[j])[0]
            res.append((b0 + j, has[j].copy(), first[j].copy(),
                        ri[j, k, first[j][k]].copy(), ci[j, k, first[j][k]].copy()))
        del ri, ci, a, cosang, hit
    ll = to_lonlat()
    out = []
    for idx, has, first, hr, hc in res:
        r0, c0 = rows[idx], cols[idx]
        dist = np.where(has, steps[first] * PX, np.nan)
        d1, d2 = dist, np.roll(dist, -1)
        both = ~np.isnan(d1) & ~np.isnan(d2)
        rmed = float(np.nanmedian(dist))
        lab = np.zeros(N_RAYS, np.int64)
        lab[has] = lines[hr, hc]
        l2 = np.roll(lab, -1)
        near = np.zeros(N_RAYS, bool)
        near[both] = np.abs(d1 - d2)[both] < 0.25 * rmed + 4
        cont = float((near & (lab == l2) & (lab > 0)).sum() / N_RAYS)
        _, counts = np.unique(lab[has], return_counts=True)
        main = float(np.sort(counts)[-2:].sum() / N_RAYS)
        hz = zs[hr, hc]
        rad = np.where(has, dist, rmed)
        area = 0.5 * np.sin(2 * math.pi / N_RAYS) * float((rad * np.roll(rad, -1)).sum()) / 1e4
        e, n = tr * (c0 + 0.5, r0 + 0.5)
        lon, lat = ll.transform(e, n)
        q75, q25 = np.percentile(hz, [75, 25])
        out.append(Ring(e=round(float(e), 1), n=round(float(n), 1), lon=round(lon, 6), lat=round(lat, 6),
                        score=0, coverage=round(float(has.mean()), 3), continuity=round(cont, 3),
                        main_line_frac=round(main, 3),
                        radius_med_m=round(rmed, 1), area_ha=round(area, 2),
                        drop_m=round(float(zs[r0, c0] - np.median(hz)), 1),
                        hit_z_iqr_m=round(float(q75 - q25), 1),
                        canopy_frac=round(float((canopy[hr, hc] > 3).mean()), 2),
                        seed_tpi_m=round(float(tpis[idx]), 1),
                        hit_ridge_med=round(float(np.median(R[hr, hc])), 2),
                        built_frac=round(float(built[r0, c0]), 3) if built is not None else 0.0))
    return out


def built_density(z, canopy, radius_m=150.0):
    """Share of roof-like pixels around each cell. Roofs: raised > 2.5 m above the
    DGM and locally smooth in the DOM; tree crowns are rough."""
    dom = z + canopy
    m = ndimage.uniform_filter(dom, 3)
    rough = np.sqrt(np.maximum(ndimage.uniform_filter(dom * dom, 3) - m * m, 0))
    roof = ((canopy > 2.5) & (rough < 0.35)).astype(np.float32)
    roof = ndimage.binary_opening(roof, iterations=2).astype(np.float32)  # drop single smooth crowns
    return ndimage.uniform_filter(roof, int(2 * radius_m / PX) | 1)


def ring_score(g: Ring) -> float:
    """0..1, calibrated on the Burgring Weinsheim (≈0.84 ha oval ring, forest).

    Base: rays meeting a wall (coverage), smooth hit radius (continuity), hits at a
    similar height (contour-following), forest cover (earthworks survive in forest).
    Penalties: too small for a fort, modern-sharp edges, settlement/industry nearby.
    """
    contour = 1 / (1 + (g.hit_z_iqr_m / 10.0) ** 2)
    base = (0.2 * g.coverage + 0.3 * g.continuity + 0.2 * g.main_line_frac
            + 0.15 * contour + 0.15 * g.canopy_frac)
    size = 1.0 if (g.radius_med_m >= 30 and 0.3 <= g.area_ha <= 40) else 0.5
    sharp = 1.0 if g.hit_ridge_med <= 0.8 else max(0.3, 0.8 / g.hit_ridge_med)
    built = 1.0 if g.built_frac < 0.01 else max(0.2, 1 - 8 * g.built_frac)
    return round(base * size * sharp * built, 3)


def nms(rings, min_sep_m=150.0):
    keep = []
    for g in sorted(rings, key=lambda g: -g.score):
        if all(math.hypot(g.e - k.e, g.n - k.n) > min_sep_m for k in keep):
            keep.append(g)
    return keep


def run(out: Path = OUT, p: Params = Params()):
    t = time.time()
    z, nod, canopy, tr = load_inputs(out / "cache")
    cache = out / "cache"
    if (cache / "ridge2.npy").exists():
        R, ang = np.load(cache / "ridge2.npy"), np.load(cache / "ang2.npy")
    else:
        R, ang = terrain.ridge_filter(z, p.ridge_scales_m, PX)
        R[ndimage.binary_dilation(nod, iterations=5)] = 0
        np.save(cache / "ridge2.npy", R); np.save(cache / "ang2.npy", ang)
    r, c, tpi, zs = seeds(z, p)
    print(f"{len(r)} seeds ({time.time() - t:.0f}s)", flush=True)
    if (cache / "built2.npy").exists():
        built = np.load(cache / "built2.npy")
    else:
        built = built_density(z, canopy)
        np.save(cache / "built2.npy", built)
    st = ndimage.generate_binary_structure(2, 2)
    lines, nl = ndimage.label(R > RIDGE_MIN, structure=st)
    print(f"{nl:,} wall-line components", flush=True)
    rings = scan(z, zs, R, ang, canopy, r, c, tpi, tr, built=built, lines=lines)
    del lines
    for g in rings:
        g.score = ring_score(g)
    rings = nms(rings)
    rings.sort(key=lambda g: -g.score)
    feats = [{"type": "Feature", "properties": {"rank": i, **asdict(g)},
              "geometry": {"type": "Point", "coordinates": [g.lon, g.lat]}} for i, g in enumerate(rings, 1)]
    (out / "ring_candidates.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    cols = list(asdict(rings[0]).keys())
    with open(out / "ring_candidates.csv", "w") as f:
        f.write("rank," + ",".join(cols) + "\n")
        for i, g in enumerate(rings, 1):
            f.write(f"{i}," + ",".join(str(v) for v in asdict(g).values()) + "\n")
    print(f"{len(rings)} ring candidates ({time.time() - t:.0f}s)")
    return rings


if __name__ == "__main__":
    for i, g in enumerate(run()[:30], 1):
        print(i, asdict(g))
