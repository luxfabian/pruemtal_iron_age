"""Detect candidate Iron Age fortifications (ring walls, promontory/spur forts).

Pipeline (2 m grid derived from DGM1; DOM1 only for canopy context):
  1. wall pixels   multi-scale Hessian ridge strength + crest stands above the
                   terrain on BOTH sides (rejects road benches, terrace edges)
  2. segments      thin to centre lines, link small gaps, keep >= MIN_SEG_M
  3. sites         group segments lying within SITE_LINK_M of each other
  4. features      wall length, height, contour-parallelism, angular closure,
                   enclosed area, topographic position, straightness, canopy
  5. score         heuristic 0..1 rank; everything is written out for review
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import MultiPoint, mapping
from skimage.morphology import skeletonize, remove_small_objects

from . import aoi, mosaic, terrain

OUT = Path("output")
PX = 2.0


@dataclass
class Params:
    ridge_scales_m: tuple = (2.0, 3.0, 5.0)   # bank half-widths the filter is tuned to
    ridge_min: float = 0.10                   # m, scale-normalised cross-curvature
    prom_offsets_m: tuple = (4.0, 6.0, 8.0, 10.0, 12.0)
    prom_min: float = 0.20                    # m above terrain on both sides
    gap_close_m: float = 4.0                  # bridge small breaks in a wall
    min_seg_m: float = 40.0                   # discard shorter wall pieces
    site_link_m: float = 40.0                 # segments closer than this form one site
    min_site_wall_m: float = 80.0
    trend_sigma_m: float = 30.0               # regional surface for contour direction
    tpi_inner_m: float = 10.0
    tpi_outer_m: float = 250.0
    canopy_min_m: float = 3.0


def to_lonlat():
    return Transformer.from_crs(aoi.CRS, "EPSG:4326", always_xy=True)


# ----------------------------------------------------------------------------- stages

def load_inputs(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "dgm2.npy"
    if f.exists():
        z = np.load(f)
        nod = np.load(cache / "nodata2.npy")
        canopy = np.load(cache / "canopy2.npy")
        tr = json.loads((cache / "transform.json").read_text())
        from affine import Affine
        return z, nod, canopy, Affine(*tr)
    print("mosaicking DGM1 …", flush=True)
    z, tr = mosaic.build("dgm1", PX, "mean")
    nod = np.isnan(z)
    z = mosaic.fill_nan(z)
    print("mosaicking DOM1 …", flush=True)
    dom, _ = mosaic.build("dom1", PX, "max")
    canopy = np.where(np.isnan(dom), 0, dom - z).astype(np.float32)
    del dom
    np.save(f, z); np.save(cache / "nodata2.npy", nod); np.save(cache / "canopy2.npy", canopy)
    (cache / "transform.json").write_text(json.dumps(list(tr)[:6]))
    return z, nod, canopy, tr


def wall_pixels(z, nod, p: Params):
    t = time.time()
    R, ang = terrain.ridge_filter(z, p.ridge_scales_m, PX)
    cand = (R > p.ridge_min) & ~ndimage.binary_dilation(nod, iterations=5)
    rows, cols = np.nonzero(cand)
    prom, off, asym = terrain.two_sided_prominence(
        z, rows.astype(np.float32), cols.astype(np.float32), ang[rows, cols],
        [o / PX for o in p.prom_offsets_m])
    keep = prom > p.prom_min
    mask = np.zeros(z.shape, bool)
    mask[rows[keep], cols[keep]] = True
    prom_img = np.zeros(z.shape, np.float32)
    prom_img[rows[keep], cols[keep]] = prom[keep]
    print(f"  ridge candidates {cand.sum():,}, two-sided walls {keep.sum():,} "
          f"({time.time() - t:.0f}s)", flush=True)
    return mask, R, ang, prom_img


def segments(mask, p: Params):
    r = max(1, int(round(p.gap_close_m / PX / 2)))
    st = ndimage.generate_binary_structure(2, 2)
    closed = ndimage.binary_closing(mask, st, iterations=r)
    skel = skeletonize(closed)
    lab, n = ndimage.label(skel, structure=st)
    sizes = ndimage.sum_labels(skel, lab, index=np.arange(1, n + 1))
    min_px = p.min_seg_m / (PX * 1.15)   # ~1.15 m/px average along 8-connected lines
    keep_ids = np.nonzero(sizes >= min_px)[0] + 1
    keep = np.isin(lab, keep_ids)
    lab, n = ndimage.label(keep, structure=st)
    return lab, n


def _linearity(rr, cc):
    if len(rr) < 3:
        return 1.0
    cov = np.cov(np.vstack([rr, cc]))
    ev = np.sort(np.linalg.eigvalsh(cov))
    return float(1 - ev[0] / ev[1]) if ev[1] > 0 else 1.0


def _closure(rr, cc, r0, c0, min_r_px, bins=36):
    d = np.hypot(rr - r0, cc - c0)
    sel = d > min_r_px
    if not sel.any():
        return 0.0
    a = np.arctan2(rr[sel] - r0, cc[sel] - c0)
    h, _ = np.histogram(a, bins=bins, range=(-math.pi, math.pi))
    return float((h > 0).mean())


@dataclass
class Site:
    id: int
    score: float
    e: float
    n: float
    lon: float
    lat: float
    wall_len_m: float
    n_segments: int
    prom_med_m: float
    prom_p90_m: float
    contour_par: float      # 1 = walls follow contours, 0 = run straight downslope
    closure: float          # fraction of 10° sectors around the centre covered by walls
    area_ha: float          # convex hull of the walls
    tpi_m: float            # centre height above 250 m surroundings
    slope_deg: float
    linearity: float        # 1 = one straight line
    canopy_frac: float      # share of wall pixels under >3 m canopy (DOM-DGM)
    nodata_frac: float


def sites(z, nod, canopy, lab, n, ang, prom_img, tr, p: Params):
    st = ndimage.generate_binary_structure(2, 2)
    seg = lab > 0
    link = ndimage.binary_dilation(seg, st, iterations=int(p.site_link_m / PX / 2))
    slab, ns = ndimage.label(link, structure=st)
    slab = np.where(seg, slab, 0)

    trend = terrain.gauss(z, p.trend_sigma_m, PX)
    gr, gc = np.gradient(trend, PX)
    slope = np.degrees(np.arctan(np.hypot(gr, gc)))
    tpi = terrain.gauss(z, p.tpi_inner_m, PX) - terrain.gauss(z, p.tpi_outer_m, PX)

    ll = to_lonlat()
    objs = ndimage.find_objects(slab)
    out, hulls, lines = [], [], []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        sub = slab[sl] == i
        rr, cc = np.nonzero(sub)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        wall_len = len(rr) * PX * 1.15
        if wall_len < p.min_site_wall_m:
            continue
        pr = prom_img[rr, cc]
        pr = pr[pr > 0] if (pr > 0).any() else np.array([0.0])
        # contour parallelism: ridge tangent vs regional gradient
        t_r, t_c = np.cos(ang[rr, cc]), np.sin(ang[rr, cc])
        g = np.hypot(gr[rr, cc], gc[rr, cc]) + 1e-9
        cosang = np.abs(t_r * gr[rr, cc] + t_c * gc[rr, cc]) / g
        sloped = slope[rr, cc] > 3
        contour_par = float(1 - cosang[sloped].mean()) if sloped.mean() > 0.3 else 0.5
        hull = MultiPoint(np.column_stack([cc, rr])).convex_hull
        r0, c0 = (hull.centroid.y, hull.centroid.x) if hull.area > 0 else (rr.mean(), cc.mean())
        r0i, c0i = int(np.clip(r0, 0, z.shape[0] - 1)), int(np.clip(c0, 0, z.shape[1] - 1))
        e, nn = tr * (c0 + 0.5, r0 + 0.5)
        lon, lat = ll.transform(e, nn)
        segs = np.unique(lab[rr, cc])
        out.append(Site(
            id=i, score=0.0, e=round(e, 1), n=round(nn, 1), lon=round(lon, 6), lat=round(lat, 6),
            wall_len_m=round(wall_len, 0), n_segments=int(len(segs)),
            prom_med_m=round(float(np.median(pr)), 2), prom_p90_m=round(float(np.percentile(pr, 90)), 2),
            contour_par=round(contour_par, 2),
            closure=round(_closure(rr, cc, r0, c0, 10 / PX), 2),
            area_ha=round(hull.area * PX * PX / 1e4, 2),
            tpi_m=round(float(tpi[r0i, c0i]), 1), slope_deg=round(float(slope[rr, cc].mean()), 1),
            linearity=round(_linearity(rr, cc), 3),
            canopy_frac=round(float((canopy[rr, cc] > p.canopy_min_m).mean()), 2),
            nodata_frac=round(float(nod[rr, cc].mean()), 2)))
        # geometry in map coordinates
        if hull.geom_type == "Polygon":
            hulls.append([tr * (x + 0.5, y + 0.5) for x, y in hull.exterior.coords])
        else:
            hulls.append(None)
        lines.append(np.column_stack([tr * (cc + 0.5, rr + 0.5)]).T if False else (cc, rr))
    return out, hulls, lines


def score(s: Site) -> float:
    """Heuristic fortification likelihood, 0..1. Weights are a first guess and
    should be calibrated against known sites."""
    f_len = min(s.wall_len_m / 400, 1)
    f_prom = min(s.prom_med_m / 0.8, 1)
    f_cont = s.contour_par
    f_clos = min(s.closure / 0.5, 1)
    f_tpi = 1 / (1 + math.exp(-(s.tpi_m - 2) / 3))
    base = 0.15 * f_len + 0.2 * f_prom + 0.25 * f_cont + 0.2 * f_clos + 0.2 * f_tpi
    # plausible enclosed area for Iron Age forts ~0.3–40 ha (spur forts have small hulls)
    area_pen = 1.0 if 0.2 <= s.area_ha <= 60 else 0.6
    # long ruler-straight lines: railway/road embankments, Westwall obstacle lines, field walls
    straight_pen = 0.5 if (s.linearity > 0.97 and s.wall_len_m > 250) else 1.0
    data_pen = 1 - s.nodata_frac
    return round(base * area_pen * straight_pen * data_pen, 3)


# ----------------------------------------------------------------------------- outputs

def write_outputs(site_list, hulls, lines, tr, R, prom_img, mask, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(site_list)), key=lambda k: -site_list[k].score)
    ll = to_lonlat()

    def poly_ll(coords):
        return [list(ll.transform(x, y)) for x, y in coords]

    feats_pt, feats_poly = [], []
    for rank, k in enumerate(order, 1):
        s = site_list[k]
        props = {"rank": rank, **asdict(s)}
        feats_pt.append({"type": "Feature", "properties": props,
                         "geometry": {"type": "Point", "coordinates": [s.lon, s.lat]}})
        if hulls[k]:
            feats_poly.append({"type": "Feature", "properties": props,
                               "geometry": {"type": "Polygon", "coordinates": [poly_ll(hulls[k])]}})
    for name, feats in (("candidates.geojson", feats_pt), ("candidate_hulls.geojson", feats_poly)):
        (out / name).write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    cols = list(asdict(site_list[0]).keys()) if site_list else []
    with open(out / "candidates.csv", "w") as f:
        f.write("rank," + ",".join(cols) + "\n")
        for rank, k in enumerate(order, 1):
            d = asdict(site_list[k])
            f.write(f"{rank}," + ",".join(str(d[c]) for c in cols) + "\n")
    # rasters for GIS
    mosaic.write_tif(out / "ridge_strength_2m.tif", np.round(R * 100), tr, dtype="int16")
    mosaic.write_tif(out / "wall_prominence_2m.tif", np.round(prom_img * 100), tr, dtype="int16")
    mosaic.write_tif(out / "wall_mask_2m.tif", mask.astype("uint8"), tr, dtype="uint8")
    return order


def run(p: Params = Params(), out: Path = OUT):
    t0 = time.time()
    z, nod, canopy, tr = load_inputs(out / "cache")
    print(f"grid {z.shape}, {(~nod).mean():.1%} valid", flush=True)
    mask, R, ang, prom_img = wall_pixels(z, nod, p)
    lab, n = segments(mask, p)
    print(f"  {n} wall segments >= {p.min_seg_m} m", flush=True)
    site_list, hulls, lines = sites(z, nod, canopy, lab, n, ang, prom_img, tr, p)
    for s in site_list:
        s.score = score(s)
    print(f"  {len(site_list)} sites", flush=True)
    seg_mask = lab > 0
    order = write_outputs(site_list, hulls, lines, tr, R, prom_img, seg_mask, out)
    (out / "params.json").write_text(json.dumps(asdict(p), indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return [site_list[k] for k in order]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    top = run(out=Path(a.out))
    for s in top[:25]:
        print(f"{s.score:.3f}  {s.lat:.5f},{s.lon:.5f}  len={s.wall_len_m:.0f}m "
              f"prom={s.prom_med_m}m cont={s.contour_par} clos={s.closure} "
              f"area={s.area_ha}ha tpi={s.tpi_m}m lin={s.linearity} canopy={s.canopy_frac}")


if __name__ == "__main__":
    main()
