"""Build the top-10 site report: plan images, terrain facts and overview map (no outline measurement).

Reads output/final_candidates.csv (scripts/final_list.py) and output/cnn_v4_candidates_osm.csv,
writes output/report/{sites.json, img/*.jpg, overview.jpg}; the page is pruemtal/report.html.
Usage: python scripts/site_report.py [n_sites]
"""
import csv, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from pruemtal import mosaic, terrain
from pruemtal.detect import OUT, load_inputs, to_lonlat

PRUEM = (315950.0, 5564897.0)
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
DST = OUT / "report"; (DST / "img").mkdir(parents=True, exist_ok=True)

KNOWN = {  # name, reference, reference dimensions (from the earlier Burgring project notes / OSM)
    (320729, 5569255): ("Burgring Weinsheim/Willwerath", "Known ring wall; outline hand-traced in the earlier Burgring project",
                        "143 × 81 m, 0.84 ha (earlier project)"),
    (316121, 5565847): ("Keltischer Ringwall im Tettenbusch", "Known ring wall, mapped in OpenStreetMap",
                        "about 300 × 170 m, over 3 ha (earlier project notes)"),
    (320585, 5560471): ("Keltische Fliehburg (Altburg)", "Promontory fort, mapped in OpenStreetMap; found by the model while held out",
                        ""),
}

rows = list(csv.DictReader(open("output/final_candidates.csv")))
osm = {r["rank"]: r for r in csv.DictReader(open("output/cnn_v4_candidates_osm.csv"))}
sel = []
for r in rows:
    e, n = float(r["e"]), float(r["n"])
    if all(math.hypot(e - s["e"], n - s["n"]) > 300 for s in sel):
        sel.append(dict(r, e=e, n=n, ranks=[int(r["rank"])]))
    else:
        next(s for s in sel if math.hypot(e - s["e"], n - s["n"]) <= 300)["ranks"].append(int(r["rank"]))
    if len(sel) == N:
        break


HALF = 300   # plan images cover 600 x 600 m


def site_facts(e, n, i):
    """Plan images and simple terrain facts around the site centre (no outline measurement)."""
    z, tr = mosaic.read_window("dgm1", (e - HALF, n - HALF, e + HALF, n + HALF))
    z = mosaic.fill_nan(z)
    H, W = z.shape
    hs = terrain.multi_hillshade(z, 1.0)
    lo, hi = np.percentile(hs, [1, 99.5])
    Image.fromarray((np.clip((hs - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(DST / "img" / f"site{i}_hs.jpg", quality=86)
    t = (np.clip(terrain.local_relief(z, 10.0, 1.0), -1, 1) + 1) / 2
    rgb = 0.25 + 0.75 * np.stack([np.where(t > .5, 1, 2 * t), 1 - 2 * np.abs(t - .5), np.where(t < .5, 1, 2 - 2 * t)], -1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(DST / "img" / f"site{i}_lrm.jpg", quality=86)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - W / 2, yy - H / 2)
    core = d < 100
    z_top = float(z[core].max())
    rel = z_top - float(np.median(z[(d > 250) & (d < 300)]))
    sl = terrain.slope_deg(terrain.gauss(z, 2.0, 1.0), 1.0)
    can, tr2 = load_inputs(OUT / "cache")[2:4]
    c2, r2 = (~tr2) * (e, n)
    k = int(100 / 2)
    forest = float((can[int(r2) - k:int(r2) + k, int(c2) - k:int(c2) + k] > 3).mean())
    de, dn = e - PRUEM[0], n - PRUEM[1]
    b = math.degrees(math.atan2(de, dn)) % 360
    lon, lat = to_lonlat().transform(e, n)
    return dict(z_top=round(z_top), rel_h=round(rel), slope=round(float(np.median(sl[(d > 60) & (d < 160)]))),
                forest=round(forest, 2), dist_km=round(math.hypot(de, dn) / 1000, 1),
                dir=DIRS[int((b + 11.25) // 22.5) % 16], lat=round(lat, 5), lon=round(lon, 5))


out = []
for i, r in enumerate(sel, 1):
    key = next((k for k in KNOWN if math.hypot(k[0] - r["e"], k[1] - r["n"]) < 300), None)
    grp = [osm[str(k)] for k in r["ranks"]]
    e = float(np.mean([float(g["e"]) for g in grp])); n = float(np.mean([float(g["n"]) for g in grp]))
    o = osm[r["rank"]]
    name, ref, refdim = KNOWN.get(key, ("", "", ""))
    status = "known" if key else ("possible" if r["label"] == "possible" else "new")
    f = site_facts(e, n, i)
    out.append(dict(n=i, rank=int(r["rank"]), ranks=r["ranks"], p=float(r["p"]), status=status, name=name,
                    reference=ref, ref_dims=refdim, label=r["label"], seen_as=r["seen_as"], note=r["note"],
                    e=round(e), n_utm=round(n), road_major=int(o["road_major_m"]), road_minor=int(o["road_minor_m"]),
                    buildings=int(o["buildings"]), osm_heritage=o["osm_heritage"], **f))
    print(i, r["rank"], status, name or "-", f, flush=True)

# overview: the whole AOI as a hillshade at 20 m, markers placed in % by the page
z, nod, canopy, tr = load_inputs(OUT / "cache")
k = 10
zz = z[:z.shape[0] // k * k, :z.shape[1] // k * k].reshape(z.shape[0] // k, k, z.shape[1] // k, k).mean((1, 3))
hs = terrain.multi_hillshade(zz, 2.0 * k)
forest = canopy[:z.shape[0] // k * k, :z.shape[1] // k * k].reshape(z.shape[0] // k, k, z.shape[1] // k, k).mean((1, 3)) > 3
lo, hi = np.percentile(hs, [1, 99.5])
g = 0.12 + 0.88 * np.clip((hs - lo) / (hi - lo), 0, 1)
rgb = np.stack([g * np.where(forest, .80, 1), g * np.where(forest, .90, 1), g * np.where(forest, .80, .97)], -1)
Image.fromarray((rgb * 255).astype(np.uint8)).save(DST / "overview.jpg", quality=84)
x0, y1 = tr * (0, 0); W = zz.shape[1] * k * 2.0; H = zz.shape[0] * k * 2.0
for s in out:
    s["ov"] = [round((s["e"] - x0) / W * 100, 2), round((y1 - s["n_utm"]) / H * 100, 2)]
pr = [round((315950 - x0) / W * 100, 2), round((y1 - 5564897) / H * 100, 2)]
# score statistics: every window (single pass), the peaks (4-rotation average), and labelled sites
wn = np.load("output/cnn_v4_windows.npz")
pw = wn["p"]
edges = np.linspace(0, 1, 21)
peaks = [float(r["p"]) for r in csv.DictReader(open("output/cnn_v4_candidates.csv"))]
rows_w = np.asarray(wn["rr"]); cols_w = np.asarray(wn["cc"])
ex = tr.c + (cols_w + 0.5) * tr.a; ny = tr.f + (rows_w + 0.5) * tr.e
labelled = []
for f in sorted(Path("labels").glob("round*.csv")):
    for r in csv.DictReader(open(f)):
        e_, n_ = float(r["e"]), float(r["n"])
        dd = np.hypot(ex - e_, ny - n_)          # score of the window nearest to the labelled point
        j = int(dd.argmin())
        if dd[j] < 50:
            labelled.append(dict(label=r["label"], p=round(float(pw[j]), 4), round=f.stem[-1], rank=r["rank"]))
stats = dict(
    n_windows=int(len(pw)),
    hist=[int(v) for v in np.histogram(pw, edges)[0]],
    above={str(t): int((pw > t).sum()) for t in (0.1, 0.3, 0.5, 0.7, 0.9)},
    quantiles={str(q): round(float(np.quantile(pw, q)), 4) for q in (0.5, 0.9, 0.99, 0.999)},
    peaks_hist=[int(v) for v in np.histogram(peaks, edges)[0]], n_peaks=len(peaks),
    labelled=labelled, top50_last=out[-1]["p"] if out else None)
json.dump(dict(sites=out, pruem=pr, aoi_km=round(W / 1000, 1), stats=stats), open(DST / "sites.json", "w"))
print("wrote", DST / "sites.json")
import site_names
site_names.main(str(DST / "sites.json"))
