"""Map of the early-epoch (prehistory .. Celtic/Roman) objects of the Kulturdatenbank Region Trier
in the Eifelkreis Bitburg-Prüm, with the model's 50 sites overlaid.

Inputs (all local, fetched once):
  data/kulturdb/epoche_*.geojson   kulturdb API v1 /objekte.geojson, landkreis + epoche filters
  data/geodata/district.geojson    scripts/district_boundary.py
  data/geodata/uek/UEK250UTM_RP_uek250.tif   LVermGeo RLP UEK250 (dl-de/by-2-0)
  output/report/sites.json         scripts/site_report.py
Output: output/kulturdb_map/{index.html, base.jpg}
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape
from shapely.ops import transform as sh_transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pruemtal import aoi  # noqa: E402

DST = Path("output/kulturdb_map"); DST.mkdir(parents=True, exist_ok=True)
T = Transformer.from_crs(4326, 25832, always_xy=True)
FORT_TYPES = {"Ringwälle", "Naturfestungen", "Spornburgen", "Abschnittswälle", "Schanzen", "Höhenrandburgen"}
EPOCHS = ["Vor- / Frühgeschichte", "Urnenfelderzeit", "Hunsrück-Eifel-Kultur", "Eisenzeit", "La-Tène-Zeit",
          "Kelten- / Römerzeit"]

district = sh_transform(T.transform, shape(json.load(open("data/geodata/district.geojson"))["geometry"]))
bx0, by0, bx1, by1 = district.bounds
M = 2500
bx0, by0, bx1, by1 = bx0 - M, by0 - M, bx1 + M, by1 + M

# ---- basemap: UEK250 crop, lightened, faded outside the district
with rasterio.open("data/geodata/uek/UEK250UTM_RP_uek250.tif") as r:
    win = from_bounds(bx0, by0, bx1, by1, r.transform).round_offsets().round_lengths()
    rgb = r.read(window=win).transpose(1, 2, 0).astype(np.float32) / 255
    wt = r.window_transform(win)
H, W = rgb.shape[:2]
bx0, by1 = wt * (0, 0); bx1, by0 = wt * (W, H)
mask = Image.new("L", (W, H), 0)
px = lambda x, y: ((x - bx0) / (bx1 - bx0) * W, (by1 - y) / (by1 - by0) * H)
polys = district.geoms if district.geom_type == "MultiPolygon" else [district]
d = ImageDraw.Draw(mask)
for pg in polys:
    d.polygon([px(*c) for c in pg.exterior.coords], fill=255)
    for hole in pg.interiors:
        d.polygon([px(*c) for c in hole.coords], fill=0)
m = (np.asarray(mask, np.float32) / 255)[..., None]
grey = rgb.mean(-1, keepdims=True)
inside = 0.55 * rgb + 0.15 * grey + 0.30          # lighter, slightly desaturated so the points carry the colour
outside = 0.25 * grey + 0.75
img = inside * m + outside * (1 - m)
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(DST / "base.jpg", quality=82, optimize=True)
pct = lambda x, y: [round((x - bx0) / (bx1 - bx0) * 100, 3), round((by1 - y) / (by1 - by0) * 100, 3)]
outline = ["M" + "L".join(f"{a:.2f},{b:.2f}" for a, b in (pct(*c) for c in pg.exterior.coords)) + "Z" for pg in polys]

AX0, AY0, AX1, AY1 = aoi.aoi_bounds()
# ---- kulturdb objects
feats = []
for f in sorted(glob.glob("data/kulturdb/epoche_*.geojson")):
    feats += json.load(open(f))["features"]
objs, P = [], []
for f in feats:
    p = f["properties"]; lon, lat = f["geometry"]["coordinates"][:2]
    e, n = T.transform(lon, lat)
    kat, art = p["kategorie"] or "", p["objektart"] or ""
    grp = ("fort" if art in FORT_TYPES or kat.startswith("Wehrbauten") else
           "settle" if kat == "Siedlungswesen" else "burial" if kat == "Bestattungen" else "other")
    objs.append(dict(id=p["id"], t=p["titel"], o=p["ort"] or p["gemeinde"] or "", k=kat, a=art,
                     ep=EPOCHS.index(p["epoche"]), z=p["zeit"] or "", u=p["url"], g=grp,
                     xy=pct(e, n), hill=art in FORT_TYPES, ind=district.buffer(50).contains(Point(e, n)),
                     inaoi=bool(AX0 <= e <= AX1 and AY0 <= n <= AY1)))
    P.append((e, n))
P = np.array(P)

# ---- model sites and cross-check
rep = json.load(open("output/report/sites.json"))
ax0, ay0, ax1, ay1 = aoi.aoi_bounds()
sites = []
for s in rep["sites"]:
    dd = np.hypot(P[:, 0] - s["e"], P[:, 1] - s["n_utm"]); j = int(dd.argmin())
    sites.append(dict(rank=s["rank"], p=s["p"], name=s["name"] or s["place_name"][:1].upper() + s["place_name"][1:],
                      label=s["label"], xy=pct(s["e"], s["n_utm"]),
                      near=dict(i=j, d=int(round(dd[j]))) if dd[j] < 600 else None))
inaoi = [i for i, (e, n) in enumerate(P) if ax0 <= e <= ax1 and ay0 <= n <= ay1]
aoi_forts = []
for i in inaoi:
    if objs[i]["g"] != "fort":
        continue
    dd = np.array([np.hypot(P[i, 0] - s["e"], P[i, 1] - s["n_utm"]) for s in rep["sites"]]); k = int(dd.argmin())
    aoi_forts.append(dict(i=i, rank=rep["sites"][k]["rank"], p=rep["sites"][k]["p"], d=int(round(dd[k]))))
data = dict(objs=objs, sites=sites, epochs=EPOCHS, outline=outline,
            aoi=[pct(ax0, ay1), pct(ax1, ay0)], aspect=round(W / H, 5), kmw=round((bx1 - bx0) / 1000, 3), n_aoi=len(inaoi), aoi_forts=aoi_forts)

html = Path("pruemtal/kulturdb_map.html").read_text()
(DST / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
print(f"{len(objs)} objects ({sum(o['ind'] for o in objs)} inside the drawn outline), {W}x{H} px basemap,"
      f" {len(inaoi)} in AOI, {len(aoi_forts)} fortifications in AOI")
