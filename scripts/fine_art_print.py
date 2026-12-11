"""Static A2 print: early monuments of the Eifelkreis Bitburg-Prüm on a tinted relief.

Inputs (local, fetched once):
  data/cop30/*.tif                     Copernicus DEM GLO-30 (2 tiles)
  data/geodata/district.geojson        scripts/district_boundary.py
  data/geodata/dlm/DLM_RP_gew01l/f.*   Basis-DLM watercourses / water areas (pyshp)
  data/geodata/wohnplatz/WOHNPLATZ_RP_wohnplcsv.CSV   municipalities and sub-places
  data/kulturdb/epoche_*.geojson       Kulturdatenbank Region Trier
Output: output/print/<name>_A2.{pdf,png}; pass "de" for the German edition
"""
import csv, glob, io, json, re, sys
from pathlib import Path

import matplotlib
import matplotlib.patheffects
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import shapefile
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import box, shape, LineString
from shapely.ops import transform as sh_transform

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"          # "en" or "de"
TXT = {
    "en": dict(
        file="early_monuments_bitburg-pruem_A2",
        title="Early Monuments of the Eifelkreis Bitburg-Prüm",
        sub="Prehistory to the Celtic and Roman period  ·  {n} entries of the Kulturdatenbank Region Trier",
        countries=["L U X E M B O U R G", "B E L G I U M", "V U L K A N E I F E L", "T R I E R - S A A R B U R G"],
        groups=dict(fort="Fortifications", settle="Settlement", burial="Burials",
                    sacred="Religion and standing stones", econ="Roads and industry", other="Other"),
        classes=dict(hill="Hillforts, ring-walls, promontory forts", refuge="Natural strongholds (Naturfestungen)",
                     wall="Roman walls and town defences", settle="Settlements, villas", find="Find spots",
                     mound="Burial mounds", crem="Cremation graves", tomb="Roman tombs",
                     temple="Temples and sanctuaries", menhir="Menhirs and standing stones", road="Roads",
                     industry="Mining, iron works, lime kilns", other="Place-name evidence, markers, other"),
        cred=("Monuments: Kulturdatenbank Region Trier – kulturdb.de/,\nretrieved December 2026. Positions as published,\n"
              "often generalised. Classes grouped from its\ncategories and object types.\n\n"
              "Relief: Copernicus DEM GLO-30, © DLR e.V. 2010–2014\nand © Airbus Defence and Space GmbH 2014–2018,\n"
              "provided under COPERNICUS by the European Union\nand ESA. Surface model, 30 m.\n\n"
              "District boundary, waters, places: © GeoBasis-DE /\nLVermGeoRP 2026, dl-de/by-2-0.\n\n"
              "ETRS89 / UTM 32N  ·  scale about 1:128 000 on A2")),
    "de": dict(
        file="fruehe_denkmaeler_bitburg-pruem_A2",
        title="Frühe Denkmäler im Eifelkreis Bitburg-Prüm",
        sub="Von der Vorgeschichte bis in die Kelten- und Römerzeit  ·  {n} Einträge der Kulturdatenbank Region Trier",
        countries=["L U X E M B U R G", "B E L G I E N", "V U L K A N E I F E L", "T R I E R - S A A R B U R G"],
        groups=dict(fort="Wehranlagen", settle="Siedlungswesen", burial="Bestattungen",
                    sacred="Kult und Steinmale", econ="Verkehr und Gewerbe", other="Sonstiges"),
        classes=dict(hill="Ringwälle, Sporn- und Höhenburgen, Schanzen", refuge="Naturfestungen",
                     wall="Römische Mauern und Stadtbefestigungen", settle="Siedlungen, Villen", find="Fundstellen",
                     mound="Grabhügel", crem="Brandgräber", tomb="Römische Grabanlagen",
                     temple="Tempel und Heiligtümer", menhir="Menhire und Steinmale", road="Straßen",
                     industry="Bergbau, Eisenhütten, Kalköfen", other="Ortsnamen, Male und Sonstiges"),
        cred=("Denkmäler: Kulturdatenbank Region Trier – kulturdb.de/,\nabgerufen im Dezember 2026. Lage wie veröffentlicht,\n"
              "oft generalisiert. Klassen zusammengefasst aus den\nKategorien und Objektarten der Datenbank.\n\n"
              "Relief: Copernicus DEM GLO-30 (Oberflächenmodell, 30 m),\n© DLR e.V. 2010–2014 und © Airbus Defence and Space\n"
              "GmbH 2014–2018, bereitgestellt im Rahmen von\nCOPERNICUS durch die Europäische Union und die ESA.\n\n"
              "Kreisgrenze, Gewässer, Orte: © GeoBasis-DE /\nLVermGeoRP 2026, dl-de/by-2-0.\n\n"
              "ETRS89 / UTM 32N  ·  Maßstab etwa 1:128 000 bei A2")),
}[LANG]

OUT = Path("output/print"); OUT.mkdir(parents=True, exist_ok=True)
T = Transformer.from_crs(4326, 25832, always_xy=True)
G = "data/geodata/"
PAPER = "#f6f2e9"; INK = "#2a2723"; MUTE = "#6f695f"; WATER = "#5b88ad"; WATER_FILL = "#a9c4d8"
SERIF, SANS = "Caladea", "Inter"

district = sh_transform(T.transform, shape(json.load(open(G + "district.geojson"))["geometry"]))
bx0, by0, bx1, by1 = district.bounds
M = 2000
X0, Y0, X1, Y1 = bx0 - M, by0 - M, bx1 + M, by1 + M
view = box(X0, Y0, X1, Y1)

# ---------------- relief: Copernicus GLO-30 reprojected to a 20 m UTM grid
RES = 20
nx, ny = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
X1, Y0 = X0 + nx * RES, Y1 - ny * RES
srcs = [rasterio.open(f) for f in sorted(glob.glob("data/cop30/*.tif"))]
mos, mtr = merge(srcs)
dem = np.zeros((ny, nx), np.float32)
reproject(mos[0], dem, src_transform=mtr, src_crs=srcs[0].crs, dst_transform=from_origin(X0, Y1, RES, RES),
          dst_crs="EPSG:25832", resampling=Resampling.cubic)


def hillshade(z, az, alt=40, zf=2.0):
    gy, gx = np.gradient(z * zf, RES)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, h = np.radians(az), np.radians(alt)
    return np.clip(np.sin(h) * np.sin(slope) + np.cos(h) * np.cos(slope) * np.cos(a - aspect), 0, 1)


from scipy.ndimage import gaussian_filter
dem_s = gaussian_filter(dem, 1.2)          # soften 30 m DSM stepping before shading
shade = 0.5 * hillshade(dem_s, 315) + 0.3 * hillshade(dem_s, 270) + 0.2 * hillshade(dem_s, 0)
shade = (shade - shade.min()) / (np.ptp(shade) + 1e-6)
inside_mask = Image.new("L", (nx, ny), 0)
d = ImageDraw.Draw(inside_mask)
for pg in (district.geoms if district.geom_type == "MultiPolygon" else [district]):
    d.polygon([((x - X0) / RES, (Y1 - y) / RES) for x, y in pg.exterior.coords], fill=255)
inside = np.asarray(inside_mask) > 0
zin = dem[inside]
lo, hi = np.percentile(zin, 0.5), np.percentile(zin, 99.8)
print(f"elevation in district {zin.min():.0f}-{zin.max():.0f} m (tint {lo:.0f}-{hi:.0f})")
# soft hypsometric tint: valley sage -> meadow -> straw -> sand -> pale stone
tint = LinearSegmentedColormap.from_list("eifel", [
    (0.00, "#9fb79a"), (0.18, "#b9cba3"), (0.38, "#d6dcb2"), (0.58, "#e6dfba"),
    (0.78, "#dcc8a2"), (0.92, "#cfb898"), (1.00, "#c9b49a")])
rgb = tint(np.clip((dem - lo) / (hi - lo), 0, 1))[..., :3]
light = 0.42 + 0.68 * shade[..., None]
rel = np.clip(rgb * light, 0, 1)
paper = np.array(matplotlib.colors.to_rgb(PAPER))
outside = paper * 0.80 + (0.55 + 0.45 * shade[..., None]) * paper * 0.20
outside = 0.88 * paper + 0.12 * (rel.mean(-1, keepdims=True) * np.ones(3))
img = np.where(inside[..., None], rel, outside)

# ---------------- water
def shp_iter(path, fields):
    r = shapefile.Reader(path, encoding="utf-8")
    for sr in r.iterShapeRecords(fields=fields):
        yield sr.shape, sr.record.as_dict()

MAIN = {"Prüm": 1.25, "Nims": 1.0, "Our": 1.1, "Sauer": 1.4, "Kyll": 1.2, "Enz": 0.85, "Irsen": 0.8,
        "Mehlenbach": 0.6, "Alf": 0.6, "Gaybach": 0.55, "Ihrenbach": 0.55}
area = view.buffer(500)
near_d = district.buffer(300)
streams, river_lab = [], {}
for shp, rec in shp_iter(G + "dlm/DLM_RP_gew01l.shp", ["NAM"]):
    if not shp.points or len(shp.points) < 2:
        continue
    xs = [p[0] for p in shp.points]; ys = [p[1] for p in shp.points]
    if max(xs) < X0 or min(xs) > X1 or max(ys) < Y0 or min(ys) > Y1:
        continue
    name = rec["NAM"] or ""
    if name not in MAIN and not near_d.intersects(LineString(shp.points)):
        continue               # minor streams only inside the district (no data beyond the state border)
    lw = MAIN.get(name, 0.4 if name else 0.22)
    streams.append((np.array(shp.points), lw, name))
    if name in MAIN:
        river_lab.setdefault(name, []).append(LineString(shp.points))
water_polys = []
for shp, rec in shp_iter(G + "dlm/DLM_RP_gew01f.shp", ["NAM"]):
    xs = [p[0] for p in shp.points]; ys = [p[1] for p in shp.points]
    if max(xs) < X0 or min(xs) > X1 or max(ys) < Y0 or min(ys) > Y1:
        continue
    parts = list(shp.parts) + [len(shp.points)]
    verts, codes = [], []
    for a, b in zip(parts[:-1], parts[1:]):
        ring = shp.points[a:b]
        verts += ring; codes += [MPath.MOVETO] + [MPath.LINETO] * (len(ring) - 2) + [MPath.CLOSEPOLY]
    water_polys.append(MPath(verts, codes))

# ---------------- places
txt = open(G + "wohnplatz/WOHNPLATZ_RP_wohnplcsv.CSV", encoding="latin1").read()
rows = list(csv.DictReader(io.StringIO(txt), delimiter=";"))
gem = {r["GemSchlNr"] for r in rows if "Bitburg" in (r["Landkreis"] or "")}
places = []
def pop(r):
    v = (r["Einwohner_30_06_2025"] or "").strip()
    return int(v) if v.isdigit() else 0
for r in rows:
    if r["GemSchlNr"] not in gem:
        continue
    e, n = int(r["UTM_Rechtswert"]) - 32_000_000, int(r["UTM_Hochwert"])
    name = re.sub(r"\s*\(.*?\)\s*", "", r["Gemeinde_Gemeindeteile"]).replace(", Stadt", "").strip()
    if not r["WpNr"]:
        places.append(dict(name=name, e=e, n=n, pop=pop(r), kind="town" if pop(r) >= 3000 else "mun"))
    elif not r["WpNr"].endswith("00") and "," not in name and pop(r) >= 25:
        places.append(dict(name=name, e=e, n=n, pop=pop(r), kind="sub"))
    elif r["WpNr"].endswith("00") and r["WpNr"] != "0100" and pop(r) >= 25 and "Ortsbezirk" in r["Gemeinde_Gemeindeteile"]:
        places.append(dict(name=name, e=e, n=n, pop=pop(r), kind="sub"))
# neighbouring towns beyond the district edge (approximate centres, WGS84)
for name, lon, lat in [("Echternach", 6.4217, 49.8117), ("Vianden", 6.2083, 49.9347), ("Sankt Vith", 6.1260, 50.2830),
                       ("Gerolstein", 6.6617, 50.2236)]:
    e, n = T.transform(lon, lat)
    if X0 < e < X1 and Y0 < n < Y1:
        places.append(dict(name=name, e=e, n=n, pop=0, kind="ext"))

# ---------------- finds, classified
CLASSES = [  # key, label, group, marker, size, filled
    ("hill", "Hillforts, ring-walls, promontory forts", "fort", "^", 46, True),
    ("refuge", "Natural strongholds (Naturfestungen)", "fort", "^", 30, False),
    ("wall", "Roman walls and town defences", "fort", "s", 22, True),
    ("settle", "Settlements, villas", "settle", "o", 13, True),
    ("find", "Find spots", "settle", "o", 11, False),
    ("mound", "Burial mounds", "burial", "o", 15, True),
    ("crem", "Cremation graves", "burial", "o", 12, False),
    ("tomb", "Roman tombs", "burial", "s", 18, True),
    ("temple", "Temples and sanctuaries", "sacred", "s", 26, True),
    ("menhir", "Menhirs and standing stones", "sacred", "^", 30, True),
    ("road", "Roads", "econ", "D", 13, True),
    ("industry", "Mining, iron works, lime kilns", "econ", "X", 22, True),
    ("other", "Place-name evidence, markers, other", "other", "o", 7, True),
]
GROUPS = {"fort": ("Fortifications", "#a8321d"), "settle": ("Settlement", "#1f4f8a"),
          "burial": ("Burials", "#6a2c63"), "sacred": ("Religion and standing stones", "#b07d00"),
          "econ": ("Roads and industry", "#2f2f2f"), "other": ("Other", "#7d776c")}


def classify(p):
    k, a = p["kategorie"] or "", p["objektart"] or ""
    if a in ("Ringwälle", "Spornburgen", "Höhenrandburgen", "Abschnittswälle", "Schanzen"): return "hill"
    if a == "Naturfestungen": return "refuge"
    if k.startswith("Wehrbauten"): return "wall"
    if a in ("Siedlungen", "Wüstungen"): return "settle"
    if a == "Fundstellen" or k == "Kulturschichten": return "find"
    if a == "Grabhügel": return "mound"
    if a == "Brandgräber": return "crem"
    if a == "Römische Grabanlagen": return "tomb"
    if k == "Sakralbauten": return "temple"
    if k.startswith("Steinmale"): return "menhir"
    if a in ("Straßenverkehr", "Straßennamen"): return "road"
    if k.startswith("Wirtschaft") or k.startswith("Technische"): return "industry"
    return "other"


finds = {c[0]: [] for c in CLASSES}
for f in sorted(glob.glob("data/kulturdb/epoche_*.geojson")):
    for x in json.load(open(f))["features"]:
        lon, lat = x["geometry"]["coordinates"][:2]
        finds[classify(x["properties"])].append(T.transform(lon, lat))
total = sum(len(v) for v in finds.values())
print({k: len(v) for k, v in finds.items()}, total)

# ---------------- figure: A2 portrait
W_IN, H_IN = 16.535, 23.386
fig = plt.figure(figsize=(W_IN, H_IN), facecolor=PAPER)
mx = 0.85
map_w = W_IN - 2 * mx
map_h = map_w * (Y1 - Y0) / (X1 - X0)
top = 0.6
ax = fig.add_axes([mx / W_IN, 1 - (top + map_h) / H_IN, map_w / W_IN, map_h / H_IN])
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.axis("off")
ax.imshow(img, extent=(X0, X1, Y0, Y1), interpolation="lanczos", zorder=0)
for pth in water_polys:
    ax.add_patch(PathPatch(pth, fc=WATER_FILL, ec=WATER, lw=0.25, zorder=2))
for pts, lw, name in streams:
    ax.plot(pts[:, 0], pts[:, 1], color=WATER, lw=lw * (1 if name else 0.8), alpha=0.95 if name else 0.6,
            solid_capstyle="round", zorder=2)
for pg in (district.geoms if district.geom_type == "MultiPolygon" else [district]):
    xs, ys = pg.exterior.xy
    ax.plot(xs, ys, color=PAPER, lw=4.2, zorder=3, solid_joinstyle="round")
    ax.plot(xs, ys, color=INK, lw=1.1, zorder=3.1, solid_joinstyle="round", dashes=(6, 2.2))
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec=INK, lw=0.8, zorder=10))

order = ["other", "find", "crem", "settle", "mound", "road", "industry", "tomb", "temple", "menhir", "wall", "refuge", "hill"]
for z, key in enumerate(order):
    c = next(c for c in CLASSES if c[0] == key)
    pts = np.array(finds[key]) if finds[key] else np.zeros((0, 2))
    col = GROUPS[c[2]][1]
    if c[5]:
        ax.scatter(pts[:, 0], pts[:, 1], s=c[4], marker=c[3], c=col, edgecolors=PAPER, linewidths=0.6, zorder=20 + z)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=c[4], marker=c[3], facecolors=PAPER, edgecolors=col, linewidths=1.1, zorder=20 + z)

# labels with greedy collision avoidance (finds are obstacles too)
fig.canvas.draw()
R = fig.canvas.get_renderer()
taken = []
def disp(x, y): return ax.transData.transform((x, y))
for key in finds:
    for x, y in finds[key]:
        px, py = disp(x, y); taken.append((px - 3, py - 3, px + 3, py + 3))
def free(bb):
    return all(bb[2] < t[0] or bb[0] > t[2] or bb[3] < t[1] or bb[1] > t[3] for t in taken)
STY = {"town": dict(fontsize=13.5, fontweight="bold", color=INK, family=SERIF),
       "mun": dict(fontsize=7.6, color=INK, family=SERIF),
       "sub": dict(fontsize=5.9, color=MUTE, family=SERIF, style="italic"),
       "ext": dict(fontsize=8.5, color=MUTE, family=SERIF, style="italic")}
DOT = {"town": 5.5, "mun": 2.6, "sub": 1.6, "ext": 2.4}
pk = {"town": 0, "ext": 1, "mun": 2, "sub": 3}
placed = 0
seen = []
for p in sorted(places, key=lambda p: (pk[p["kind"]], -p["pop"])):
    if any(nm == p["name"] and abs(e - p["e"]) + abs(n - p["n"]) < 3000 for nm, e, n in seen):
        continue
    seen.append((p["name"], p["e"], p["n"]))
    px, py = disp(p["e"], p["n"])
    if not (ax.bbox.x0 + 20 < px < ax.bbox.x1 - 20 and ax.bbox.y0 + 10 < py < ax.bbox.y1 - 10):
        continue
    t = ax.text(p["e"], p["n"], p["name"], zorder=40, **STY[p["kind"]])
    ok = False
    for ha, va, dx, dy in [("left", "center", 4, 0), ("right", "center", -4, 0), ("center", "bottom", 0, 3.5),
                           ("center", "top", 0, -3.5), ("left", "bottom", 3, 2), ("right", "top", -3, -2)]:
        t.set_ha(ha); t.set_va(va)
        t.set_position((p["e"], p["n"])); t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans))
        bb = t.get_window_extent(R).extents
        bb = (bb[0] - 1.5, bb[1] - 1, bb[2] + 1.5, bb[3] + 1)
        if free(bb) and ax.bbox.x0 < bb[0] and bb[2] < ax.bbox.x1:
            ok = True; break
    if not ok and p["kind"] in ("town",):
        ok = True
    if ok:
        taken.append(bb)
        t.set_path_effects([matplotlib.patheffects.withStroke(linewidth=2.2 if p["kind"] != "sub" else 1.6, foreground=PAPER, alpha=0.85)])
        ax.plot(p["e"], p["n"], "o", ms=DOT[p["kind"]], mfc=INK if p["kind"] != "sub" else MUTE, mec=PAPER, mew=0.6, zorder=39)
        taken.append((px - 3, py - 3, px + 3, py + 3)); placed += 1
    else:
        t.remove()
print("labels placed", placed, "of", len(places))

# river names along the longest stretch
for name, lines in river_lab.items():
    seg = max(lines, key=lambda l: l.length)
    if seg.length < 2500:
        continue
    mid = seg.interpolate(0.5, normalized=True); a = seg.interpolate(0.45, normalized=True); b = seg.interpolate(0.55, normalized=True)
    pa, pb = disp(a.x, a.y), disp(b.x, b.y)
    ang = np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0]))
    ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
    if not (X0 < mid.x < X1 and Y0 < mid.y < Y1):
        continue
    tt = ax.text(mid.x, mid.y, name, rotation=ang, rotation_mode="anchor", ha="center", va="bottom",
                 fontsize=9, style="italic", family=SERIF, color="#3d6a90", zorder=38,
                 transform=ax.transData + matplotlib.transforms.ScaledTranslation(0, 2 / 72, fig.dpi_scale_trans))
    tt.set_path_effects([matplotlib.patheffects.withStroke(linewidth=2, foreground=PAPER, alpha=0.8)])

# countries / neighbours (spaced capitals, quiet)
for txt_, (lon, lat) in zip(TXT["countries"], [(6.20, 49.86), (6.16, 50.262), (6.72, 50.30), (6.62, 49.80)]):
    e, n = T.transform(lon, lat)
    if X0 < e < X1 and Y0 < n < Y1 and not district.contains(shape({"type": "Point", "coordinates": (e, n)})):
        ax.text(e, n, txt_, ha="center", va="center", fontsize=8.5, color="#9a9284", family=SERIF, zorder=5)

# scale bar and north arrow (inside the map, bottom left)
sx, sy = X0 + 2500, Y0 + 2200
for i in range(5):
    ax.add_patch(Rectangle((sx + i * 2000, sy), 2000, 280, fc=INK if i % 2 == 0 else PAPER, ec=INK, lw=0.6, zorder=50))
for i in (0, 2, 4, 6, 10):
    ax.text(sx + i * 1000, sy + 520, f"{i}" + (" km" if i == 10 else ""), ha="center", va="bottom", fontsize=7.5,
            family=SANS, color=INK, zorder=50)
ax.annotate("", xy=(sx + 600, sy + 3800), xytext=(sx + 600, sy + 1500),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.8", color=INK, lw=1.1), zorder=50)
ax.text(sx + 600, sy + 4000, "N", ha="center", va="bottom", fontsize=10, family=SERIF, color=INK, zorder=50)

# ---------------- legend band
yb = 1 - (top + map_h) / H_IN
fig.text(mx / W_IN, yb - 0.55 / H_IN, TXT["title"], fontsize=31, family=SERIF,
         color=INK, va="top")
fig.text(mx / W_IN, yb - 1.17 / H_IN,
         TXT["sub"].format(n=total),
         fontsize=12.5, family=SERIF, style="italic", color=MUTE, va="top")
gx = [mx, mx + 4.25, mx + 8.4, mx + 12.4]
col_groups = [["fort", "sacred"], ["settle", "burial"], ["econ", "other"]]
y0 = yb - 1.75 / H_IN
for ci, gs in enumerate(col_groups):
    yy = y0
    for g in gs:
        fig.text(gx[ci] / W_IN, yy, TXT["groups"][g].upper(), fontsize=7.6, family=SANS, fontweight="semibold",
                 color=GROUPS[g][1], va="top")
        yy -= 0.24 / H_IN
        for c in [c for c in CLASSES if c[2] == g]:
            lx = (gx[ci] + 0.1) / W_IN
            mk = Line2D([lx], [yy - 0.07 / H_IN], marker=c[3], ms=np.sqrt(c[4]) * 1.05, ls="",
                        mfc=GROUPS[g][1] if c[5] else PAPER, mec=PAPER if c[5] else GROUPS[g][1],
                        mew=0.6 if c[5] else 1.1, transform=fig.transFigure)
            fig.add_artist(mk)
            fig.text((gx[ci] + 0.3) / W_IN, yy, TXT["classes"][c[0]], fontsize=8.6, family=SANS, color=INK, va="top")
            fig.text((gx[ci] + 3.75) / W_IN, yy, f"{len(finds[c[0]])}", fontsize=8.6, family=SANS, color=MUTE,
                     va="top", ha="right")
            yy -= 0.215 / H_IN
        yy -= 0.12 / H_IN
# credits column
cred = TXT["cred"]
fig.text(gx[3] / W_IN, y0, cred, fontsize=6.2, family=SANS, color=MUTE, va="top", linespacing=1.35)

fig.savefig(OUT / (TXT["file"] + ".pdf"), facecolor=PAPER)
fig.savefig(OUT / (TXT["file"] + ".png"), dpi=200, facecolor=PAPER)
print("written", OUT)
