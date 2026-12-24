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
MODE = sys.argv[2] if len(sys.argv) > 2 else "monuments"   # "monuments" or "names"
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
NAMES_TXT = {
    "en": dict(
        file="place_names_bitburg-pruem_A2", title="Names in the Landscape",
        sub="Place-name endings and early monuments of the Eifelkreis Bitburg-Prüm",
        head="Village and town names by ending", finds="Early monuments (Kulturdatenbank)",
        cls=dict(river=("Prüm-, Nims-, Kyll-, Enz-, Sauer-", "Pre-Germanic river names (Kyll < Celbis, Sauer < Sura)"),
                 celt=("-ich, -ig", "Often Gallo-Roman estates in -(i)acum"),
                 latin=("-weiler, -weich", "From Latin villare and vicus"),
                 heim=("-heim", "Early Frankish settlement, 5th–7th c."),
                 ingen=("-ingen", "Early Frankish settlement, 5th–7th c."),
                 dorf=("-dorf, -hausen, -hofen", "Frankish expansion, 7th–9th c."),
                 clear=("-scheid, -rath, -roth, -rod", "Medieval clearing and expansion, 9th–13th c."),
                 none=("other names", "")),
        fgroups=dict(fort="Fortifications", settle="Settlements, find spots", burial="Burials",
                     sacred="Temples and standing stones", econ="Roads and industry", other="Other"),
        ring=("Ringed: origin on record in the Kulturdatenbank, coloured by that\norigin "
              "(Rommersheim: Romairo villa, 721; Bitburg: Celtic Beda)"),
        caveat=("Otherwise endings are a rough guide, not an etymology; some names\nare young (Philippsheim was founded in the 18th century)."),
        extra=("Places: Wohnplatzverzeichnis RLP; farms and mills left out.\n\n")),
    "de": dict(
        file="ortsnamen_bitburg-pruem_A2", title="Namen in der Landschaft",
        sub="Ortsnamen-Endungen und frühe Denkmäler im Eifelkreis Bitburg-Prüm",
        head="Orts- und Stadtnamen nach Endung", finds="Frühe Denkmäler (Kulturdatenbank)",
        cls=dict(river=("Prüm-, Nims-, Kyll-, Enz-, Sauer-", "Vorgermanische Flussnamen (Kyll < Celbis, Sauer < Sura)"),
                 celt=("-ich, -ig", "Oft gallorömische Landgüter auf -(i)acum"),
                 latin=("-weiler, -weich", "Aus lateinisch villare und vicus"),
                 heim=("-heim", "Frühe fränkische Landnahme, 5.–7. Jh."),
                 ingen=("-ingen", "Frühe fränkische Landnahme, 5.–7. Jh."),
                 dorf=("-dorf, -hausen, -hofen", "Fränkischer Landesausbau, 7.–9. Jh."),
                 clear=("-scheid, -rath, -roth, -rod", "Mittelalterliche Rodung und Ausbau, 9.–13. Jh."),
                 none=("übrige Namen", "")),
        fgroups=dict(fort="Wehranlagen", settle="Siedlungen, Fundstellen", burial="Bestattungen",
                     sacred="Tempel und Steinmale", econ="Verkehr und Gewerbe", other="Sonstiges"),
        ring=("Umkreist: Herkunft in der Kulturdatenbank belegt, nach dieser Herkunft\ngefärbt "
              "(Rommersheim: Romairo villa, 721; Bitburg: keltisch Beda)"),
        caveat=("Sonst sind Endungen ein grober Anhaltspunkt, keine Etymologie; manche\nNamen sind jung (Philippsheim entstand im 18. Jahrhundert)."),
        extra=("Orte: Wohnplatzverzeichnis RLP; Höfe und Mühlen ausgelassen.\n\n")),
}[LANG]
NAME_COL = dict(river="#c2500f", celt="#b0275a", latin="#7a3a9a", heim="#0b6b61", ingen="#1f4e9e",
                dorf="#a06b00", clear="#6e4a2e")
NAME_ORDER = ["river", "celt", "latin", "heim", "ingen", "dorf", "clear"]
RIVER_PREFIX = ("Prüm", "Nims", "Kyll", "Sauer", "Our", "Enz")
FACILITY = re.compile(r"mühle|hof$|haus$|bahnhof|forsthaus|jagdhaus|schlo|feriendorf|sägewerk|siedlung|hütte|umspann", re.I)


# Origins stated in the Kulturdatenbank's place-history entries (data/kulturdb/objekte/, cached once):
# they override the ending rule; the map rings these names.  name -> (layer, kulturdb id)
DOCUMENTED = {
    "Rommersheim": ("latin", 1524),   # "Name römischen Ursprungs: Romairo villa (721)"
    "Bitburg": ("celt", 1872),        # "in keltischer Zeit Beda genannt"
    "Pronsfeld": ("river", 9018),     # "Prumizfelt", Feld an der Prüm, römisch-keltischer Begriff
    "Lützkampen": ("latin", 1511),    # "-kampen (von campus, Feld)"
    "Sinspelt": ("latin", 7209),      # römisches Landhaus "Simonis villa"
    "Waxweiler": ("latin", 479),      # früher "Valesvilere"
    "Sefferweich": ("latin", 1683),   # 777 "Wicus", Straßenvicus
    "Sengerich": ("celt", 3222),      # römischer Ursprung, Ortsnamensendung
    "Sevenig": ("celt", 3275),        # keltisch-römischer Ursprung, Ortsnamensendung
    "Winringen": ("ingen", 3215),     # -ingen: fränkische Landnahme
    "Gindorf": ("dorf", 3758),        # fränkische Landnahme, spätes 5. Jh.
    "Dingdorf": ("dorf", 3301),       # während der fränkischen Eroberung entstanden
    "Gondorf": ("dorf", 898),         # -dorf: Landnahmezeit
    "Euscheid": ("clear", 3209),      # -scheid: Rodungsphase 12./13. Jh.
    "Manderscheid": ("clear", 3539),  # -scheid: späte Rodungsphase
    "Kesfeld": ("clear", 3292),       # entstanden in der Rodungsphase des 12. Jh.
}


def name_class(name):
    if name in DOCUMENTED:
        return DOCUMENTED[name][0]
    """Settlement-name layer from the ending (or a river-name prefix); None if no pattern applies."""
    first = name.split()[0]; last = name.split()[-1].split("-")[-1].lower()
    if first.startswith(RIVER_PREFIX) and not first.lower().startswith("ourt"): return "river"
    if re.search(r"(weiler|weiller|weich)$", last): return "latin"
    if re.search(r"(ich|ig)$", last) and not re.search(r"(reich|eich|teich)$", last): return "celt"
    if last.endswith("heim"): return "heim"
    if last.endswith("ingen"): return "ingen"
    if re.search(r"(dorf|hausen|hofen)$", last): return "dorf"
    if re.search(r"(scheid|rath|roth|rod|rode)$", last): return "clear"
    return None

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
    elif MODE == "names" and "," not in name and not FACILITY.search(name) and name_class(name):
        places.append(dict(name=name, e=e, n=n, pop=pop(r), kind="sub"))
if MODE == "names":
    places = [p_ for p_ in places if not re.search(r"umspann|kläranlage|bahnhof", p_["name"], re.I)]
for p_ in places:
    p_["nc"] = (name_class(p_["name"]) if MODE == "names" and p_["kind"] != "ext" and not FACILITY.search(p_["name"])
                else None)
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
    col = GROUPS[c[2]][1] if MODE == "monuments" else ("#2a2723" if c[2] == "fort" else "#6d665c")
    if MODE == "names":
        c = c[:4] + (c[4] * 0.8,) + c[5:]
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
if MODE == "names":
    pk = {"town": 0, "mun": 2, "sub": 3, "ext": 4}


def style(p):
    st = dict(STY[p["kind"]])
    if MODE == "names" and p["kind"] != "ext":
        if p["nc"]:
            st["color"] = NAME_COL[p["nc"]]
            if p["kind"] == "mun": st.update(fontsize=8.2, fontweight="bold")
            if p["kind"] == "sub": st.update(fontsize=6.8)
        else:
            st["color"] = "#8f897e"
            if p["kind"] == "mun": st.update(fontsize=6.6)
            if p["kind"] == "sub": st.update(fontsize=5.4)
    return st
placed = 0
seen = []
for p in sorted(places, key=lambda p: (0 if p.get("nc") else 1, pk[p["kind"]], -p["pop"])) if MODE == "names" else sorted(places, key=lambda p: (pk[p["kind"]], -p["pop"])):
    if any(nm == p["name"] and abs(e - p["e"]) + abs(n - p["n"]) < 3000 for nm, e, n in seen):
        continue
    seen.append((p["name"], p["e"], p["n"]))
    px, py = disp(p["e"], p["n"])
    if not (ax.bbox.x0 + 20 < px < ax.bbox.x1 - 20 and ax.bbox.y0 + 10 < py < ax.bbox.y1 - 10):
        continue
    t = ax.text(p["e"], p["n"], p["name"], zorder=40, **style(p))
    ok = False
    for ha, va, dx, dy in [("left", "center", 4, 0), ("right", "center", -4, 0), ("center", "bottom", 0, 3.5),
                           ("center", "top", 0, -3.5), ("left", "bottom", 3, 2), ("right", "top", -3, -2),
                           ("left", "top", 3, -2), ("right", "bottom", -3, 2), ("left", "center", 7, 0), ("right", "center", -7, 0)]:
        t.set_ha(ha); t.set_va(va)
        kk = 2.0 if MODE == "names" and p["name"] in DOCUMENTED else 1.0   # clear the ring
        t.set_position((p["e"], p["n"])); t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(kk * dx / 72, kk * dy / 72, fig.dpi_scale_trans))
        bb = t.get_window_extent(R).extents
        bb = (bb[0] - 1.5, bb[1] - 1, bb[2] + 1.5, bb[3] + 1)
        if free(bb) and ax.bbox.x0 < bb[0] and bb[2] < ax.bbox.x1:
            ok = True; break
    if not ok and (p["kind"] == "town" or (p.get("nc") and p["kind"] == "mun")):
        t.set_ha("left"); t.set_va("center")     # keep every town and every matched municipality
        t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(4 / 72, 0, fig.dpi_scale_trans))
        bb = t.get_window_extent(R).extents
        ok = True
    if ok:
        taken.append(bb)
        t.set_path_effects([matplotlib.patheffects.withStroke(linewidth=2.2 if p["kind"] != "sub" else 1.6, foreground=PAPER, alpha=0.85)])
        if MODE == "names" and p.get("nc"):
            ax.plot(p["e"], p["n"], "o", ms=DOT[p["kind"]] + 1.6, mfc=NAME_COL[p["nc"]], mec=PAPER, mew=0.7, zorder=39)
            if p["name"] in DOCUMENTED:
                ax.plot(p["e"], p["n"], "o", ms=DOT[p["kind"]] + 7.5, mfc="none", mec=NAME_COL[p["nc"]], mew=1.2, zorder=39)
        else:
            ax.plot(p["e"], p["n"], "o", ms=DOT[p["kind"]], mfc=INK if p["kind"] != "sub" else MUTE, mec=PAPER, mew=0.6, zorder=39)
        p["placed"] = True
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
if MODE == "names":
    N = NAMES_TXT
    fig.text(mx / W_IN, yb - 0.42 / H_IN, N["title"], fontsize=31, family=SERIF, color=INK, va="top")
    fig.text(mx / W_IN, yb - 1.0 / H_IN, N["sub"], fontsize=12.5, family=SERIF, style="italic", color=MUTE, va="top")
    y0 = yb - 1.45 / H_IN
    print("legend band height (in):", round(yb * H_IN, 2))
    counts = {k: len({p["name"] for p in places if p.get("nc") == k and p.get("placed")}) for k in NAME_ORDER}
    fig.text(mx / W_IN, y0, N["head"].upper(), fontsize=7.6, family=SANS, fontweight="semibold", color=INK, va="top")
    cols = [NAME_ORDER[:4], NAME_ORDER[4:]]
    for ci, ks in enumerate(cols):
        yy = y0 - 0.24 / H_IN
        x = mx + ci * 4.35
        for k in ks:
            fig.add_artist(Line2D([(x + 0.1) / W_IN], [yy - 0.075 / H_IN], marker="o", ms=6, ls="", mfc=NAME_COL[k],
                                  mec=PAPER, mew=0.7, transform=fig.transFigure))
            fig.text((x + 0.3) / W_IN, yy, N["cls"][k][0], fontsize=9.4, family=SERIF, fontweight="bold",
                     color=NAME_COL[k], va="top")
            fig.text((x + 3.95) / W_IN, yy, str(counts[k]), fontsize=8.6, family=SANS, color=MUTE, va="top", ha="right")
            fig.text((x + 0.3) / W_IN, yy - 0.19 / H_IN, N["cls"][k][1], fontsize=7.4, family=SANS, color=INK, va="top")
            yy -= 0.4 / H_IN
    # quiet example of an unmatched name
    fig.add_artist(Line2D([(mx + 4.35 + 0.1) / W_IN], [yy - 0.075 / H_IN], marker="o", ms=3.5, ls="", mfc=MUTE,
                          mec=PAPER, mew=0.6, transform=fig.transFigure))
    fig.text((mx + 4.35 + 0.3) / W_IN, yy, N["cls"]["none"][0], fontsize=8.6, family=SERIF, color="#8f897e", va="top")
    y_other = yy
    # finds key
    xf = mx + 8.75
    fig.text(xf / W_IN, y0, N["finds"].upper(), fontsize=7.6, family=SANS, fontweight="semibold", color=INK, va="top")
    yy = y0 - 0.24 / H_IN
    reps = [("fort", "hill"), ("fort", "refuge"), ("settle", "settle"), ("burial", "mound"), ("sacred", "temple"),
            ("econ", "industry"), ("other", "other")]
    for g, key in reps:
        c = next(c for c in CLASSES if c[0] == key)
        col = "#2a2723" if g == "fort" else "#6d665c"
        fig.add_artist(Line2D([(xf + 0.1) / W_IN], [yy - 0.07 / H_IN], marker=c[3], ms=np.sqrt(c[4] * 0.8) * 1.05, ls="",
                              mfc=col if c[5] else PAPER, mec=PAPER if c[5] else col, mew=0.6 if c[5] else 1.1,
                              transform=fig.transFigure))
        lab = TXT["classes"][key] if g == "fort" else N["fgroups"][g]
        n_ = len(finds[key]) if g == "fort" else sum(len(finds[c_[0]]) for c_ in CLASSES if c_[2] == g)
        fig.text((xf + 0.3) / W_IN, yy, lab, fontsize=8.2, family=SANS, color=INK, va="top")
        fig.text((xf + 3.35) / W_IN, yy, str(n_), fontsize=8.2, family=SANS, color=MUTE, va="top", ha="right")
        yy -= 0.205 / H_IN
    yr = y_other - 0.27 / H_IN
    fig.add_artist(Line2D([(mx + 4.35 + 0.1) / W_IN], [yr - 0.075 / H_IN], marker="o", ms=11, ls="", mfc="none",
                          mec=INK, mew=1.1, transform=fig.transFigure))
    fig.add_artist(Line2D([(mx + 4.35 + 0.1) / W_IN], [yr - 0.075 / H_IN], marker="o", ms=4.5, ls="", mfc=INK,
                          mec=PAPER, mew=0.6, transform=fig.transFigure))
    fig.text((mx + 4.35 + 0.3) / W_IN, yr, N["ring"], fontsize=7.2, family=SANS, color=INK, va="top", linespacing=1.35)

    fig.text(xf / W_IN, yy - 0.12 / H_IN, N["caveat"], fontsize=6.6, family=SANS, style="italic",
             color=MUTE, va="top", linespacing=1.35)
    fig.text((mx + 12.4) / W_IN, y0, N["extra"] + TXT["cred"], fontsize=6.2, family=SANS, color=MUTE, va="top",
             linespacing=1.35)
    for f_ in (OUT / (N["file"] + ".pdf"), OUT / (N["file"] + ".png")):
        fig.savefig(f_, facecolor=PAPER, **({"dpi": 200} if f_.suffix == ".png" else {}))
    missed = sorted({p["name"] for p in places if p.get("nc")} - {p["name"] for p in places if p.get("placed")})
    print("written", OUT, "| matched names not placed:", len(missed), missed[:20])
    sys.exit(0)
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
