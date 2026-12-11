"""Plain vector base for the kulturdb maps: district outline, main rivers, municipalities.
Sources (LVermGeo RLP open data, dl-de/by-2-0), all under data/geodata/:
  district.geojson                  scripts/district_boundary.py
  dlm/DLM_RP_gew01l.shp             Basis-DLM watercourse axes (needs `pip install pyshp`)
  wohnplatz/WOHNPLATZ_RP_wohnplcsv.CSV   Wohnplatzverzeichnis (municipalities, inhabitants, UTM)
Writes data/geodata/basemap.json in EPSG:25832 metres."""
import csv, io, json

import shapefile
from pyproj import Transformer
from shapely.geometry import LineString, shape
from shapely.ops import linemerge, transform as sh_transform

G = "data/geodata/"
T = Transformer.from_crs(4326, 25832, always_xy=True)
district = sh_transform(T.transform, shape(json.load(open(G + "district.geojson"))["geometry"]))
area = district.buffer(3000)
RIVERS = ("Prüm", "Nims", "Enz", "Our", "Kyll", "Irsen")

r = shapefile.Reader(G + "dlm/DLM_RP_gew01l.shp", encoding="utf-8")
parts = {k: [] for k in RIVERS}
for sr in r.iterShapeRecords(fields=["NAM"]):
    if sr.record[0] in parts:
        ln = LineString(sr.shape.points)
        if ln.intersects(area):
            parts[sr.record[0]].append(ln)
rivers = []
for name, ls in parts.items():
    m = linemerge(ls).intersection(area).simplify(40)
    for g in getattr(m, "geoms", [m]):
        if g.length > 500:
            rivers.append(dict(name=name, xy=[[round(x), round(y)] for x, y in g.coords]))

txt = open(G + "wohnplatz/WOHNPLATZ_RP_wohnplcsv.CSV", encoding="latin1").read()
towns = []
for row in csv.DictReader(io.StringIO(txt), delimiter=";"):
    if "Bitburg" in (row["Landkreis"] or "") and not row["WpNr"]:
        name = row["Gemeinde_Gemeindeteile"].replace(", Stadt", "")
        towns.append(dict(name=name, pop=int(row["Einwohner_30_06_2025"] or 0),
                          xy=[int(row["UTM_Rechtswert"]) - 32_000_000, int(row["UTM_Hochwert"])]))
polys = district.geoms if district.geom_type == "MultiPolygon" else [district]
out = dict(district=[[[round(x), round(y)] for x, y in p.exterior.coords] for p in polys],
           bounds=[round(v) for v in district.bounds], rivers=rivers, towns=towns)
json.dump(out, open(G + "basemap.json", "w"))
print(len(rivers), "river lines,", len(towns), "municipalities")
