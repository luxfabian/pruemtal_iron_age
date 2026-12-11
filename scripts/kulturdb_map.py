"""Two maps from the early-epoch (prehistory .. Celtic/Roman) objects of the Kulturdatenbank Region Trier:
  1. the whole Eifelkreis Bitburg-Prüm (heritage atlas, filters, register);
  2. the 20 x 20 km survey area around Prüm, with the model's 50 sites (cross-check).

Inputs (all local, fetched once):
  data/kulturdb/epoche_*.geojson   kulturdb API v1 /objekte.geojson, landkreis + epoche filters
  data/geodata/basemap.json        scripts/basemap_vectors.py (district, rivers, municipalities)
  output/report/sites.json         scripts/site_report.py
Output: output/kulturdb_map/index.html (single file; the base is drawn as SVG in the page)
"""
import glob, json, sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pruemtal import aoi  # noqa: E402

DST = Path("output/kulturdb_map"); DST.mkdir(parents=True, exist_ok=True)
T = Transformer.from_crs(4326, 25832, always_xy=True)
FORT_TYPES = {"Ringwälle", "Naturfestungen", "Spornburgen", "Abschnittswälle", "Schanzen", "Höhenrandburgen"}
EPOCHS = ["Vor- / Frühgeschichte", "Urnenfelderzeit", "Hunsrück-Eifel-Kultur", "Eisenzeit", "La-Tène-Zeit",
          "Kelten- / Römerzeit"]
base = json.load(open("data/geodata/basemap.json"))
AX0, AY0, AX1, AY1 = aoi.aoi_bounds()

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
                     ep=EPOCHS.index(p["epoche"]), z=p["zeit"] or "", u=p["url"], g=grp, xy=[round(e), round(n)],
                     hill=art in FORT_TYPES, inaoi=bool(AX0 <= e <= AX1 and AY0 <= n <= AY1)))
    P.append((e, n))
P = np.array(P)

rep = json.load(open("output/report/sites.json"))
sites = []
for s in rep["sites"]:
    dd = np.hypot(P[:, 0] - s["e"], P[:, 1] - s["n_utm"]); j = int(dd.argmin())
    sites.append(dict(rank=s["rank"], p=s["p"], name=s["name"] or s["place_name"][:1].upper() + s["place_name"][1:],
                      label=s["label"], xy=[s["e"], s["n_utm"]],
                      near=dict(i=j, d=int(round(dd[j]))) if dd[j] < 600 else None))
aoi_forts = []
for i, o in enumerate(objs):
    if o["inaoi"] and o["g"] == "fort":
        dd = np.hypot(np.array([s["xy"][0] for s in sites]) - P[i, 0], np.array([s["xy"][1] for s in sites]) - P[i, 1])
        k = int(dd.argmin())
        aoi_forts.append(dict(i=i, rank=sites[k]["rank"], p=sites[k]["p"], d=int(round(dd[k]))))
data = dict(objs=objs, sites=sites, epochs=EPOCHS, base=base, aoi=[AX0, AY0, AX1, AY1],
            n_aoi=sum(o["inaoi"] for o in objs), aoi_forts=aoi_forts)

html = Path("pruemtal/kulturdb_map.html").read_text()
(DST / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
(DST / "base.jpg").unlink(missing_ok=True)
print(f"{len(objs)} objects, {data['n_aoi']} in the survey area, {len(aoi_forts)} fortification entries there")
