"""Final candidate list: v4 CNN peaks with every label round and the OSM checks merged in.

Writes output/final_candidates.csv and .geojson (EPSG:4326), keeping sites that are labelled
fort/possible, or unlabelled and not explained by OSM (modern use, golf/pitch, quarry, railway).
"""
import csv, json, math
from pathlib import Path

rows = list(csv.DictReader(open("output/cnn_v4_candidates_osm.csv")))
lab = [(float(r["e"]), float(r["n"]), r["label"], f"{f.stem} #{r['rank']}", r["note"])
       for f in sorted(Path("labels").glob("round*.csv")) for r in csv.DictReader(open(f))]
out = []
for r in rows:
    e, n = float(r["e"]), float(r["n"])
    near = [l for l in lab if math.hypot(l[0] - e, l[1] - n) < 150]
    label = ("fort" if any(l[2] == "fort" for l in near) else "possible" if any(l[2] == "possible" for l in near)
             else "no" if near else "")
    osm_hit = r["ruled_out"] or ("" if not r["osm_quarry"] or float(r["osm_quarry_m"]) > 150 else r["osm_quarry"]) \
        or ("" if not r["osm_railway"] or float(r["osm_railway_m"]) > 40 else r["osm_railway"])
    if label == "no" or (not label and osm_hit):
        continue
    out.append(dict(rank=r["rank"], p=r["p"], lat=r["lat"], lon=r["lon"], e=r["e"], n=r["n"],
                    forest=r["canopy_frac"], label=label or "unlabelled",
                    seen_as="; ".join(l[3] for l in near), osm_heritage=r["osm_heritage"],
                    note="; ".join(l[4] for l in near if l[4])))
with open("output/final_candidates.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(out[0].keys())); w.writeheader(); w.writerows(out)
gj = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(o["lon"]), float(o["lat"])]},
     "properties": o} for o in out]}
Path("output/final_candidates.geojson").write_text(json.dumps(gj))
print(len(out), "sites:", {k: sum(o["label"] == k for o in out) for k in ("fort", "possible", "unlabelled")})
