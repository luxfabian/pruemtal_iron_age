"""Descriptive names for report sites from the OpenStreetMap exports in data/osm.

OSM place points were not exported, so the gazetteer is built from what is there:
  villages   building address tags (addr:suburb, else addr:city), clustered in space;
             a cluster of 8 or more buildings counts as a village at its centre
  hamlets    addr:place, place=farm/hamlet/isolated_dwelling, named residential land
  landmarks  named tracks, paths, streams and heritage features within 350 m
Each site gets: name ("1.2 km NE of Weinsfeld"), place details and a nearby landmark.
Usage: python scripts/site_names.py [output/report/sites.json]
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage

T = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
STREETS = ("straße", "strasse", "weg", "gasse", "platz", "ring", "allee", "pfad", "hof")


def features():
    for f in sorted(Path("data/osm").glob("*.geojson")):
        for x in json.loads(f.read_text())["features"]:
            yield x["properties"], x["geometry"]


def pts(g):
    c = g["coordinates"]
    flat = lambda c: [c] if isinstance(c[0], (int, float)) else [q for y in c for q in flat(y)]
    xy = np.array(flat(c), float)
    x, y = T.transform(xy[:, 0], xy[:, 1])
    return np.column_stack([x, y])


def gazetteer():
    bld = defaultdict(list); hamlets = []; marks = []
    for p, g in features():
        if not g or not g.get("coordinates"):
            continue
        P = pts(g)
        if "building" in p and (p.get("addr:suburb") or p.get("addr:city")):
            name = p.get("addr:suburb") or p["addr:city"]
            name = name.split(",")[0].strip()
            bld[name].append(P.mean(0))
        nm = p.get("addr:place") or (p.get("name") if p.get("place") in ("farm", "hamlet", "isolated_dwelling", "locality")
                                     or p.get("landuse") == "residential" else None)
        if nm:
            hamlets.append((nm, P.mean(0)))
        if p.get("name") and (p.get("highway") in ("track", "path", "footway", "bridleway") or "waterway" in p
                              or "historic" in p) and not p["name"].lower().endswith(STREETS):
            for q in P[:: max(1, len(P) // 40)]:
                marks.append((p["name"], q))
    villages = []
    for name, P in bld.items():
        P = np.array(P)
        # spatial clusters: buildings within ~250 m of each other
        key = np.floor(P / 250).astype(int)
        k0 = key.min(0); grid = np.zeros(tuple(key.max(0) - k0 + 1), bool)
        grid[tuple((key - k0).T)] = True
        lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
        ids = lab[tuple((key - k0).T)]
        for i in range(1, n + 1):
            m = ids == i
            if m.sum() >= 8:
                villages.append((name, P[m].mean(0), int(m.sum())))
    # hamlet names repeated on several buildings: one point each
    hm = defaultdict(list)
    for nm, q in hamlets:
        hm[nm].append(q)
    hamlets = [(nm, np.mean(v, 0)) for nm, v in hm.items()]
    return villages, hamlets, marks


def rel(e, n, q):
    de, dn = e - q[0], n - q[1]
    d = math.hypot(de, dn)
    return d, DIRS[int((math.degrees(math.atan2(de, dn)) % 360 + 11.25) // 22.5) % 16]


def fmt(d):
    return f"{d / 1000:.1f} km" if d >= 1000 else f"{int(round(d, -1))} m"


def describe(e, n, G):
    villages, hamlets, marks = G
    v = min(villages, key=lambda v: math.hypot(e - v[1][0], n - v[1][1]))
    dv, dirv = rel(e, n, v[1])
    name = f"{fmt(dv)} {dirv} of {v[0]}" if dv > 400 else f"edge of {v[0]}"
    h = min(hamlets, key=lambda h: math.hypot(e - h[1][0], n - h[1][1])) if hamlets else None
    near = ""
    if h:
        dh, dirh = rel(e, n, h[1])
        if dh < min(dv, 1200) and h[0] != v[0]:
            near = f"{fmt(dh)} {dirh} of {h[0]}"
    lm = ""
    if marks:
        d = [(math.hypot(e - q[0], n - q[1]), nm) for nm, q in marks]
        dm, nm = min(d)
        if dm < 350:
            lm = nm
    return dict(place_name=name, village=v[0], village_km=round(dv / 1000, 1), village_dir=dirv,
                hamlet=near, landmark=lm)


def main(path="output/report/sites.json"):
    G = gazetteer()
    print(f"{len(G[0])} village clusters, {len(G[1])} hamlets and farms, {len(G[2])} landmark points")
    d = json.load(open(path))
    for s in d["sites"]:
        s.update(describe(s["e"], s["n_utm"], G))
        print(f"{s['n']:>2} {s['place_name']:32s} {s['hamlet']:32s} {s['landmark']}")
    json.dump(d, open(path, "w"))


if __name__ == "__main__":
    main(*sys.argv[1:2])
