"""Cross-check candidates with OpenStreetMap (© OpenStreetMap contributors, ODbL).

Downloads, via the Overpass API, everything near the AOI that can explain a
candidate: archaeological sites / castles / forts (possible positives), military
remains incl. Westwall, quarries, roads/tracks and railways (known false-positive
sources). Each candidate gets the nearest feature of each class.

    python -m pruemtal.osm            # read data/osm/rlp.osm.pbf (Geofabrik) and annotate

Source: the Geofabrik Rheinland-Pfalz extract (download.geofabrik.de) if present,
otherwise the Overpass API.
"""
from __future__ import annotations

import csv
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer

from . import aoi

ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.private.coffee/api/interpreter"]
CACHE = Path("data/osm")
UA = "pruemtal-iron-age research script (archaeological LiDAR prospection)"

QUERIES = {
    "heritage": """
      nwr["historic"~"^(archaeological_site|castle|fort|ruins|citywalls|tumulus|earthworks)$"]({bb});
      nwr["site_type"~"fortification|hillfort|ringwall"]({bb});
      nwr["fortification_type"]({bb});
      nwr["name"~"([Rr]ingwall|[Bb]urgring|[Ww]allburg|[Ss]chanze|[Aa]ltburg|[Bb]urgwall|[Kk]eltisch)"]({bb});
    """,
    "military": """
      nwr["military"]({bb});
      nwr["historic"~"bunker|battlefield|tank_trap|memorial"]({bb});
      nwr["barrier"~"tank_trap|dragons_teeth"]({bb});
      nwr["bunker_type"]({bb});
    """,
    "quarry": """
      nwr["landuse"="quarry"]({bb});
      nwr["man_made"~"mineshaft|adit|spoil_heap"]({bb});
      nwr["historic"="mine"]({bb});
    """,
    "road": """way["highway"]({bb});""",
    "built": """way["building"]({bb}); way["landuse"~"^(residential|industrial|commercial|retail|farmyard|cemetery|allotments|construction)$"]({bb});""",
    "railway": """way["railway"]({bb});""",
}


def bbox(margin_m=1500):
    x0, y0, x1, y1 = aoi.aoi_bounds()
    t = Transformer.from_crs(aoi.CRS, "EPSG:4326", always_xy=True)
    lons, lats = t.transform([x0 - margin_m, x1 + margin_m, x0 - margin_m, x1 + margin_m],
                             [y0 - margin_m, y0 - margin_m, y1 + margin_m, y1 + margin_m])
    return f"{min(lats):.5f},{min(lons):.5f},{max(lats):.5f},{max(lons):.5f}"


def fetch(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = f"[out:json][timeout:180];({QUERIES[name].format(bb=bbox())});out tags geom;"
    last = None
    for ep in ENDPOINTS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(ep, data=urllib.parse.urlencode({"data": q}).encode(),
                                             headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=240) as r:
                    d = json.loads(r.read())
                f.write_text(json.dumps(d))
                return d
            except Exception as exc:
                last = exc
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Overpass failed for {name}: {last}")


_to_utm = Transformer.from_crs("EPSG:4326", aoi.CRS, always_xy=True)


def element_points(el):
    """All vertices (UTM) of an element; nodes give one point."""
    if el["type"] == "node":
        pts = [(el["lon"], el["lat"])]
    elif "geometry" in el:
        pts = [(g["lon"], g["lat"]) for g in el["geometry"] if g]
    elif "members" in el:
        pts = [(g["lon"], g["lat"]) for m in el["members"] for g in m.get("geometry", []) if g]
    else:
        pts = []
    if not pts:
        return np.zeros((0, 2))
    x, y = _to_utm.transform(*zip(*pts))
    return np.column_stack([x, y])


def densify(p, step=10.0):
    """Points every `step` m along a polyline, so distances to long ways are right."""
    if len(p) < 2:
        return p
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.hypot(*(b - a)) / step))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def describe(tags):
    keys = ("name", "historic", "site_type", "fortification_type", "military", "bunker_type",
            "barrier", "landuse", "leisure", "highway", "railway", "tracktype")
    return "; ".join(f"{k}={tags[k]}" for k in keys if k in tags)


PBF = CACHE / "rlp.osm.pbf"


GEOJSON = CACHE / "overpass_turbo_export.geojson"


def read_geojson(paths):
    """overpass-turbo GeoJSON exports (every *.geojson in data/osm), split into layers like the Overpass queries."""
    feats, seen = [], set()
    for path in ([paths] if isinstance(paths, (str, Path)) else paths):
        for f in json.loads(Path(path).read_text()).get("features", []):
            fid = (f.get("properties") or {}).get("@id") or f.get("id")
            if fid and fid in seen:
                continue
            seen.add(fid); feats.append(f)
    out = {k: [] for k in QUERIES}
    for i, f in enumerate(feats):
        props = f.get("properties", {})
        tags = props.get("tags", props)
        tags = {k: v for k, v in tags.items() if isinstance(v, str) and not k.startswith("@")}
        k = classify(tags)
        if not k:
            continue
        g = f.get("geometry") or {}
        def flat(c):
            if c and isinstance(c[0], (int, float)):
                return [c]
            return [q for x in c for q in flat(x)]
        coords = flat(g.get("coordinates", []))
        if not coords:
            continue
        fid = props.get("@id") or f.get("id") or f"feature/{i}"
        out[k].append(dict(type="way" if len(coords) > 1 else "node", id=str(fid).split("/")[-1],
                           geometry=[dict(lon=c[0], lat=c[1]) for c in coords],
                           **({"lon": coords[0][0], "lat": coords[0][1]} if len(coords) == 1 else {}),
                           tags=tags))
    return {k: {"elements": v} for k, v in out.items()}


RAW = CACHE / "overpass_export.json"


def read_raw(path):
    """A raw Overpass JSON answer (e.g. the query URL opened in a browser), split into layers."""
    d = json.loads(Path(path).read_text())
    out = {k: [] for k in QUERIES}
    for el in d.get("elements", []):
        k = classify(el.get("tags", {}))
        if k:
            out[k].append(el)
    return {k: {"elements": v} for k, v in out.items()}


BUILT_LANDUSE = ("residential", "industrial", "commercial", "retail", "farmyard", "cemetery",
                 "allotments", "construction")


def classify(tags):
    """Layer a tagged OSM object belongs to, or None (mirrors QUERIES)."""
    g = tags.get
    import re
    if (g("historic") in ("archaeological_site", "castle", "fort", "ruins", "citywalls", "tumulus", "earthworks")
            or re.search("fortification|hillfort|ringwall", g("site_type", "")) or "fortification_type" in tags
            or (re.search("[Rr]ingwall|[Bb]urgring|[Ww]allburg|[Ss]chanze|[Aa]ltburg|[Bb]urgwall|[Kk]eltisch", g("name", ""))
                # a name alone only counts on objects that are not streets, streams, places or businesses
                and not any(k in tags for k in ("highway", "waterway", "place", "tourism", "amenity", "shop", "building")))):
        return "heritage"
    if ("military" in tags or re.search("bunker|battlefield|tank_trap", g("historic", ""))
            or g("barrier") in ("tank_trap", "dragons_teeth") or "bunker_type" in tags):
        return "military"
    if (g("landuse") in ("quarry", "landfill") or g("leisure") in ("golf_course", "pitch", "stadium")
            or g("man_made") in ("mineshaft", "adit", "spoil_heap") or g("historic") == "mine"):
        return "quarry"
    if "building" in tags or g("landuse") in BUILT_LANDUSE:
        return "built"
    if "railway" in tags:
        return "railway"
    if "highway" in tags:
        return "road"
    return None


def read_pbf():
    """Elements in the AOI (+ margin) from the Geofabrik extract, in Overpass-like dicts."""
    import osmium
    lat0, lon0, lat1, lon1 = map(float, bbox().split(","))
    inside = lambda lon, lat: lat0 <= lat <= lat1 and lon0 <= lon <= lon1
    out = {k: [] for k in QUERIES}

    class H(osmium.SimpleHandler):
        def node(self, n):
            if n.tags and inside(n.location.lon, n.location.lat):
                t = dict(n.tags); k = classify(t)
                if k:
                    out[k].append(dict(type="node", id=n.id, lon=n.location.lon, lat=n.location.lat, tags=t))

        def way(self, w):
            if not w.tags:
                return
            t = dict(w.tags); k = classify(t)
            if not k:
                return
            try:
                geom = [dict(lon=nd.location.lon, lat=nd.location.lat) for nd in w.nodes]
            except osmium.InvalidLocationError:
                return
            if any(inside(g["lon"], g["lat"]) for g in geom):
                out[k].append(dict(type="way", id=w.id, geometry=geom, tags=t))

    H().apply_file(str(PBF), locations=True)
    return {k: {"elements": v} for k, v in out.items()}


def load_layers():
    layers = {}
    exports = sorted(CACHE.glob("*.geojson"))
    pbf = (read_geojson(exports) if exports else read_raw(RAW) if RAW.exists()
           else read_pbf() if PBF.exists() else None)
    for name in QUERIES:
        if pbf is None:
            d = fetch(name)
        elif name == "road" and not pbf[name]["elements"]:
            d = {"elements": []}          # roads are not in the turbo export
        else:
            d = pbf[name]
        pts, ids = [], []
        feats = []
        for el in d.get("elements", []):
            p = element_points(el)
            if len(p) == 0:
                continue
            if el["type"] != "node" and name in ("road", "railway"):
                p = densify(p)
            feats.append(dict(id=f"{el['type']}/{el['id']}", tags=el.get("tags", {}), pts=p))
            pts.append(p); ids += [len(feats) - 1] * len(p)
        layers[name] = (feats, np.vstack(pts) if pts else np.zeros((0, 2)), np.array(ids, int))
        print(f"  {name}: {len(feats)} features", flush=True)
    return layers


def nearest(layer, e, n):
    feats, P, ids = layer
    if len(P) == 0:
        return math.inf, None
    d = np.hypot(P[:, 0] - e, P[:, 1] - n)
    i = int(d.argmin())
    return float(d[i]), feats[ids[i]]


MAJOR_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
               "service", "living_street", "motorway_link", "trunk_link", "primary_link",
               "secondary_link", "tertiary_link")


class Context:
    """Modern-use measures around a point from the road and built layers, for ruling candidates out."""

    def __init__(self, layers):
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        rf, rp, ri = layers["road"]
        major = np.array([rf[i]["tags"].get("highway") in MAJOR_ROADS for i in ri], bool)
        self.road_major, self.road_minor = rp[major], rp[~major]
        bf = layers["built"][0]
        self.buildings = np.array([f["pts"].mean(0) for f in bf if "building" in f["tags"]]).reshape(-1, 2)
        polys = [Polygon(f["pts"]) for f in bf
                 if "building" not in f["tags"] and len(f["pts"]) >= 4]
        self.polys = [q if q.is_valid else q.buffer(0) for q in polys]
        self.tree = STRtree(self.polys) if self.polys else None

    def __call__(self, e, n, r_road=80.0, r_bld=100.0):
        from shapely.geometry import Point
        cnt = lambda P, r: int((np.hypot(P[:, 0] - e, P[:, 1] - n) < r).sum()) if len(P) else 0
        inside = 0
        if self.tree is not None:
            pt = Point(e, n)
            inside = int(any(self.polys[i].contains(pt) for i in self.tree.query(pt)))
        return {"road_major_m": cnt(self.road_major, r_road) * 10,   # densified every 10 m
                "road_minor_m": cnt(self.road_minor, r_road) * 10,
                "buildings": cnt(self.buildings, r_bld), "in_built_area": inside}


def ruled_out(c):
    """Modern use that rules a candidate out, from Context measures. Calibrated on rounds 1-3
    (210 labels): removes 46/191 'no' sites and none of the 5 fort / 14 possible sites (closest
    possible: 120 m of major road)."""
    why = []
    if c["in_built_area"]:
        why.append("built-up area")
    if c["buildings"] >= 3:
        why.append(f"{c['buildings']} buildings")
    if c["road_major_m"] >= 150:
        why.append(f"{c['road_major_m']} m road")
    return ", ".join(why)


def annotate(csv_in, csv_out, layers, radius=250.0):
    rows = list(csv.DictReader(open(csv_in)))
    ctx = Context(layers)
    for r in rows:
        e, n = float(r["e"]), float(r["n"])
        c = ctx(e, n); r.update(c); r["ruled_out"] = ruled_out(c)
        for name in QUERIES:
            d, f = nearest(layers[name], e, n)
            r[f"osm_{name}_m"] = round(d) if d < math.inf else ""
            r[f"osm_{name}"] = describe(f["tags"]) if (f and d <= radius) else ""
    with open(csv_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


def main(csv_in="output/cnn_v2_candidates.csv"):
    print("Overpass bbox", bbox(), flush=True)
    layers = load_layers()
    heritage = layers["heritage"][0]
    print("\nmapped heritage features in the AOI (centroid, description):")
    for f in heritage:
        c = f["pts"].mean(0)
        print(f"  E {c[0]:.0f} N {c[1]:.0f}  {f['id']}  {describe(f['tags'])}")
    csv_out = csv_in.replace(".csv", "_osm.csv")
    rows = annotate(csv_in, csv_out, layers)
    print(f"\nannotated {len(rows)} CNN candidates -> {csv_out}")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
