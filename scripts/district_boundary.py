"""Eifelkreis Bitburg-Prüm outline from the INSPIRE AdministrativeBoundary GML
(LVermGeo RLP, dlm50_au.zip). Polygonizes all boundaries at Kreis level or above
and keeps the face containing Prüm and Bitburg. Writes data/geodata/district.geojson (WGS84)."""
import json, sys
from lxml import etree
from shapely.geometry import LineString, Point, mapping
from shapely.ops import polygonize, unary_union

GML = sys.argv[1] if len(sys.argv) > 1 else "data/geodata/au/dlm50_au.gml"
NS = {"au": "http://inspire.ec.europa.eu/schemas/au/4.0", "gml": "http://www.opengis.net/gml/3.2",
      "xlink": "http://www.w3.org/1999/xlink"}
KEEP = ("1stOrder", "2ndOrder", "3rdOrder", "4thOrder")
lines = []
for _, el in etree.iterparse(GML, tag="{%s}AdministrativeBoundary" % NS["au"], huge_tree=True):
    lv = [n.get("{%s}href" % NS["xlink"]).rsplit("/", 1)[-1] for n in el.findall("au:nationalLevel", NS)]
    if any(l in KEEP for l in lv):
        v = list(map(float, el.find(".//gml:posList", NS).text.split()))
        lines.append(LineString([(v[i + 1], v[i]) for i in range(0, len(v), 2)]))  # lat lon -> lon lat
    el.clear()
print(len(lines), "kreis-level boundary lines")
polys = list(polygonize(unary_union(lines)))
prum, bitburg = Point(6.4214, 50.2077), Point(6.5255, 49.9747)
hit = [p for p in polys if p.contains(prum)]
assert hit and hit[0].contains(bitburg), "district face not found"
d = hit[0].simplify(0.0003)
print("area deg2", d.area, "bounds", d.bounds)
json.dump({"type": "Feature", "properties": {"name": "Eifelkreis Bitburg-Prüm"}, "geometry": mapping(d)},
          open("data/geodata/district.geojson", "w"))
