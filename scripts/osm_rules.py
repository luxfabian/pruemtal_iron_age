import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
"""Check OSM modern-use measures against all labels, to choose safe rule-out thresholds.

Prints, per label and reason, how much mapped road and how many buildings lie around each
labelled site, and what a candidate rule would remove (it must never remove a fort or possible).
"""
import csv, collections
from pathlib import Path
from pruemtal import osm

layers = osm.load_layers()
ctx = osm.Context(layers)
rows = []
for f in sorted(Path("labels").glob("round*.csv")):
    for r in csv.DictReader(open(f)):
        r.update(ctx(float(r["e"]), float(r["n"]))); r["round"] = f.stem; rows.append(r)

def show(group, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    for k, rs in sorted(g.items()):
        med = lambda c: sorted(x[c] for x in rs)[len(rs) // 2]
        print(f"  {k:24s} n={len(rs):3d}  major road m (median) {med('road_major_m'):4d}  "
              f"minor m {med('road_minor_m'):4d}  buildings {med('buildings'):3d}  "
              f"in built area {sum(x['in_built_area'] for x in rs)}")

print("by label"); show(rows, lambda r: r["label"])
print("by reason (label no)"); show(rows, lambda r: r["label"] if r["label"] != "no" else "no/" + (r["reasons"].split(";")[0] or "-"))
print("\nforts and possibles:")
for r in rows:
    if r["label"] != "no":
        print(f"  {r['round']} #{r['rank']:>4} {r['label']:8s} major {r['road_major_m']:4d} m  minor {r['road_minor_m']:4d} m  "
              f"buildings {r['buildings']:3d}  in built {r['in_built_area']}")

rule = lambda r: bool(osm.ruled_out(r))
hit = collections.Counter((r["label"], (r["reasons"].split(";")[0] or "-")) for r in rows if rule(r))
print("\nrule (in built area, or >=3 buildings within 100 m, or >=150 m of major road within 80 m) removes:")
for k, v in hit.most_common():
    print("  ", k, v)
