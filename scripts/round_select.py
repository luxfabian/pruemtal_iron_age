"""Pick the next round's labelling candidates from a CNN list annotated by pruemtal.osm.

Usage: python scripts/round_select.py output/cnn_v3_candidates_osm.csv 50 output/round4_input.csv

Drops sites within 150 m of an earlier label, and sites the OSM layers already explain
(golf course / pitch / quarry within 150 m, railway within 40 m). Writes
the selection with an 'osm' note column for the sheet. Also drops sites ruled out by
mapped modern use (see pruemtal.osm.ruled_out).
"""
import csv, math, sys

from pathlib import Path
src = sys.argv[1] if len(sys.argv) > 1 else "output/cnn_v3_candidates_osm.csv"
dst = sys.argv[3] if len(sys.argv) > 3 else "output/round_input.csv"
rows = list(csv.DictReader(open(src)))
lab = [(float(r["e"]), float(r["n"])) for f in sorted(Path("labels").glob("round*.csv"))
       for r in csv.DictReader(open(f))]
limit = {"quarry": 150, "railway": 40}
keep, dropped = [], {"labelled": 0, "osm": 0}
for r in rows:
    e, n = float(r["e"]), float(r["n"])
    if min(math.hypot(e - a, n - b) for a, b in lab) < 150:
        dropped["labelled"] += 1; continue
    if r.get("ruled_out") or any(r[f"osm_{k}_m"] and float(r[f"osm_{k}_m"]) <= m for k, m in limit.items()):
        dropped["osm"] += 1; continue
    notes = [f"{k}: {r['osm_' + k]} ({r['osm_' + k + '_m']} m)"
             for k in ("heritage", "military", "quarry", "railway") if r["osm_" + k]]
    if r.get("road_major_m") is not None:
        notes.append(f"within 80 m: {r['road_major_m']} m road, {r['road_minor_m']} m track/path; "
                     f"{r['buildings']} buildings within 100 m")
    r["osm"] = "; ".join(notes)
    keep.append(r)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
keep = keep[:n]
with open(dst, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(keep[0].keys())); w.writeheader(); w.writerows(keep)
print("dropped", dropped, "kept", len(keep), "ranks", keep[0]["rank"], "-", keep[-1]["rank"],
      "p", keep[-1]["p"][:5], "-", keep[0]["p"][:5])
