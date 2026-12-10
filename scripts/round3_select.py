"""Pick round-3 labelling candidates from the v2 CNN list.

Drops sites within 150 m of an earlier label, and sites the OSM layers already explain
(golf course / pitch / quarry within 150 m, railway within 40 m). Writes
output/round3_input.csv with an 'osm' note column for the sheet.
"""
import csv, math, sys

src = "output/cnn_v2_candidates_osm.csv"
rows = list(csv.DictReader(open(src)))
lab = [(float(r["e"]), float(r["n"])) for f in ("labels/round1.csv", "labels/round2.csv")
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
    r["osm"] = "; ".join(notes)
    keep.append(r)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
keep = keep[:n]
with open("output/round3_input.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(keep[0].keys())); w.writeheader(); w.writerows(keep)
print("dropped", dropped, "kept", len(keep), "ranks", keep[0]["rank"], "-", keep[-1]["rank"],
      "p", keep[-1]["p"][:5], "-", keep[0]["p"][:5])
