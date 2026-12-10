"""Render a labelling sheet for ring candidates: one 3-panel image per candidate
(hillshade + local relief at 400 m, context at 1.6 km) and a JSON list.

    python -m pruemtal.labelsheet --top 80 --random 20 --out output/labelsheet
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import mosaic, terrain

CREDIT = "DGM1 © GeoBasis-DE / LVermGeoRP 2025, dl-de/by-2-0"


def render(c, path, half=200, ctx_half=800):
    e, n = float(c["e"]), float(c["n"])
    z, _ = mosaic.read_window("dgm1", (e - half, n - half, e + half, n + half))
    z = mosaic.fill_nan(z)
    zc, _ = mosaic.read_window("dgm1", (e - ctx_half, n - ctx_half, e + ctx_half, n + ctx_half))
    zc = mosaic.fill_nan(zc)[::4, ::4]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.15), dpi=100)
    ext = (-half, half, -half, half)
    ax[0].imshow(terrain.multi_hillshade(z, 1.0), cmap="gray", extent=ext)
    ax[1].imshow(terrain.local_relief(z, 15, 1.0), cmap="RdBu_r", vmin=-1, vmax=1, extent=ext)
    r = float(c.get("radius_med_m") or 0)
    for a in ax[:2]:
        if r > 0:
            a.add_patch(plt.Circle((0, 0), r, fill=False, color="#ffb000", lw=1.2, ls="--"))
        else:  # window centre only
            a.plot([0], [0], "+", color="#ffb000", ms=14, mew=1.5)
        a.plot([half - 120, half - 20], [-half + 18] * 2, color="#ffb000", lw=3)
        a.text(half - 70, -half + 26, "100 m", color="#ffb000", ha="center", va="bottom", fontsize=9)
    ax[2].imshow(terrain.multi_hillshade(zc, 4.0), cmap="gray", extent=(-ctx_half, ctx_half, -ctx_half, ctx_half))
    ax[2].add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, color="#ffb000", lw=1.5))
    for a, t in zip(ax, ("hillshade 400 m", "local relief ±1 m", "context 1.6 km")):
        a.set_xticks([]); a.set_yticks([])
        a.text(0.01, 0.99, t, transform=a.transAxes, va="top", fontsize=9, color="k",
               bbox=dict(fc="white", ec="none", alpha=.75, pad=2))
    fig.text(0.995, 0.005, CREDIT, ha="right", va="bottom", fontsize=7, color="#555")
    fig.subplots_adjust(0.003, 0.03, 0.997, 0.997, 0.01, 0)
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 78})
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="output/ring_candidates.csv")
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--random", type=int, default=20)
    ap.add_argument("--random-from", type=int, default=800)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="output/labelsheet")
    ap.add_argument("--skip-labelled", action="store_true",
                    help="drop rows whose 'labelled' column is set (already reviewed)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv)))
    if a.skip_labelled:
        rows = [r for r in rows if not r.get("labelled")]
    sel = rows[:a.top]
    rng = np.random.default_rng(a.seed)
    pool = rows[a.top:a.random_from]
    if a.random and pool:
        sel += [pool[i] for i in sorted(rng.choice(len(pool), min(a.random, len(pool)), replace=False))]
    out = Path(a.out); (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for i, c in enumerate(sel, 1):
        cid = f"r{c['rank']}"
        render(c, out / "img" / f"{cid}.jpg")
        items.append({"id": cid, "rank": int(c["rank"]), "score": float(c.get("score") or c.get("p")),
                      "lat": float(c["lat"]), "lon": float(c["lon"]), "e": float(c["e"]), "n": float(c["n"]),
                      "radius_m": float(c.get("radius_med_m") or 0), "area_ha": float(c.get("area_ha") or 0),
                      "canopy": float(c["canopy_frac"]), "img": f"img/{cid}.jpg", "osm": c.get("osm", "")})
        if i % 10 == 0:
            print(i, flush=True)
    (out / "candidates.json").write_text(json.dumps(items))
    print("wrote", len(items))


if __name__ == "__main__":
    main()
