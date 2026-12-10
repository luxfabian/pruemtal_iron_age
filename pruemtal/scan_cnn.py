"""Apply the trained ring-wall CNN to the whole AOI.

Windows of 320 m every STRIDE_M on elevated ground (TPI > 0) get one forward pass;
the best windows are re-scored with the 4-rotation average used in evaluation,
then peaks closer than NMS_M are merged.

    python -m pruemtal.scan_cnn          -> output/cnn_candidates.csv / .geojson
"""
from __future__ import annotations

import csv
import json
import math
import time

import numpy as np
import torch

from . import synth, terrain
from .detect import OUT, PX, Params, load_inputs, to_lonlat
from .train import MODEL_DIR, Net, predict

STRIDE_M = 48.0
NMS_M = 150.0
RESCORE = 500


def main(model_path=None, tag=""):
    t0 = time.time()
    torch.set_num_threads(4)
    z, nod, canopy, tr = load_inputs(OUT / "cache")
    p = Params()
    tpi = terrain.gauss(z, 8, PX) - terrain.gauss(z, p.tpi_outer_m, PX)
    k = int(STRIDE_M / PX)
    h = synth.PATCH // 2 + synth.MARGIN
    rr, cc = np.mgrid[h:z.shape[0] - h:k, h:z.shape[1] - h:k]
    rr, cc = rr.ravel(), cc.ravel()
    keep = (tpi[rr, cc] > 0) & ~nod[rr, cc]
    rr, cc = rr[keep], cc[keep]
    print(f"{len(rr):,} windows", flush=True)
    model = Net()
    model.load_state_dict(torch.load(model_path or MODEL_DIR / "ringnet.pt"))
    model.eval()
    probs = np.zeros(len(rr), np.float32)
    bs = 256
    with torch.no_grad():
        for i in range(0, len(rr), bs):
            X = np.stack([synth.negative(z, r, c) for r, c in zip(rr[i:i + bs], cc[i:i + bs])])
            probs[i:i + bs] = torch.sigmoid(model(torch.from_numpy(X.astype(np.float32)))).numpy()
            if (i // bs) % 40 == 0:
                print(f"  {i + len(X):,}/{len(rr):,} ({time.time() - t0:.0f}s)", flush=True)
    top = np.argsort(-probs)[:RESCORE]
    X = np.stack([synth.negative(z, rr[j], cc[j]) for j in top])
    probs_tta = predict(model, X)
    order = np.argsort(-probs_tta)
    ll = to_lonlat()
    labelled = list(csv.DictReader(open("labels/round1.csv")))
    out = []
    for o in order:
        j = top[o]
        e, n = tr * (cc[j] + 0.5, rr[j] + 0.5)
        if any(math.hypot(e - x["e"], n - x["n"]) < NMS_M for x in out):
            continue
        near = min(labelled, key=lambda L: math.hypot(float(L["e"]) - e, float(L["n"]) - n))
        dnear = math.hypot(float(near["e"]) - e, float(near["n"]) - n)
        lon, lat = ll.transform(e, n)
        r0, c0 = int(rr[j]), int(cc[j])
        win = canopy[r0 - 50:r0 + 50, c0 - 50:c0 + 50]
        out.append(dict(e=round(float(e), 1), n=round(float(n), 1), lon=round(lon, 6), lat=round(lat, 6),
                        p=round(float(probs_tta[o]), 4), p_single=round(float(probs[j]), 4),
                        canopy_frac=round(float((win > 3).mean()), 2),
                        labelled=near["label"] if dnear < NMS_M else "",
                        labelled_rank=near["rank"] if dnear < NMS_M else ""))
    for i, d in enumerate(out, 1):
        d["rank"] = i
    cols = ["rank", "p", "p_single", "e", "n", "lat", "lon", "canopy_frac", "labelled", "labelled_rank"]
    with open(OUT / ("cnn" + tag + "_" + "cnn_candidates.csv"[4:]), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(out)
    feats = [{"type": "Feature", "properties": d, "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]}}
             for d in out]
    (OUT / ("cnn" + tag + "_" + "cnn_candidates.geojson"[4:])).write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    np.savez(OUT / ("cnn" + tag + "_" + "cnn_windows.npz"[4:]), rr=rr, cc=cc, p=probs)
    print(f"{len(out)} peaks; windows with p>0.5: {(probs > 0.5).sum():,} ({time.time() - t0:.0f}s)")
    for d in out[:30]:
        print(f"  #{d['rank']:3d} p={d['p']:.3f} {d['lat']:.5f},{d['lon']:.5f} canopy={d['canopy_frac']} "
              f"{('labelled ' + d['labelled'] + ' (scan #' + d['labelled_rank'] + ')') if d['labelled'] else 'NEW'}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:          # python -m pruemtal.scan_cnn output/model/v2/ringnet.pt _v2
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "_alt")
    else:
        main()
