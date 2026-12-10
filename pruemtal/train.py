"""Train a small CNN on synthetic Willwerath-like ring walls vs. real terrain, and
evaluate it on the hand-labelled candidates, which are kept out of training.

    python -m pruemtal.train            # build dataset, train, evaluate, save model
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import synth, terrain
from .detect import OUT, PX, Params, load_inputs

torch.set_num_threads(4)
MODEL_DIR = OUT / "model"
EXCLUDE_M = 400.0


class Net(nn.Module):
    def __init__(self, cin=3):
        super().__init__()
        chans = [cin, 32, 48, 64, 96, 128]
        self.blocks = nn.ModuleList()
        for a, b in zip(chans[:-1], chans[1:]):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.ReLU(inplace=True)))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * chans[-1], 1))

    def forward(self, x):
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i < len(self.blocks) - 1:
                x = F.max_pool2d(x, 2)
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return self.head(x).squeeze(1)


def labelled_sites():
    rows = list(csv.DictReader(open("labels/round1.csv")))
    return [(float(r["e"]), float(r["n"]), r["label"], int(r["rank"]), r["reasons"]) for r in rows]


def sample_locations(z, nod, tr, n, rng, exclude, p: Params, hard_frac=0.35):
    """Grid cells on elevated ground, plus hard negatives from the ring scan."""
    zs = terrain.gauss(z, 8, PX)
    tpi = zs - terrain.gauss(z, p.tpi_outer_m, PX)
    cand = list(csv.DictReader(open(OUT / "ring_candidates.csv")))
    inv = ~tr
    ex = np.array([(e, nn) for e, nn, *_ in exclude])

    def ok(r, c):
        if nod[r, c]:
            return False
        e, nn = tr * (c + 0.5, r + 0.5)
        return np.min(np.hypot(ex[:, 0] - e, ex[:, 1] - nn)) > EXCLUDE_M

    out = []
    hard = [(int(round((inv * (float(x["e"]), float(x["n"])))[1])),
             int(round((inv * (float(x["e"]), float(x["n"])))[0]))) for x in cand[:3000]]
    rng.shuffle(hard)
    for r, c in hard:
        if len(out) >= n * hard_frac:
            break
        if ok(r, c):
            out.append((r, c))
    while len(out) < n:
        r, c = rng.integers(0, z.shape[0]), rng.integers(0, z.shape[1])
        if tpi[r, c] > 1.0 and ok(r, c):
            out.append((r, c))
    return out


def build(z, nod, tr, n_each, rng, exclude, p):
    locs = sample_locations(z, nod, tr, 2 * n_each, rng, exclude, p)
    rng.shuffle(locs)
    X, y = [], []
    for i, (r, c) in enumerate(locs):
        x = synth.positive(z, r, c, rng) if i % 2 == 0 else synth.negative(z, r, c)
        if x is None:
            continue
        X.append(x); y.append(1.0 if i % 2 == 0 else 0.0)
    return np.stack(X), np.array(y, np.float32)


def augment(xb):
    k = np.random.randint(4)
    xb = torch.rot90(xb, k, (2, 3))
    if np.random.rand() < 0.5:
        xb = torch.flip(xb, (3,))
    return xb


def predict(model, X, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs].astype(np.float32))
            # average over the 4 rotations: the answer must not depend on orientation
            p = sum(torch.sigmoid(model(torch.rot90(xb, k, (2, 3)))) for k in range(4)) / 4
            out.append(p.numpy())
    return np.concatenate(out)


def evaluate(model, z, tr):
    inv = ~tr
    sites = labelled_sites()
    X, keep = [], []
    for e, n, lab, rank, reasons in sites:
        c, r = inv * (e, n)
        x = synth.negative(z, int(r), int(c))
        if x is not None:
            X.append(x); keep.append((e, n, lab, rank, reasons))
    pr = predict(model, np.stack(X))
    order = np.argsort(-pr)
    res = [dict(rank_scan=k[3], label=k[2], reasons=k[4], p=round(float(pr[i]), 4),
                rank_cnn=int(np.nonzero(order == i)[0][0]) + 1) for i, k in enumerate(keep)]
    return sorted(res, key=lambda d: d["rank_cnn"])


def main(n_each=5000, epochs=10, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = Params()
    z, nod, _, tr = load_inputs(OUT / "cache")
    t0 = time.time()
    exclude = labelled_sites()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ds = MODEL_DIR / f"dataset_{n_each}_{seed}.npz"
    if ds.exists():                      # survive container restarts: reuse the patches
        d = np.load(ds)
        X, y, Xv, yv = d["X"], d["y"], d["Xv"], d["yv"]
    else:
        X, y = build(z, nod, tr, n_each, rng, exclude, p)
        Xv, yv = build(z, nod, tr, 600, np.random.default_rng(seed + 99), exclude, p)
        np.savez(ds, X=X, y=y, Xv=Xv, yv=yv)
    print(f"train {X.shape} pos {y.mean():.2f}, val {Xv.shape} ({time.time() - t0:.0f}s)", flush=True)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-3)
    steps = epochs * math.ceil(len(X) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    ckpt = MODEL_DIR / "checkpoint.pt"
    start = 0
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        np.random.set_state(st["np_rng"]); start = st["epoch"]
        print(f"resuming after epoch {start}", flush=True)
    for ep in range(start, epochs):
        model.train()
        perm = np.random.permutation(len(X))
        tl = 0
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            xb = augment(torch.from_numpy(X[idx].astype(np.float32)))
            yb = torch.from_numpy(y[idx])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx)
        pv = predict(model, Xv)
        acc = ((pv > 0.5) == (yv > 0.5)).mean()
        fp = (pv[yv == 0] > 0.5).mean()
        fn = (pv[yv == 1] <= 0.5).mean()
        print(f"epoch {ep + 1}: loss {tl / len(X):.3f}  val acc {acc:.3f}  val FP-rate {fp:.3f}  val miss-rate {fn:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        np_rng=np.random.get_state(), epoch=ep + 1), ckpt)
    torch.save(model.state_dict(), MODEL_DIR / "ringnet.pt")
    res = evaluate(model, z, tr)
    (MODEL_DIR / "eval_labelled.json").write_text(json.dumps(res, indent=1))
    print("\nheld-out labelled sites, ranked by CNN:")
    for d in res[:15]:
        print(f"  cnn #{d['rank_cnn']:3d}  p={d['p']:.3f}  label={d['label']:<9} scan #{d['rank_scan']:<4} {d['reasons']}")
    bg = [d for d in res if d["rank_scan"] == 77][0]
    print(f"Burgring: CNN rank {bg['rank_cnn']} of {len(res)}, p={bg['p']}")
    print("labelled 'no' with p>0.5:", sum(d['p'] > 0.5 and d['label'] == 'no' for d in res), "of",
          sum(d['label'] == 'no' for d in res))


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------- v2

def labelled_all():
    """All labelling rounds as (e, n, label, file)."""
    out = []
    for f in sorted(Path("labels").glob("round*.csv")):
        for r in csv.DictReader(open(f)):
            out.append((float(r["e"]), float(r["n"]), r["label"], f))
    return out


def jittered(z, tr, e, n, k, rng, jit_m=40.0):
    inv = ~tr
    out = []
    for _ in range(k):
        de, dn = rng.uniform(-jit_m, jit_m, 2)
        c, r = inv * (e + de, n + dn)
        out.append((int(r), int(c)))
    return out


def main_v2(n_each=4000, epochs=8, seed=1, holdout=((316169, 5565871),), tag="v2"):  # Prüm ring
    """Synthetic rings + real hard negatives (labelled 'no') + real positives
    (labelled 'fort' minus the held-out sites). Held-out sites and everything
    within EXCLUDE_M of them are never seen in training."""
    global MODEL_DIR
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed); np.random.seed(seed)
    p = Params()
    z, nod, _, tr = load_inputs(OUT / "cache")
    t0 = time.time()
    lab = labelled_all()
    hold = list(holdout)
    near_hold = lambda e, n: bool(hold) and min(math.hypot(e - a, n - b) for a, b in hold) < EXCLUDE_M
    # every labelled site is excluded from the random part, so it is not drawn as a plain negative
    exclude = [(e, n, l, 0, "") for e, n, l, _ in lab] + [(a, b, "hold", 0, "") for a, b in hold]
    d = MODEL_DIR / tag; d.mkdir(parents=True, exist_ok=True)
    ds = d / f"dataset_{n_each}_{seed}.npz"
    if ds.exists():
        z_ = np.load(ds); X, y, Xv, yv = z_["X"], z_["y"], z_["Xv"], z_["yv"]
    else:
        X, y = build(z, nod, tr, n_each, rng, exclude, p)
        Xv, yv = build(z, nod, tr, 500, np.random.default_rng(seed + 99), exclude, p)
        extra_X, extra_y = [], []
        negs = [(e, n) for e, n, l, _ in lab if l == "no" and not near_hold(e, n)]
        forts = [(e, n) for e, n, l, _ in lab if l == "fort" and not near_hold(e, n)]
        for e, n in negs:
            for r, c in jittered(z, tr, e, n, 12, rng):
                x = synth.negative(z, r, c)
                if x is not None: extra_X.append(x); extra_y.append(0.0)
            for r, c in jittered(z, tr, e, n, 6, rng):
                x = synth.positive(z, r, c, rng)
                if x is not None: extra_X.append(x); extra_y.append(1.0)
        for e, n in forts:
            for r, c in jittered(z, tr, e, n, 200 // max(len(forts), 1), rng, jit_m=30.0):
                x = synth.negative(z, r, c)
                if x is not None: extra_X.append(x); extra_y.append(1.0)
        print(f"real hard negatives {len(negs)} sites, real forts {len(forts)} sites, "
              f"+{len(extra_X)} patches", flush=True)
        X = np.concatenate([X, np.stack(extra_X)]); y = np.concatenate([y, np.array(extra_y, np.float32)])
        np.savez(ds, X=X, y=y, Xv=Xv, yv=yv)
    print(f"train {X.shape} pos {y.mean():.2f}, val {Xv.shape} ({time.time() - t0:.0f}s)", flush=True)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-3)
    steps = epochs * math.ceil(len(X) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    ckpt = d / "checkpoint.pt"; start = 0
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        np.random.set_state(st["np_rng"]); start = st["epoch"]
        print(f"resuming after epoch {start}", flush=True)
    for ep in range(start, epochs):
        model.train()
        perm = np.random.permutation(len(X)); tl = 0
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            xb = augment(torch.from_numpy(X[idx].astype(np.float32)))
            loss = F.binary_cross_entropy_with_logits(model(xb), torch.from_numpy(y[idx]))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx)
        pv = predict(model, Xv)
        print(f"epoch {ep + 1}: loss {tl / len(X):.3f}  val acc {((pv > 0.5) == (yv > 0.5)).mean():.3f}  "
              f"val FP-rate {(pv[yv == 0] > 0.5).mean():.3f}  val miss-rate {(pv[yv == 1] <= 0.5).mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        np_rng=np.random.get_state(), epoch=ep + 1), ckpt)
    torch.save(model.state_dict(), d / "ringnet.pt")
    print("saved", d / "ringnet.pt", flush=True)
