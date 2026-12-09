"""Synthetic oval ring walls modelled on the Burgring Weinsheim/Willwerath, carved into
real DGM1 terrain, plus patch extraction for CNN training and inference.

Calibration (median detrended cross-section across ring_v3, ±30 m): a bank about
1.4–2 m high and 15–20 m wide at the base, interior ~1 m above the outside (a bank on
a terrace step); SE side higher (~3.5 m) where the wall sits on a rock ridge.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

PX = 2.0          # m per pixel of the training grid
PATCH = 160       # pixels -> 320 m
MARGIN = 32       # extra pixels each side so filters see context


def ring_wall(shape_px, rng, center_px=None):
    """Return a height-offset field (m) with one synthetic ring wall, and its params."""
    H, W = shape_px
    cy, cx = center_px if center_px is not None else (H / 2, W / 2)
    a = rng.uniform(35, 120)                          # semi-major axis, m
    b = a * rng.uniform(0.45, 0.95)
    th = rng.uniform(0, math.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = (xx - cx) * PX, -(yy - cy) * PX          # metres, y north
    u = dx * math.cos(th) + dy * math.sin(th)
    v = -dx * math.sin(th) + dy * math.cos(th)
    phi = np.arctan2(v, u)
    rho = np.hypot(u, v)
    r_ell = a * b / np.sqrt((b * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)
    irr = np.ones_like(phi)
    for k in (2, 3, 4, 5):                            # wobbly, not a perfect ellipse
        irr += rng.uniform(0, 0.07 / (k - 1)) * np.cos(k * phi + rng.uniform(0, 2 * math.pi))
    d = rho - r_ell * irr                             # signed distance, + outside

    h = rng.uniform(0.3, 1.5)                         # bank height
    sig = rng.uniform(2.5, 6.0)                       # bank width (σ)
    t = rng.uniform(0.0, 1.2)                         # terrace step, interior higher
    w = rng.uniform(3.0, 9.0)
    off = rng.uniform(-2, 2)
    # height along the wall: erosion, gates, robbed-out stretches
    amp = np.ones_like(phi)
    for k in (1, 2, 3, 6):
        amp += rng.uniform(0, 0.25) * np.cos(k * phi + rng.uniform(0, 2 * math.pi))
    for _ in range(rng.integers(1, 3)):               # gates
        g = rng.uniform(-math.pi, math.pi); gw = rng.uniform(6, 20) / max(r_ell.mean(), 1)
        amp *= 1 - np.exp(-0.5 * (np.angle(np.exp(1j * (phi - g))) / (gw / 2)) ** 2)
    if rng.random() < 0.5:                            # destroyed arc
        g = rng.uniform(-math.pi, math.pi); gw = rng.uniform(0.3, 1.6)
        amp *= 1 - rng.uniform(0.5, 0.9) * np.exp(-0.5 * (np.angle(np.exp(1j * (phi - g))) / (gw / 2)) ** 2)
    amp = np.clip(amp, 0, 1.5)

    z = h * amp * np.exp(-0.5 * ((d - off) / sig) ** 2)
    z += t * np.clip(amp, 0.3, 1) * 0.5 * (1 - np.tanh(d / w))
    if rng.random() < 0.3:                            # inner quarry ditch
        q = rng.uniform(0.2, 0.7)
        z -= q * amp * np.exp(-0.5 * ((d + 2.5 * sig + off) / (sig / 1.5)) ** 2)
    if rng.random() < 0.25:                           # second, outer bank on an arc
        g = rng.uniform(-math.pi, math.pi); gw = rng.uniform(1.0, 2.6)
        arc = np.exp(-0.5 * (np.angle(np.exp(1j * (phi - g))) / (gw / 2)) ** 4)
        z += rng.uniform(0.4, 1.2) * arc * np.exp(-0.5 * ((d - rng.uniform(10, 16)) / sig) ** 2)
    return z.astype(np.float32), dict(a=a, b=b, h=h, t=t)


def channels(zp):
    """Input channels from a terrain patch with margin; returns (3, PATCH, PATCH) float16.
    0: local relief σ 10 m (±2 m), 1: local relief σ 30 m (±6 m), 2: slope (0–45°)."""
    l1 = zp - ndimage.gaussian_filter(zp, 10 / PX, mode="nearest")
    l2 = zp - ndimage.gaussian_filter(zp, 30 / PX, mode="nearest")
    gy, gx = np.gradient(ndimage.gaussian_filter(zp, 1.0), PX)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    m = MARGIN
    c = np.stack([np.clip(l1 / 2, -1, 1), np.clip(l2 / 6, -1, 1), np.clip(sl / 45, 0, 1)])
    return c[:, m:-m, m:-m].astype(np.float16)


def cut(z, r, c):
    """Terrain patch (with margin) centred on grid cell (r, c); None at the edge."""
    h = PATCH // 2 + MARGIN
    if r - h < 0 or c - h < 0 or r + h > z.shape[0] or c + h > z.shape[1]:
        return None
    return z[r - h:r + h, c - h:c + h].astype(np.float32)


def positive(z, r, c, rng):
    zp = cut(z, r, c)
    if zp is None:
        return None
    jit = rng.uniform(-20, 20, 2) / PX                # ring centre off the patch centre
    n = zp.shape[0]
    wall, _ = ring_wall(zp.shape, rng, (n / 2 + jit[0], n / 2 + jit[1]))
    return channels(zp + wall)


def negative(z, r, c):
    zp = cut(z, r, c)
    return None if zp is None else channels(zp)

# Note: no noise is added to synthetic walls only – any texture that differs between
# positives and negatives is a shortcut the CNN learns instead of the wall shape.
