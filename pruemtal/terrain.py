"""Terrain derivatives used for earthwork detection. All functions work in pixel units;
`px` is the pixel size in metres."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def gauss(z, sigma_m, px):
    return ndimage.gaussian_filter(z, sigma_m / px, mode="nearest")


def local_relief(z, sigma_m, px):
    """Local relief model: DEM minus a low-pass trend surface."""
    return z - gauss(z, sigma_m, px)


def hillshade(z, px, azimuth=315.0, altitude=35.0):
    gy, gx = np.gradient(z, px)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def multi_hillshade(z, px):
    return np.mean([hillshade(z, px, a) for a in (0, 45, 90, 135, 180, 225, 270, 315)], axis=0)


def slope_deg(z, px):
    gy, gx = np.gradient(z, px)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def ridge_filter(z, scales_m, px):
    """Multi-scale Hessian ridge detector for linear convex features (banks, walls).

    Returns (strength, tangent_angle):
      strength  ~ scale-normalised cross-curvature, in metres (≈ relative height of a
                  bank of matching width); 0 for blobs, saddles and valleys.
      angle     direction of the ridge line in (row, col) pixel space, radians.
    """
    best = np.zeros(z.shape, np.float32)
    ang = np.zeros(z.shape, np.float32)
    for s in scales_m:
        sp = s / px
        a = ndimage.gaussian_filter(z, sp, order=(2, 0), mode="nearest")  # d2/drow2
        c = ndimage.gaussian_filter(z, sp, order=(0, 2), mode="nearest")  # d2/dcol2
        b = ndimage.gaussian_filter(z, sp, order=(1, 1), mode="nearest")  # d2/drowdcol
        half_tr = 0.5 * (a + c)
        disc = np.sqrt((0.5 * (a - c)) ** 2 + b ** 2)
        l1 = half_tr - disc            # most negative: across a ridge
        l2 = half_tr + disc            # along the ridge (≈0 for a line)
        r = (sp ** 2) * np.maximum(-l1 - np.abs(l2), 0)   # px² · m/px² = m
        # eigenvector of l2 (larger eigenvalue) is the ridge tangent
        theta = 0.5 * np.arctan2(2 * b, a - c)
        upd = r > best
        best = np.where(upd, r, best).astype(np.float32)
        ang = np.where(upd, theta, ang).astype(np.float32)
        del a, b, c, half_tr, disc, l1, l2, r, theta, upd
    return best, ang


def two_sided_prominence(z, rows, cols, angle, offsets_px):
    """Height of a crest pixel above the terrain on *both* sides, measured along
    the ridge normal at several offsets. Returns (prominence, best_offset_px, asymmetry).

    A rampart stands above the ground on both sides; a road bench, terrace edge or
    field balk only on one side, so its two-sided prominence is ~0 or negative.
    """
    nr, nc = -np.sin(angle), np.cos(angle)  # unit normal in (row, col)
    z0 = ndimage.map_coordinates(z, [rows, cols], order=1, mode="nearest")
    best = np.full(rows.shape, -np.inf, np.float32)
    best_off = np.zeros(rows.shape, np.float32)
    asym = np.zeros(rows.shape, np.float32)
    for w in offsets_px:
        za = ndimage.map_coordinates(z, [rows + w * nr, cols + w * nc], order=1, mode="nearest")
        zb = ndimage.map_coordinates(z, [rows - w * nr, cols - w * nc], order=1, mode="nearest")
        pa, pb = z0 - za, z0 - zb
        p = np.minimum(pa, pb)
        upd = p > best
        best = np.where(upd, p, best)
        best_off = np.where(upd, w, best_off)
        asym = np.where(upd, np.abs(pa - pb), asym)
    return best, best_off, asym
