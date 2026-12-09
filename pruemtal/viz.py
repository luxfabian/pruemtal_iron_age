"""Diagnostic plots for a window of the AOI."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds

from . import mosaic, terrain


def _read2m(path, bounds):
    with rasterio.open(path) as r:
        return r.read(1, window=from_bounds(*bounds, r.transform)).astype(np.float32)


def window_panel(e, n, half=250, out_png=None, title="", overlay_lines=(), out_dir="output"):
    b = (e - half, n - half, e + half, n + half)
    z, _ = mosaic.read_window("dgm1", b)
    z = mosaic.fill_nan(z)
    hs = terrain.multi_hillshade(z, 1.0)
    lrm = terrain.local_relief(z, 15, 1.0)
    ridge = _read2m(f"{out_dir}/ridge_strength_2m.tif", b) / 100
    wall = _read2m(f"{out_dir}/wall_mask_2m.tif", b)
    ext = (b[0], b[2], b[1], b[3])
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
    ax[0].imshow(hs, cmap="gray", extent=ext); ax[0].set_title("multi-hillshade DGM1")
    ax[1].imshow(lrm, cmap="RdBu_r", vmin=-1.2, vmax=1.2, extent=ext); ax[1].set_title("local relief (σ 15 m)")
    ax[2].imshow(ridge, cmap="magma", vmin=0, vmax=0.6, extent=ext); ax[2].set_title("ridge strength (m)")
    ax[3].imshow(hs, cmap="gray", extent=ext)
    ax[3].imshow(np.ma.masked_equal(wall, 0), cmap="autumn", alpha=.9, extent=ext, interpolation="nearest")
    ax[3].set_title("detected wall segments")
    for a in ax:
        for xy in overlay_lines:
            a.plot(xy[:, 0], xy[:, 1], "c-", lw=.8, alpha=.8)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{title}  E {e:.0f} N {n:.0f}   DGM1 © GeoBasis-DE / LVermGeoRP (dl-de/by-2-0)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)
