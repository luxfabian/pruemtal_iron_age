"""Assemble the 1 km tiles of a product into one in-memory grid over the AOI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from . import aoi

DATA_DIR = Path("data")


def tile_files(product: str) -> dict[aoi.TileId, Path]:
    out = {}
    for f in sorted((DATA_DIR / product).glob("*.tif")):
        parsed = aoi.parse_tile_name(f.name)
        if parsed and aoi.in_aoi(parsed[1]):
            out[parsed[1]] = f
    return out


def grid_extent():
    """Tile-aligned extent (in whole km) covering the AOI square."""
    x0, y0, x1, y1 = aoi.aoi_bounds()
    e0, n0 = int(x0 // 1000), int(y0 // 1000)
    e1, n1 = int(np.ceil(x1 / 1000)), int(np.ceil(y1 / 1000))
    return e0, n0, e1, n1


def build(product: str, res: float = 2.0, how: str = "mean"):
    """Return (array, transform). Missing data is NaN.

    The 1 m tiles are block-aggregated to `res` metres (`how` = mean or max).
    """
    f = int(round(res))
    assert 1000 % f == 0
    e0, n0, e1, n1 = grid_extent()
    px = 1000 // f
    arr = np.full(((n1 - n0) * px, (e1 - e0) * px), np.nan, np.float32)
    for tid, path in tile_files(product).items():
        with rasterio.open(path) as r:
            z = r.read(1).astype(np.float32)
            if r.nodata is not None:
                z[z == r.nodata] = np.nan
        if f > 1:
            blocks = z.reshape(px, f, px, f)
            z = np.nanmax(blocks, axis=(1, 3)) if how == "max" else np.nanmean(blocks, axis=(1, 3))
        row = (n1 - 1 - tid.n_km) * px
        col = (tid.e_km - e0) * px
        arr[row:row + px, col:col + px] = z
    transform = from_origin(e0 * 1000, n1 * 1000, f, f)
    return arr, transform


def read_window(product: str, bounds, res: float = 1.0):
    """Full-resolution crop (x0, y0, x1, y1) assembled from the tiles."""
    x0, y0, x1, y1 = [int(round(v)) for v in bounds]
    out = np.full((y1 - y0, x1 - x0), np.nan, np.float32)
    for tid, path in tile_files(product).items():
        tx0, ty0, tx1, ty1 = tid.bounds
        ix0, iy0, ix1, iy1 = max(x0, tx0), max(y0, ty0), min(x1, tx1), min(y1, ty1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        with rasterio.open(path) as r:
            win = ((ty1 - iy1, ty1 - iy0), (ix0 - tx0, ix1 - tx0))
            z = r.read(1, window=win).astype(np.float32)
            if r.nodata is not None:
                z[z == r.nodata] = np.nan
        out[y1 - iy1:y1 - iy0, ix0 - x0:ix1 - x0] = z
    return out, from_origin(x0, y1, 1, 1)


def fill_nan(a: np.ndarray) -> np.ndarray:
    """Nearest-neighbour fill so filters don't bleed NaNs."""
    from scipy import ndimage
    mask = np.isnan(a)
    if not mask.any():
        return a
    idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def write_tif(path, arr, transform, nodata=None, dtype=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = dtype or arr.dtype
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs=aoi.CRS, transform=transform,
                       nodata=nodata, compress="deflate", tiled=True,
                       predictor=2 if np.dtype(dtype).kind in "iu" else 3) as w:
        w.write(arr.astype(dtype), 1)
