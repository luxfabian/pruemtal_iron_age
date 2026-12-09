"""Download LVermGeo RLP open-data tiles (DGM1 / DOM1, GeoTIFF, 1 km) for the AOI.

Tile lists come from the official Metalink (meta4) files that the GeoShop
download map uses; every file is checked against its SHA-256 and downloads
resume where they stopped. Data licence: Datenlizenz Deutschland – Namensnennung 2.0,
© GeoBasis-DE / LVermGeoRP.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import aoi

META4 = "https://geobasis-rlp.de/data/{p}/current/meta4/{p}_tif_07.meta4"
NS = {"m": "urn:ietf:params:xml:ns:metalink"}
DATA_DIR = Path("data")


def fetch(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccups: back off and retry
            if attempt == retries - 1:
                raise
            print(f"  retry {url}: {exc}", file=sys.stderr)
            time.sleep(2 ** (attempt + 1))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def tile_list(product: str, radius_m: float):
    meta = DATA_DIR / "meta4" / f"{product}.meta4"
    meta.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists() or time.time() - meta.stat().st_mtime > 7 * 86400:
        print(f"fetching tile index {product} …")
        fetch(META4.format(p=product), meta)
    root = ET.parse(meta).getroot()
    out = []
    for f in root.findall("m:file", NS):
        name = f.get("name")
        parsed = aoi.parse_tile_name(name)
        if not parsed or not aoi.in_aoi(parsed[1], radius_m):
            continue
        out.append(dict(name=name, url=f.find("m:url", NS).text,
                        sha=f.find("m:hash", NS).text, size=int(f.find("m:size", NS).text)))
    return out


def download(product: str, radius_m: float = aoi.RADIUS_M, workers: int = 8) -> None:
    tiles = tile_list(product, radius_m)
    dest_dir = DATA_DIR / product
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = {t["name"] for t in tiles}
    for stale in list(dest_dir.glob("*.tif")) + list(dest_dir.glob("*.part")):
        if stale.name not in wanted:  # outside the (possibly shrunk) AOI, or partial
            stale.unlink()
    def ok(t):
        f = dest_dir / t["name"]
        return f.exists() and f.stat().st_size == t["size"] and sha256(f) == t["sha"]
    todo = [t for t in tiles if not ok(t)]
    print(f"{product}: {len(tiles)} tiles in AOI, {len(todo)} to download "
          f"({sum(t['size'] for t in todo) / 1e9:.2f} GB)")

    def job(t):
        dest = dest_dir / t["name"]
        fetch(t["url"], dest)
        if sha256(dest) != t["sha"]:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch: {t['name']}")
        return t["name"]

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, t): t for t in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as exc:
                failed.append(futs[fut]["name"])
                print(f"  FAILED {futs[fut]['name']}: {exc}", file=sys.stderr)
            if i % 50 == 0 or i == len(todo):
                print(f"  {product}: {i}/{len(todo)}", flush=True)
    if failed:
        print(f"{product}: {len(failed)} tiles failed; rerun to retry", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("products", nargs="*", default=["dgm1", "dom1"])
    ap.add_argument("--radius", type=float, default=aoi.RADIUS_M, help="half side (m) of the square centred on Prüm")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    for p in a.products:
        download(p, a.radius, a.workers)


if __name__ == "__main__":
    main()
