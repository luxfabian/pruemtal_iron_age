# pruemtal_iron_age

Detection of Iron Age fortifications (ring walls, promontory/spur forts) in the
open LiDAR terrain models of Rhineland-Palatinate around Prüm (Eifel).

**Area:** 20 × 20 km square centred on Prüm (smallest square containing a 10 km
radius), 1 km tiles in ETRS89 / UTM 32N (EPSG:25832).

**Data:** LVermGeo RLP open data, DGM1 (bare-earth terrain) and DOM1 (surface),
1 m GeoTIFF. © GeoBasis-DE / LVermGeoRP, Datenlizenz Deutschland – Namensnennung 2.0.
Downloaded data (`data/`) and results (`output/`) are not tracked in git.

```bash
pip install -r requirements.txt
python -m pruemtal.download          # ~440 tiles each of dgm1 + dom1, SHA-256 verified
python -m pruemtal.detect            # writes output/candidates.{csv,geojson}, rasters
```

## Method (first version, uncalibrated)
1. Mosaic DGM1 to a 2 m grid; canopy height = DOM1 − DGM1 (context only).
2. Multi-scale Hessian ridge filter for linear banks, keeping only crests that
   stand ≥ 0.2 m above the terrain on **both** sides (rejects road benches,
   terrace edges, field balks).
3. Thin to centre lines, link gaps, keep segments ≥ 40 m; group into sites.
4. Per site: wall length, height, contour-parallelism, angular closure,
   hull area, topographic position, straightness, canopy share → heuristic score.

Expected false positives: forest-road embankments, railway, Westwall
(Siegfried Line) remains, field walls, medieval castle earthworks.
