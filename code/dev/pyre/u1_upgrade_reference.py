"""
U1: pyretechnics upgrade reference case (audit item 4).

Runs the same small homogeneous burns on whichever pyretechnics is first on
the path and writes one JSON of headline numbers, so two engine versions can
be compared side by side. The pinned build stays installed; the candidate is a
side folder on ``PYTHONPATH``:

    pip install --no-deps --target ~/fb_scratch/pyre_upgrade_test/site_2026_11_20 pyretechnics==2026.11.20
    python code/dev/pyre/u1_upgrade_reference.py                      # pinned build
    PYTHONPATH=~/fb_scratch/pyre_upgrade_test/site_2026_11_20 \
        python code/dev/pyre/u1_upgrade_reference.py                  # candidate

Then ``--compare 2026.8.10_cfri1 2026.11.20`` checks every output layer byte for byte.

Every case runs at the stock crown gate (0.4): a stock build accepts no other.
Run in the ``fb_pyre`` env.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from fb_tools.models import pyre
from fb_tools.spread.pyre_outputs import read_realization

OUT = Path.home() / "fb_scratch" / "pyre_upgrade_test"
N, RES, HOURS = 240, 30.0, 3
TRANSFORM, CRS = from_origin(400000, 4400000, RES, RES), "EPSG:32613"
IGN_ROW, IGN_COL = N // 2, 30
GATE = pyre.STOCK_CROWN_COVER_THRESHOLD

#: name -> (fuel model, canopy cover, slope rise/run, spotting)
CASES = {
    "grass_GR2_flat":        (102, 0.00, 0.0, False),
    "shrub_SH5_flat":        (145, 0.00, 0.0, False),
    "timber_TU5_cc25_flat":  (165, 0.25, 0.0, False),     # below the gate: surface fire only
    "timber_TU5_cc60_flat":  (165, 0.60, 0.0, False),     # above the gate: crown fire allowed
    "timber_TU5_cc60_slope": (165, 0.60, 0.3, False),     # upslope and downwind agree (aspect 270 faces the wind)
    "timber_TU5_cc60_spot":  (165, 0.60, 0.0, True),      # a 3-cell non-burnable strip the fire must spot across
}
BARRIER = slice(60, 63)
SPOT = {**pyre.SPOT_CENTRAL, "firebrands_per_unit_heat": 1e-6}        # the flux the runner tests use to force spotting
WEATHER = {"temperature": 30.0, "wind_speed_10m": 25.0, "upwind_direction": 270.0,
           "fuel_moisture_dead_1hr": 0.04, "fuel_moisture_dead_10hr": 0.055, "fuel_moisture_dead_100hr": 0.066,
           "fuel_moisture_live_herbaceous": 0.593, "fuel_moisture_live_woody": 0.787}


def write_layers(d, fuel, cc, slope, barrier=False):
    d.mkdir(parents=True, exist_ok=True)
    vals = {"elevation": 2500.0, "slope": slope, "aspect": 270.0, "canopy_cover": cc,
            "canopy_height": 18.0 if cc else 0.0, "canopy_base_height": 1.0 if cc else 0.0,
            "canopy_bulk_density": 0.10 if cc else 0.0}
    prof = dict(driver="GTiff", height=N, width=N, count=1, transform=TRANSFORM, crs=CRS)
    for k, v in vals.items():
        with rasterio.open(d / f"{k}.tif", "w", dtype="float32", **prof) as dst:
            dst.write(np.full((N, N), v, dtype="float32"), 1)
    with rasterio.open(d / "fuel_model.tif", "w", dtype="int16", **prof) as dst:
        fm = np.full((N, N), fuel, dtype="int16")
        if barrier:
            fm[:, BARRIER] = 91
        dst.write(fm, 1)
    return d


def headline(run_dir, wall_s):
    r = read_realization(run_dir)
    toa = r["time_of_arrival"]
    b = np.isfinite(toa)
    rows, cols = np.nonzero(b)
    edge = bool(b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any())
    head_m = float((cols.max() - IGN_COL) * RES) if b.any() else 0.0
    return {
        "burned_ha": float(b.sum() * RES * RES / 1e4),
        "head_run_m": head_m,                                           # downwind reach from the ignition
        "head_ros_m_min": head_m / float(np.nanmax(toa)) if b.any() else 0.0,
        "back_run_m": float((IGN_COL - cols.min()) * RES) if b.any() else 0.0,
        "flank_width_m": float((rows.max() - rows.min() + 1) * RES) if b.any() else 0.0,
        "spread_rate_p50_m_min": float(np.nanmedian(r["spread_rate"])),
        "spread_rate_p95_m_min": float(np.nanpercentile(r["spread_rate"], 95)),
        "flame_length_p50_m": float(np.nanmedian(r["flame_length"])),
        "flame_length_p95_m": float(np.nanpercentile(r["flame_length"], 95)),
        "intensity_p50_kw_m": float(np.nanmedian(r["fireline_intensity"])),
        "intensity_p95_kw_m": float(np.nanpercentile(r["fireline_intensity"], 95)),
        "crown_frac": float((r["fire_type"][b] >= 2).mean()) if b.any() else 0.0,
        "crossed_barrier_ha": float(b[:, BARRIER.stop:].sum() * RES * RES / 1e4),   # spot case only
        "reached_edge": edge,
        "wall_s": round(wall_s, 1),
    }


def main():
    import importlib.metadata as md
    version = md.version("pyretechnics")
    if pyre._base_version(version) != pyre.PYRETECHNICS_VERSION:
        pyre.require_pyretechnics.__defaults__ = (None,)                # this script is the version test
    import geopandas as gpd
    from shapely.geometry import box
    x0, y0 = TRANSFORM * (IGN_COL, IGN_ROW)
    ign = pyre.ignition_matrix(gpd.GeoDataFrame(geometry=[box(x0, y0 - 3 * RES, x0 + 3 * RES, y0)], crs=CRS),
                               TRANSFORM, (N, N))
    weather = {k: np.full(HOURS, v, dtype="float32") for k, v in WEATHER.items()}
    tag = version.replace("+", "_")
    results = {"pyretechnics_version": version, "patched": pyre.is_patched_engine(), "crown_gate": GATE,
               "grid": [N, N, RES], "hours": HOURS, "weather": WEATHER, "cases": {}}
    for name, (fuel, cc, slope, spot) in CASES.items():
        layers = write_layers(OUT / "layers" / name, fuel, cc, slope, barrier=spot)
        run_dir = OUT / "runs" / tag / name
        t0 = time.time()
        try:
            pyre.run_realization(layers, weather, ign, run_dir, seed=11, duration_h=HOURS, crown_gate=GATE,
                                 spot_config=SPOT if spot else None, overwrite=True)
            results["cases"][name] = headline(run_dir, time.time() - t0)
        except Exception as exc:                                        # an API break is itself a result
            results["cases"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        print(name, json.dumps(results["cases"][name]))
    out = OUT / f"reference_{tag}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"-> {out}")


def compare(tag_a, tag_b):
    """Byte comparison of every output layer of every case between two engine tags."""
    for name in CASES:
        a, b = (read_realization(OUT / "runs" / t / name) for t in (tag_a, tag_b))
        same = {k: bool(np.array_equal(a[k], b[k], equal_nan=True)) for k in pyre.OUTPUT_LAYERS}
        print(name, "identical" if all(same.values()) else {k: v for k, v in same.items() if not v})


if __name__ == "__main__":
    sys.exit(compare(*sys.argv[2:4]) if sys.argv[1:2] == ["--compare"] else main())
