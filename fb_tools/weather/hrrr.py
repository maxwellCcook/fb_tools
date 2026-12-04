"""
fb_tools/weather/hrrr.py
========================
HRRR fire-hour wind extraction for FSPro/FSim wind climatology.

Builds the ``WindCellValues`` frequency table required by FSPro from
historical HRRR analysis data at fire occurrence locations. Samples
HRRR 10m wind (U, V) at each FOD point during fire-hour UTC windows
and builds a NumWindSpeeds × NumWindDirs frequency table per group.

**FSPro wind semantics:** ``WindCellValues`` is a stochastic climatology
distribution — FSPro independently draws a wind speed/direction from this
table for each simulated fire. It is *not* a schedule of daily wind values.
``CalmValue`` is the percentage of historically-calm observations. It is a
**separate** field, not a share of the table: ``WindCellValues`` normalizes to
~100 over non-calm observations on its own, and FSPro does not subtract
``CalmValue`` from it (vendor 416: matrix 99.74, ``CalmValue`` 10.25).

**Generality:** The grouping key (``pyrome_col`` parameter) can be any
categorical column — pyrome ID, watershed ID, a constant string for a
single-area run, or any other spatial unit. The default naming reflects the
typical pyrome climatology use case but imposes no restriction.

**Single-event use:** To parameterize a specific historic fire event (e.g.,
for a deterministic FlamMap/MTT run), call ``fetch_hrrr_winds_at_fires()``
directly and use the returned raw wind DataFrame. The frequency table is
most useful for multi-fire probabilistic FSPro/FSim climatology.

**Sample size:** A well-populated 6×8 frequency table typically requires
200+ non-calm observations per group. With 3–5 test fires (~20–30 obs)
most bins will be zero — this is expected, not a bug.

HRRR archive on AWS (``s3://noaa-hrrr-bdp-pds/``) starts 2014-07-30
(``HRRR_ARCHIVE_START``; HRRR became operational 2014-09-30). ``HRRR_RELIABLE_YEAR``
(2016) is the climatology floor. Missing hours are not confined to the early years: of
7,849 hours checked on 2026-12-03, 147 analysis files were absent, 99 of them in 2016;
the fire-point climatology filters to 2016+, the episode grid fetch only
refuses pre-archive dates. Files are fetched by HTTP byte range (``requests``
+ ``cfgrib``; no herbie) into one cache, ``default_hrrr_cache()``.

Workflow
--------
1. Filter FOD to HRRR coverage period (2016+).
2. Expand each fire to n_days × fire_hours schedule entries.
3. Deduplicate to unique (date, UTC-hour) pairs → one download per pair.
4. For each pair: fetch the two HRRR U/V 10 m messages (:func:`hrrr_uv10`); extract values at
   all active fire point locations in one KD-tree lookup.
5. Group by grouping column → build WindCellValues frequency table + CalmValue.

References
----------
Benjamin et al. (2016), A North American Hourly Assimilation and Model
Forecast Cycle: The Rapid Refresh, Mon. Wea. Rev., 144, 1669–1694.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from ..utils.units import MS_TO_MPH as _MS_TO_MPH


# ── Module-level constants ─────────────────────────────────────────────────────
_DEFAULT_SPEED_BREAKS_MPH: list[float] = [5, 10, 15, 20, 25, 30]
_DEFAULT_DIR_BREAKS_DEG: list[float] = [45, 90, 135, 180, 225, 270, 315, 360]
_CALM_THRESHOLD_MPH: float = 2.0      # obs below this excluded from wind rose
HRRR_AWS = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
HRRR_ARCHIVE_START = pd.Timestamp("2014-07-30")   # first analysis hour on AWS
HRRR_RELIABLE_YEAR: int = 2016                    # gap-free from here; the climatology floor
_SPEED_FACTOR = {"m/s": 1.0, "km/h": 3.6, "mph": _MS_TO_MPH}


def default_hrrr_cache() -> Path:
    """One GRIB-subset cache for every HRRR fetch: ``$FB_HRRR_CACHE`` or ``~/fb_scratch/hrrr_cache``."""
    return Path(os.environ.get("FB_HRRR_CACHE", Path.home() / "fb_scratch" / "hrrr_cache"))


# ── Internal helpers ───────────────────────────────────────────────────────────

def uv_to_speed_dir(u, v, speed_units: str = "m/s"):
    """
    U/V wind components (m/s) -> speed and meteorological direction (degrees FROM).

    Parameters
    ----------
    u, v : array-like
        Eastward and northward components, m/s.
    speed_units : {"m/s", "km/h", "mph"}

    Returns
    -------
    speed, direction : numpy.ndarray
        ``u=5, v=0`` (blowing toward east) gives direction 270 (FROM the west).
    """
    u, v = np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64")
    speed = np.hypot(u, v) * _SPEED_FACTOR[speed_units]
    direction = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return speed, direction


def speed_dir_to_uv(speed, direction_from_deg):
    """Inverse of :func:`uv_to_speed_dir`: speed and meteorological FROM direction to ``(u, v)`` in the speed's units."""
    wd = np.radians(direction_from_deg)
    return -speed * np.sin(wd), -speed * np.cos(wd)


def grid_to_earth_winds(u, v, lon, lov_deg: float, latin1_deg: float, latin2_deg: "float | None" = None):
    """
    Rotate grid-relative U/V on a Lambert conformal grid to earth-relative (east, north).

    Parameters
    ----------
    u, v : array-like
        Components along the grid's x and y axes.
    lon : array-like
        Longitude of each value, degrees (0-360 or -180-180).
    lov_deg : float
        The projection's central meridian (GRIB ``LoV``).
    latin1_deg, latin2_deg : float
        Standard parallels (GRIB ``Latin1`` / ``Latin2``); one value for a tangent cone.

    Returns
    -------
    u_east, v_north : numpy.ndarray
        Speed is unchanged; direction turns by ``cone * (lon - lov)`` degrees
        (about -5 on the Colorado Front Range for HRRR).
    """
    u, v = np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64")
    p1 = np.radians(latin1_deg)
    p2 = p1 if latin2_deg is None else np.radians(latin2_deg)
    if np.isclose(p1, p2):
        cone = np.sin(p1)
    else:
        cone = (np.log(np.cos(p1) / np.cos(p2))
                / np.log(np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2)))
    dlon = (np.asarray(lon, dtype="float64") - lov_deg + 180.0) % 360.0 - 180.0
    ang = np.radians(cone * dlon)
    return np.cos(ang) * u + np.sin(ang) * v, -np.sin(ang) * u + np.cos(ang) * v


def longest_true_run(flags) -> int:
    """Length of the longest consecutive run of ``True`` in a 1-D boolean sequence."""
    f = np.asarray(flags, dtype=bool)
    if not f.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([False], f, [False]))))
    return int((edges[1::2] - edges[::2]).max())


def _extract_uv(ds) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract U and V 10m wind arrays from a cfgrib xarray Dataset.

    cfgrib can assign different short names depending on GRIB2
    parameter encoding; this helper accepts common variants.

    Returns
    -------
    u, v : np.ndarray  (2D, shape matching the HRRR grid)
    """
    dvars = list(ds.data_vars)
    u_names = {"u", "u10", "10u", "ugrd", "UGRD"}
    v_names = {"v", "v10", "10v", "vgrd", "VGRD"}
    u_var = next((v for v in dvars if v in u_names), None)
    v_var = next((v for v in dvars if v in v_names), None)
    if u_var is None or v_var is None:
        raise KeyError(
            f"Cannot identify U/V wind variables in HRRR dataset. "
            f"Available variables: {dvars}"
        )
    return ds[u_var].values, ds[v_var].values


def _unit_xyz(lat, lon) -> np.ndarray:
    """Points on the unit sphere, so nearest-neighbour search is by true distance (degrees are not)."""
    la, lo = np.radians(np.asarray(lat, dtype="float64")).ravel(), np.radians(np.asarray(lon, dtype="float64")).ravel()
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


# ── Public API ─────────────────────────────────────────────────────────────────

def fetch_hrrr_winds_at_fires(
    fod_gdf,
    fire_hours_utc: list[int] | None = None,
    n_days: int = 2,
    date_col: str = "ignition_date",
    pyrome_col: str = "pyrome_id",
    cache_dir: Path | str | None = None,
    k_neighbors: int = 1,
) -> pd.DataFrame:
    """
    Extract HRRR 10m wind at FOD fire locations during fire-hour UTC windows.

    For each unique (date, UTC-hour) across all fires + n_days window,
    downloads one HRRR analysis file and extracts U/V at all active fire
    point locations in a single KD-tree lookup. Nearest cells are found by
    true (great-circle) distance. An hour missing from the archive is skipped
    and counted; any other failure (refused request, unreadable file) raises,
    and a rerun resumes from the cache.

    Parameters
    ----------
    fod_gdf : geopandas.GeoDataFrame
        Fire occurrence points. Required columns:
        - ``geometry``: Point geometry (any projected or geographic CRS).
        - ``date_col``: Ignition date (datetime-compatible).
        - ``pyrome_col``: Pyrome identifier (str or int).
    fire_hours_utc : list of int, optional
        UTC hours to extract. Defaults to ``[19, 20, 21, 22]``
        (13:00–16:00 MDT / 12:00–15:00 MST — peak fire-spread window).
    n_days : int
        Consecutive days to sample per fire (ignition day + n_days-1
        following days). Default 2 captures ignition and early spread.
    date_col : str
        Column name for ignition date in ``fod_gdf``. For FPA-FOD build it with
        :func:`fb_tools.spread.episodes.fod_discovery_dates` (year + day-of-year): the
        ``DISCOVERY_DATE`` text is one day early for most records.
    pyrome_col : str
        Column name for pyrome identifier in ``fod_gdf``.
    cache_dir : Path or str, optional
        GRIB subset cache shared with :func:`hrrr_uv10` (default
        :func:`default_hrrr_cache`; ~2 MB per analysis hour). Cached hours are
        reused; genuine archive gaps are skipped.
    k_neighbors : int
        Number of nearest HRRR grid points to sample per fire location.
        Default 1 (single nearest point). Use 9 (3×3 neighborhood, ~9×9 km
        at 3 km HRRR resolution) to multiply observations without additional
        downloads — all neighbors are extracted from the already-downloaded
        GRIB in one vectorised KD-tree query. Recommended for building
        well-populated wind frequency tables, especially for smaller pyromes.

    Returns
    -------
    pd.DataFrame
        Columns: ``pyrome_id, fire_id, date, utc_hour, lon, lat,
        ws_mph, wd_deg``. One row per (fire × day × UTC-hour × neighbor).

    Raises
    ------
    ValueError
        If no FOD fires fall within the HRRR coverage period.
    RuntimeError
        If no wind records could be extracted (all downloads failed).
    """
    from scipy.spatial import cKDTree

    if fire_hours_utc is None:
        fire_hours_utc = [19, 20, 21, 22]

    # ── Prepare FOD points ─────────────────────────────────────────────────────
    fod = fod_gdf.copy()
    fod[date_col] = pd.to_datetime(fod[date_col])

    n_total = len(fod)
    fod = fod[fod[date_col].dt.year >= HRRR_RELIABLE_YEAR].copy().reset_index(drop=False)
    if fod.empty:
        raise ValueError(
            f"No FOD fires fall within HRRR coverage period ({HRRR_RELIABLE_YEAR}+). "
            f"Input had {n_total} fires."
        )
    print(f"  {len(fod)} / {n_total} fires in HRRR period ({HRRR_RELIABLE_YEAR}+)")

    # Reproject to WGS84 for KD-tree matching
    fod_wgs84 = fod.to_crs("EPSG:4326")
    fire_lons = fod_wgs84.geometry.x.values   # -180/180
    fire_lats = fod_wgs84.geometry.y.values

    # ── Build download schedule ────────────────────────────────────────────────
    # Expand each fire to (n_days × n_fire_hours) schedule entries.
    # Group by unique (target_date, utc_hour) → list of fire positions.
    date_hour_fires: dict[tuple, list[int]] = defaultdict(list)

    for pos, row in fod.iterrows():
        base = row[date_col].normalize()
        for day in range(n_days):
            tdate = base + pd.Timedelta(days=day)
            for utc_h in fire_hours_utc:
                date_hour_fires[(tdate, utc_h)].append(pos)

    unique_pairs = sorted(date_hour_fires.keys())
    n_raw = len(fod) * n_days * len(fire_hours_utc)
    print(f"  {n_raw} raw schedule entries → {len(unique_pairs)} unique (date, hour) downloads")

    cache_dir = Path(cache_dir) if cache_dir is not None else default_hrrr_cache()

    kd_tree = None
    records: list[dict] = []
    n_skip = 0

    # ── Main download loop ─────────────────────────────────────────────────────
    for i, (target_date, utc_hour) in enumerate(unique_pairs):
        dt_str = target_date.strftime("%Y-%m-%d") + f" {utc_hour:02d}:00"

        try:
            grid = hrrr_uv10(dt_str, cache_dir)
        except FileNotFoundError as exc:          # a missing hour; any other failure stops the run
            n_skip += 1
            if n_skip <= 10 or n_skip % 50 == 0:
                print(f"  [{i+1}/{len(unique_pairs)}] SKIP {dt_str}: {exc}")
            continue

        if i % 100 == 0:
            print(f"  [{i+1}/{len(unique_pairs)}] {dt_str}  ({len(records):,} obs so far)")

        # Build KD-tree once (HRRR grid is fixed across all analysis hours)
        if kd_tree is None:
            hrrr_lats = grid["lat"]
            hrrr_lons = grid["lon"]
            kd_tree = cKDTree(_unit_xyz(hrrr_lats, hrrr_lons))
            print(f"  HRRR grid shape: {hrrr_lats.shape} ({hrrr_lats.size:,} grid points)")

        # Extract U and V; lookup fire points
        u_grid, v_grid = grid["u"], grid["v"]
        u_flat = u_grid.ravel()
        v_flat = v_grid.ravel()

        fire_positions = date_hour_fires[(target_date, utc_hour)]
        query_lats = fire_lats[fire_positions]
        query_lons = fire_lons[fire_positions]

        # Query k_neighbors nearest HRRR grid points per fire location.
        # k=1: single nearest point (original behaviour).
        # k=9: 3×3 neighbourhood (~9×9 km at 3 km HRRR resolution) —
        #   multiplies observations by k with no additional downloads.
        _, grid_idx = kd_tree.query(_unit_xyz(query_lats, query_lons), k=k_neighbors)
        # Ensure shape is always (n_fires, k_neighbors) even when k=1
        if k_neighbors == 1:
            grid_idx = grid_idx[:, np.newaxis]

        # Flatten for vectorised UV extraction: shape (n_fires × k_neighbors,)
        grid_idx_flat = grid_idx.ravel()
        u_vals = u_flat[grid_idx_flat]
        v_vals = v_flat[grid_idx_flat]
        ws_mph, wd_deg = uv_to_speed_dir(u_vals, v_vals, "mph")

        for j, pos in enumerate(fire_positions):
            row = fod.iloc[pos]
            base_record = {
                "pyrome_id": row[pyrome_col],
                "fire_id": row.get("index", pos),   # original index if preserved
                "date": target_date.date(),
                "utc_hour": utc_hour,
                "lon": float(fire_lons[pos]),
                "lat": float(fire_lats[pos]),
            }
            for k in range(k_neighbors):
                flat_idx = j * k_neighbors + k
                records.append({
                    **base_record,
                    "ws_mph": float(ws_mph[flat_idx]),
                    "wd_deg": float(wd_deg[flat_idx]),
                })

    if n_skip > 0:
        print(f"  Warning: {n_skip} / {len(unique_pairs)} downloads skipped (file not available)")

    if not records:
        raise RuntimeError(
            "No HRRR wind records extracted. Check network access, "
            "HRRR archive availability, and FOD date range."
        )

    result = pd.DataFrame(records)
    print(
        f"  Done: {len(result):,} wind observations across "
        f"{result['pyrome_id'].nunique()} pyromes"
    )
    return result


def build_wind_cells(
    ws_mph: "pd.Series | np.ndarray",
    wd_deg: "pd.Series | np.ndarray",
    speed_breaks: list[float] | None = None,
    dir_breaks: list[float] | None = None,
    calm_threshold_mph: float = _CALM_THRESHOLD_MPH,
) -> "tuple[np.ndarray, float]":
    """
    Build a NumWindSpeeds × NumWindDirs frequency table from wind observations.

    Each cell contains the percentage of non-calm observations that fell in
    that (speed, direction) bin, matching the ``WindCellValues`` format in
    FSPro input files. Calm observations are excluded from the table and
    reported separately as ``calm_pct``.

    Parameters
    ----------
    ws_mph : array-like
        Wind speed observations in mph.
    wd_deg : array-like
        Wind direction in degrees, meteorological FROM convention (0 = north).
    speed_breaks : list of float, optional
        Upper bounds of each speed bin (mph, inclusive). The last bin
        captures all observations above the second-to-last break.
        Default: ``[5, 10, 15, 20, 25, 30]`` (6 bins, matches FSPro sample).
    dir_breaks : list of float, optional
        Upper bounds of each direction bin (°, inclusive). 0° maps to the
        last (360°) bin. Default: ``[45, 90, 135, 180, 225, 270, 315, 360]``
        (8 bins, N at 360°, matches FSPro sample).
    calm_threshold_mph : float
        Observations with ws_mph below this value are classified as calm and
        excluded from the frequency table. Default 2.0 mph.

    Returns
    -------
    wind_cells : np.ndarray
        Shape ``(NumWindSpeeds, NumWindDirs)``. Values are % frequencies of
        non-calm observations, so the table **sums to ≈ 100 on its own**. Row
        order = ascending speed bin; column order = ascending direction
        azimuth bin.
    calm_pct : float
        Percentage of valid observations below ``calm_threshold_mph``.
        Corresponds to ``CalmValue`` in FSPro input files, which is a
        **separate** field — it is not subtracted from the table. The vendor's
        416 sample has a matrix summing to 99.74 with ``CalmValue: 10.25``,
        confirming the two are independent.

    Notes
    -----
    Observations with a non-finite speed or direction are **missing**, not
    calm, and are excluded from both the table and the ``calm_pct``
    denominator. Treating them as calm (which ``ws >= threshold`` does
    silently, since any comparison against NaN is False) inflated
    ``CalmValue`` by the HRRR gap rate.

    Raises
    ------
    ValueError
        If no non-calm observations remain after filtering.
    """
    if speed_breaks is None:
        speed_breaks = _DEFAULT_SPEED_BREAKS_MPH
    if dir_breaks is None:
        dir_breaks = _DEFAULT_DIR_BREAKS_DEG

    ws = np.asarray(ws_mph, dtype=float)
    wd = np.asarray(wd_deg, dtype=float)

    n_total = len(ws)
    # Missing is not calm.  A NaN speed or direction means HRRR had no value
    # there; folding those into CalmValue would report a gap in the archive as
    # a meteorological calm.
    valid = np.isfinite(ws) & np.isfinite(wd)
    n_missing = int((~valid).sum())
    n_valid = int(valid.sum())
    if n_missing:
        print(
            f"  [build_wind_cells] dropped {n_missing:,} of {n_total:,} "
            "observations with missing speed/direction"
        )

    active = valid & (ws >= calm_threshold_mph)
    n_calm = n_valid - int(active.sum())
    calm_pct = 100.0 * n_calm / n_valid if n_valid > 0 else 0.0

    ws = ws[active]
    wd = wd[active]

    if len(ws) == 0:
        raise ValueError(
            f"No usable observations: {n_total} total, {n_missing} missing, "
            f"{n_calm} below ws_mph {calm_threshold_mph}; "
            "cannot build wind cell table."
        )

    n_speed = len(speed_breaks)
    n_dir = len(dir_breaks)
    speed_arr = np.array(speed_breaks, dtype=float)
    dir_arr = np.array(dir_breaks, dtype=float)

    # Bin speed: upper-bound inclusive; last bin catches all obs above max break
    speed_idx = np.searchsorted(speed_arr, ws, side="left")
    speed_idx = np.clip(speed_idx, 0, n_speed - 1)

    # Bin direction: upper-bound inclusive; 0° treated as 360° (north = last bin)
    wd_adj = wd.copy()
    wd_adj[wd_adj == 0.0] = 360.0
    dir_idx = np.searchsorted(dir_arr, wd_adj, side="left")
    dir_idx = np.clip(dir_idx, 0, n_dir - 1)

    counts = np.zeros((n_speed, n_dir), dtype=float)
    np.add.at(counts, (speed_idx, dir_idx), 1)

    freq_pct = counts / counts.sum() * 100.0
    return freq_pct, calm_pct


def build_pyrome_wind_cells(
    fod_gdf,
    cache_dir: "Path | str | None" = None,
    speed_breaks: "list[float] | None" = None,
    dir_breaks: "list[float] | None" = None,
    date_col: str = "ignition_date",
    pyrome_col: str = "PYROME",
    fire_hours_utc: "list[int] | None" = None,
    n_days: int = 5,
    k_neighbors: int = 9,
    out_dir: "Path | str | None" = None,
    min_obs_warn: int = 100,
    prefix: str = "pyrome",
    season_months: "tuple[int, int] | None" = (4, 10),
) -> "dict[str, np.ndarray]":
    """
    Build per-area wind frequency tables from HRRR data at fire occurrence locations.

    Fetches HRRR 10m winds for all fires, groups observations by the column
    named by ``pyrome_col``, and builds a ``WindCellValues`` array for each
    group. Optionally writes per-group JSON cache files for reuse in FSPro
    input generation.

    The grouping key (``pyrome_col``) can be any categorical column — pyrome
    ID, watershed ID, a constant string for a single-area run, etc.  The
    default name ``"pyrome_id"`` reflects the typical pyrome climatology use
    case but imposes no restriction on the analysis unit.

    For **single-event** parameterization (e.g., recreate a specific historic
    fire for an MTT run), call ``fetch_hrrr_winds_at_fires()`` directly and
    use the raw wind DataFrame; the ``WindCellValues`` table is most useful
    for multi-fire probabilistic FSPro/FSim climatology.

    Parameters
    ----------
    fod_gdf : geopandas.GeoDataFrame
        Fire occurrence points. Requires: geometry, ``date_col``, ``pyrome_col``.
    cache_dir : Path or str, optional
        GRIB subset cache directory (see :func:`hrrr_uv10`).
    speed_breaks : list of float, optional
        Speed bin upper bounds (mph). Default: [5, 10, 15, 20, 25, 30].
    dir_breaks : list of float, optional
        Direction bin upper bounds (°). Default: [45, 90, 135, 180, 225, 270, 315, 360].
    date_col : str
        Ignition date column in ``fod_gdf``. Default ``"ignition_date"``.
    pyrome_col : str
        Grouping column in ``fod_gdf`` (pyrome ID, watershed ID, etc.).
        Default ``"pyrome_id"``.
    fire_hours_utc : list of int, optional
        UTC hours to sample. Default: [19, 20, 21, 22].
    n_days : int
        Days per fire to sample starting from ignition date. Default 5.
    k_neighbors : int
        Nearest HRRR grid points to sample per fire location per download.
        Default 9 (3×3 neighbourhood, ~9×9 km). Passed through to
        :func:`fetch_hrrr_winds_at_fires`. Set to 1 to restore single-point
        behaviour.
    out_dir : Path or str, optional
        If provided, writes ``pyrome_{id}_wind.json`` per group to this
        directory. Load with ``load_pyrome_wind_cells()``.
    min_obs_warn : int
        Print a warning for any group whose **effective** non-calm observation
        count is below this threshold. Default 100. A well-populated 6×8 FSPro
        table typically requires 200+ effective observations; fewer than 100
        produces a sparse distribution unreliable for probabilistic runs.
        Set to 0 to suppress.

        The threshold is applied to ``n_noncalm / k_neighbors``, not the raw
        count. The ``k_neighbors`` samples drawn per fire-hour come from a
        3×3 HRRR neighbourhood spanning ~9 km, which is far inside the
        synoptic decorrelation length — they are pseudo-replicates of one
        wind observation, not independent draws. At ``k_neighbors=9``, 200 raw
        observations are ≈ 22 independent fire-hours.
    season_months : tuple of int, optional
        Inclusive ``(first_month, last_month)`` filter applied to the sampled
        observations. Default ``(4, 10)`` — April through October, matching
        the fire season the ERC arrays are built on. Pass None to keep every
        month. Without this the only temporal filter is ``year >= 2016``, so
        winter fire-hours entered a climatology used to draw fire-season winds.

    Returns
    -------
    dict[str, np.ndarray]
        ``{group_id: wind_cells_array}`` where each array has shape
        ``(NumWindSpeeds, NumWindDirs)``.
    """
    if speed_breaks is None:
        speed_breaks = list(_DEFAULT_SPEED_BREAKS_MPH)
    if dir_breaks is None:
        dir_breaks = list(_DEFAULT_DIR_BREAKS_DEG)

    print("Building wind climatology from HRRR ...")
    wind_df = fetch_hrrr_winds_at_fires(
        fod_gdf,
        fire_hours_utc=fire_hours_utc,
        n_days=n_days,
        date_col=date_col,
        pyrome_col=pyrome_col,
        cache_dir=cache_dir,
        k_neighbors=k_neighbors,
    )

    if season_months is not None:
        first, last = season_months
        months = pd.to_datetime(wind_df["date"]).dt.month
        in_season = (months >= first) & (months <= last)
        n_dropped = int((~in_season).sum())
        if n_dropped:
            print(
                f"  Season filter (months {first}–{last}): dropped {n_dropped:,} "
                f"of {len(wind_df):,} observations"
            )
        wind_df = wind_df[in_season]
        if wind_df.empty:
            raise ValueError(
                f"No observations remain after the months {first}–{last} season "
                "filter. Pass season_months=None to disable it."
            )

    years = pd.to_datetime(wind_df["date"]).dt.year
    year_range = f"{years.min()}–{years.max()}"

    result: dict[str, np.ndarray] = {}
    for group_id, grp in wind_df.groupby("pyrome_id"):
        pid = str(group_id)
        cells, calm_pct = build_wind_cells(
            grp["ws_mph"],
            grp["wd_deg"],
            speed_breaks=speed_breaks,
            dir_breaks=dir_breaks,
        )
        n_noncalm = int(round(len(grp) * (1.0 - calm_pct / 100.0)))
        # The k_neighbors samples per fire-hour are pseudo-replicates: a 3x3
        # HRRR neighbourhood spans ~9 km, well inside the synoptic
        # decorrelation length. Judge sample size on independent fire-hours.
        n_effective = int(n_noncalm / max(k_neighbors, 1))
        if min_obs_warn > 0 and n_effective < min_obs_warn:
            print(
                f"  Warning: group '{pid}' has only {n_effective} effective non-calm "
                f"observations ({n_noncalm} raw / k_neighbors={k_neighbors}, "
                f"calm={calm_pct:.1f}%). "
                f"Recommend ≥{min_obs_warn} for a reliable FSPro climatology table."
            )
        result[pid] = cells
        print(
            f"  Group {pid}: {len(grp):,} obs "
            f"({n_noncalm} non-calm ≈ {n_effective} independent, "
            f"calm={calm_pct:.1f}%) "
            f"→ {cells.shape} wind cell table"
        )

        if out_dir is not None:
            out_path = _write_wind_cells_json(
                pyrome_id=pid,
                wind_cells=cells,
                speed_breaks=speed_breaks,
                dir_breaks=dir_breaks,
                calm_pct=calm_pct,
                n_obs=len(grp),
                years_covered=year_range,
                out_dir=Path(out_dir),
                prefix=prefix,
            )
            print(f"    → {out_path.name}")

    return result


def _write_wind_cells_json(
    pyrome_id: str,
    wind_cells: np.ndarray,
    speed_breaks: list[float],
    dir_breaks: list[float],
    calm_pct: float,
    n_obs: int,
    years_covered: str,
    out_dir: Path,
    prefix: str = "pyrome",
) -> Path:
    """Write per-area wind cells to JSON cache file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "pyrome_id": pyrome_id,
        "NumWindSpeeds": len(speed_breaks),
        "NumWindDirs": len(dir_breaks),
        "WindSpeedBreaks_mph": speed_breaks,
        "WindDirBreaks_deg": dir_breaks,
        "WindCellValues": wind_cells.tolist(),
        "CalmValue": round(calm_pct, 4),
        "n_observations": n_obs,
        "years_covered": years_covered,
    }
    out_path = out_dir / f"{prefix}_{pyrome_id}_wind.json"
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    return out_path


def load_pyrome_wind_cells(
    pyrome_id: "str | int",
    cache_dir: "Path | str",
    return_meta: bool = False,
    prefix: str = "pyrome",
) -> "np.ndarray | dict":
    """
    Load a cached wind frequency table from JSON.

    Parameters
    ----------
    pyrome_id : str or int
        Group identifier matching the JSON filename prefix (pyrome ID,
        watershed ID, etc.).
    cache_dir : Path or str
        Directory containing ``pyrome_{id}_wind.json`` files (written by
        ``build_pyrome_wind_cells()``).
    return_meta : bool
        If ``False`` (default), return only the ``(NumWindSpeeds, NumWindDirs)``
        frequency array — backward-compatible.  If ``True``, return the full
        metadata dict with keys: ``pyrome_id``, ``NumWindSpeeds``,
        ``NumWindDirs``, ``WindSpeedBreaks_mph``, ``WindDirBreaks_deg``,
        ``WindCellValues`` (np.ndarray), ``CalmValue``, ``n_observations``,
        ``years_covered``.

    Returns
    -------
    np.ndarray or dict
        Frequency table array, or full metadata dict when ``return_meta=True``.

    Raises
    ------
    FileNotFoundError
        If no cached file exists for this group.
    """
    path = Path(cache_dir) / f"{prefix}_{pyrome_id}_wind.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No wind cells cache for '{pyrome_id}' in {cache_dir}.\n"
            "Run build_pyrome_wind_cells() first to generate the cache."
        )
    with open(path) as f:
        data = json.load(f)
    if not return_meta:
        return np.array(data["WindCellValues"], dtype=float)
    data["WindCellValues"] = np.array(data["WindCellValues"], dtype=float)
    return data


def dominant_wind_direction(
    pyrome_id: "str | int",
    cache_dir: "Path | str",
) -> float:
    """
    Return the dominant wind direction (degrees FROM) for a cached pyrome.

    Loads the cached ``WindCellValues`` rose, sums frequency across all wind
    speed bins to get a per-direction marginal distribution, and returns the
    azimuth of the centre of the highest-frequency direction bin.

    Direction bins are defined by ``WindDirBreaks_deg`` (upper bounds); bin
    *i* spans ``(breaks[i-1], breaks[i]]`` with the first bin starting at 0°.
    The returned value uses the meteorological FROM convention (0/360 = north).

    Parameters
    ----------
    pyrome_id : str or int
        Group identifier matching the JSON filename prefix.
    cache_dir : Path or str
        Directory containing ``pyrome_{id}_wind.json`` files.

    Returns
    -------
    float
        Dominant wind direction in degrees FROM (0–360).

    Raises
    ------
    FileNotFoundError
        If no cached file exists for this group.
    """
    meta = load_pyrome_wind_cells(pyrome_id, cache_dir, return_meta=True)
    cells = np.asarray(meta["WindCellValues"], dtype=float)
    breaks = list(meta["WindDirBreaks_deg"])

    # Marginal frequency per direction bin (sum across speed bins)
    dir_freq = cells.sum(axis=0)
    dom_idx = int(np.argmax(dir_freq))

    lower = 0.0 if dom_idx == 0 else float(breaks[dom_idx - 1])
    upper = float(breaks[dom_idx])
    return round((lower + upper) / 2.0, 1)


def build_hrrr_wind_percentiles(
    hrrr_df: "pd.DataFrame",
    percentiles: "list[float] | None" = None,
    pyrome_col: str = "pyrome_id",
    ws_col: str = "ws_mph",
    wd_col: str = "wd_deg",
    drop_calm: bool = True,
) -> "dict[str, dict]":
    """
    Per-pyrome wind speed percentiles from raw HRRR fire-hour observations.

    Intended to supply ``WIND_SPEED`` values to
    :func:`fb_tools.weather.gridmet.build_flammap_scenario_cache` via its
    ``wind_percentiles`` argument.  Sampling HRRR at 10m during the fire-hour
    UTC window (19–22Z) at FOD points yields a distribution that retains the
    peak-hour extremes a RAWS station would record — avoiding the smoothing
    imposed by GridMET daily-mean ``vs``.

    Parameters
    ----------
    hrrr_df : pd.DataFrame
        Output of :func:`fetch_hrrr_winds_at_fires`. Required columns:
        ``pyrome_col``, ``ws_col``, ``wd_col``.
    percentiles : list of float, optional
        Percentiles in [0, 1].  Default ``[0.25, 0.50, 0.75, 0.90, 0.97]``.
    pyrome_col, ws_col, wd_col : str
        Column names in ``hrrr_df``.
    drop_calm : bool
        If True (default), exclude observations below ``_CALM_THRESHOLD_MPH``
        (2 mph) from the speed distribution.  Calm hours rarely drive fire
        spread and inflate the low end of the percentile curve.

    Returns
    -------
    dict[str, dict]
        ``{pyrome_id: {"ws_mph": {"p25": v, "p50": v, ...},
                        "wd_deg_mean": v, "n_obs": n}}``.
        The shape matches :func:`~fb_tools.weather.gridmet.build_gridmet_wind_percentiles`
        so the two are interchangeable in downstream callers.

    Examples
    --------
    >>> wind_df = fetch_hrrr_winds_at_fires(fod_gdf, k_neighbors=9)
    >>> wind_pcts = build_hrrr_wind_percentiles(wind_df)
    >>> build_flammap_scenario_cache(df, wind_percentiles=wind_pcts, ...)
    """
    if percentiles is None:
        percentiles = [0.25, 0.50, 0.75, 0.90, 0.97]

    result: dict[str, dict] = {}
    for pid, grp in hrrr_df.groupby(pyrome_col):
        sub = grp.dropna(subset=[ws_col, wd_col])
        if drop_calm:
            sub = sub[sub[ws_col] >= _CALM_THRESHOLD_MPH]
        if sub.empty:
            continue

        ws = sub[ws_col].values
        wd_rad = np.radians(sub[wd_col].values)
        wd_mean = float(
            (np.degrees(np.arctan2(np.nanmean(np.sin(wd_rad)),
                                    np.nanmean(np.cos(wd_rad)))) + 360) % 360
        )

        ws_pcts = {
            f"p{int(round(p * 100))}": round(float(np.nanpercentile(ws, p * 100)), 1)
            for p in percentiles
        }

        result[str(pid)] = {
            "ws_mph": ws_pcts,
            "wd_deg_mean": round(wd_mean, 1),
            "n_obs": int(len(sub)),
        }

    print(f"  [build_hrrr_wind_percentiles] {len(result)} pyromes × {len(percentiles)} percentiles")
    return result


def wind_percentiles_from_cell_cache(
    cache_dir: "Path | str",
    percentiles: "list[float] | None" = None,
    include_calm: bool = False,
) -> "dict[str, dict]":
    """
    Approximate per-pyrome wind percentiles from cached ``WindCellValues``.

    Useful when the raw HRRR observations (output of
    :func:`fetch_hrrr_winds_at_fires`) are no longer available but the
    binned wind-cell cache files from :func:`build_pyrome_wind_cells` exist.
    Each speed bin is treated as a mass centered at its upper break; the
    cumulative mass vs. speed curve is linearly interpolated to the target
    percentile.  Accuracy is limited by the bin resolution (default 5 mph).

    Parameters
    ----------
    cache_dir : Path or str
        Directory containing ``pyrome_{id}_wind.json`` files.
    percentiles : list of float, optional
        Percentiles in [0, 1].  Default ``[0.25, 0.50, 0.75, 0.90, 0.97]``.
    include_calm : bool
        If True, prepend the ``CalmValue`` as zero-speed mass before
        interpolation.  Default False — matches
        :func:`build_hrrr_wind_percentiles`, which drops calm obs.

    Returns
    -------
    dict[str, dict]
        ``{pyrome_id: {"ws_mph": {"p25": v, ...}, "wd_deg_mean": v, "n_obs": n}}``.
        ``wd_deg_mean`` is None (cell-table loses the raw direction distribution).
    """
    if percentiles is None:
        percentiles = [0.25, 0.50, 0.75, 0.90, 0.97]

    cache_dir = Path(cache_dir)
    files = sorted(cache_dir.glob("pyrome_*[0-9]_wind.json"))
    result: dict[str, dict] = {}

    for path in files:
        with open(path) as f:
            data = json.load(f)

        pid = str(data["pyrome_id"])
        cells = np.asarray(data["WindCellValues"], dtype=float)
        speed_breaks = np.asarray(data["WindSpeedBreaks_mph"], dtype=float)
        calm_pct = float(data.get("CalmValue", 0.0))

        # Sum across direction → fractional mass per speed bin
        row_mass = cells.sum(axis=1)
        total = row_mass.sum() + (calm_pct if include_calm else 0.0)
        if total <= 0:
            continue

        if include_calm:
            speeds = np.concatenate(([0.0], speed_breaks))
            masses = np.concatenate(([calm_pct], row_mass)) / total
        else:
            speeds = speed_breaks
            masses = row_mass / total

        cdf = np.cumsum(masses)
        ws_pcts = {
            f"p{int(round(p * 100))}": round(float(np.interp(p, cdf, speeds)), 1)
            for p in percentiles
        }

        result[pid] = {
            "ws_mph": ws_pcts,
            "wd_deg_mean": None,
            "n_obs": int(data.get("n_observations", 0)),
        }

    print(f"  [wind_percentiles_from_cell_cache] {len(result)} pyromes × {len(percentiles)} percentiles")
    return result


def build_flammap_wind_data(
    hrrr_df: "pd.DataFrame",
    start_date: str,
    end_date: str,
    fire_hours_local: "list[int] | None" = None,
    cloud_cover: int = 0,
) -> "tuple[list[tuple], int]":
    """
    Build a FlamMap ``WIND_DATA`` block from HRRR fire-hour wind records.

    Converts a DataFrame of HRRR-extracted winds (output of
    :func:`fetch_hrrr_winds_at_fires`) into ``WIND_DATA`` rows suitable for
    embedding in a FlamMap conditioning-period input file alongside a
    ``WEATHER_DATA`` block.

    Only fire-hour records within the requested date range are written.
    FlamMap allows small gaps in ``WIND_DATA``, so overnight hours with no
    HRRR coverage are simply omitted.

    Row format (6 values per record):
    ``Mth Day Hour Speed(mph) Direction(deg) CloudCover(%)``

    Where ``Hour`` is in HHMM format (e.g., 1300 = 13:00).

    Parameters
    ----------
    hrrr_df : pd.DataFrame
        DataFrame with at minimum columns ``datetime`` (or ``date`` + ``hour``),
        ``ws_mph``, and ``wd_deg``. Typically the output of
        :func:`fetch_hrrr_winds_at_fires` or similar.
    start_date : str
        Start date inclusive (``"YYYY-MM-DD"``).
    end_date : str
        End date inclusive (``"YYYY-MM-DD"``).
    fire_hours_local : list of int, optional
        Local hours (0–23) to include. Defaults to ``[13, 14, 15, 16]``
        (1300–1600 local, the standard fire-behavior window).
    cloud_cover : int
        Cloud cover percent (0–100) to assign to all records when not
        available in ``hrrr_df``. Default 0.

    Returns
    -------
    tuple[list[tuple], int]
        ``(rows, n_records)`` where each row is a 6-element tuple
        ``(Mth, Day, HHMM, ws_mph_int, wd_deg_int, cc)`` and
        ``n_records`` equals ``len(rows)``.

    Raises
    ------
    ValueError
        If no records are found for the given date range / fire hours.
    """
    import pandas as pd

    if fire_hours_local is None:
        fire_hours_local = [13, 14, 15, 16]

    df = hrrr_df.copy()

    # Normalise datetime column
    if "datetime" in df.columns:
        df["_dt"] = pd.to_datetime(df["datetime"])
    elif "date" in df.columns and "hour" in df.columns:
        df["_dt"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    else:
        raise KeyError("hrrr_df must have a 'datetime' column or both 'date' and 'hour' columns")

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(hours=23)

    df = df[(df["_dt"] >= start) & (df["_dt"] <= end)].copy()
    if df.empty:
        raise ValueError(f"No HRRR records in {start_date} – {end_date}")

    # Filter to fire hours
    df["_hour"] = df["_dt"].dt.hour
    df = df[df["_hour"].isin(fire_hours_local)]
    if df.empty:
        raise ValueError(
            f"No records for fire hours {fire_hours_local} in {start_date} – {end_date}"
        )

    cc_col = "cloud_cover" if "cloud_cover" in df.columns else None
    rows: list[tuple] = []
    for _, row in df.sort_values("_dt").iterrows():
        hhmm = int(row["_hour"]) * 100  # e.g. hour 13 → 1300
        cc = int(round(float(row[cc_col]))) if cc_col else cloud_cover
        rows.append((
            int(row["_dt"].month),
            int(row["_dt"].day),
            hhmm,
            int(round(float(row["ws_mph"]))),
            int(round(float(row["wd_deg"]))),
            cc,
        ))

    return rows, len(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Episode wind: gridded 10 m U/V over a run domain, fetched by byte range (no herbie)
# ═══════════════════════════════════════════════════════════════════════════════

def hrrr_url(dt, product: str = "wrfsfcf00") -> str:
    """AWS URL of one HRRR CONUS GRIB2 file (analysis hour ``dt``, UTC)."""
    dt = pd.Timestamp(dt)
    return f"{HRRR_AWS}/hrrr.{dt:%Y%m%d}/conus/hrrr.t{dt:%H}z.{product}.grib2"


def _uv10_byte_ranges(idx_text: str) -> list[tuple[int, int | None]]:
    """``(start, end)`` byte ranges of the UGRD/VGRD 10 m messages in a ``.idx``; ``end`` is None for a last message."""
    return _field_byte_ranges(idx_text, HRRR_FIELDS["uv10"])


def _get_retry(url, *, attempts: int = 4, wait_s: float = 2.0, **kwargs):
    """``requests.get`` that retries dropped connections, timeouts and 5xx replies with a doubling wait."""
    import time
    import requests

    for k in range(attempts):
        try:
            r = requests.get(url, **kwargs)
            if r.status_code < 500 or k == attempts - 1:
                return r
        except (requests.ConnectionError, requests.Timeout):
            if k == attempts - 1:
                raise
        time.sleep(wait_s * 2 ** k)


def hrrr_uv10(dt, cache_dir=None, *, timeout: int = 60) -> dict:
    """
    One HRRR analysis hour's 10 m wind on the native grid.

    Parameters
    ----------
    dt : datetime-like
        Analysis hour, UTC.
    cache_dir : Path, optional
        Where the two-message GRIB2 subset is kept (``hrrr.<ymd>.t<hh>z.uv10.grib2``);
        default :func:`default_hrrr_cache`.

    Returns
    -------
    dict
        ``u, v`` (m/s, float32, earth-relative: toward east and north), ``lat, lon``
        (degrees; ``lon`` as stored, 0–360).

    Raises
    ------
    FileNotFoundError
        The hour is not in the archive (HTTP 404).
    PermissionError
        The archive refused the request (HTTP 403) — never read as a missing hour.
    """
    return _read_uv10_grib(hrrr_field_file(dt, "uv10", 0, cache_dir, timeout=timeout))


def _read_uv10_grib(fp) -> dict:
    import xarray as xr
    ds = xr.open_dataset(fp, engine="cfgrib", backend_kwargs={"indexpath": ""})
    try:
        u, v = _extract_uv(ds)
        lon = np.asarray(ds["longitude"].values, dtype="float64")
        g = next(iter(ds.data_vars.values())).attrs
        if g.get("GRIB_uvRelativeToGrid") == 1:           # HRRR stores grid-relative components
            if g.get("GRIB_gridType") != "lambert":
                raise ValueError(f"grid-relative winds on an unsupported grid: {g.get('GRIB_gridType')}")
            u, v = grid_to_earth_winds(u, v, lon, g["GRIB_LoVInDegrees"], g["GRIB_Latin1InDegrees"],
                                       g["GRIB_Latin2InDegrees"])
        return {"u": np.asarray(u, dtype="float32"), "v": np.asarray(v, dtype="float32"),
                "lat": np.asarray(ds["latitude"].values, dtype="float64"), "lon": lon}
    finally:
        ds.close()


def fetch_hrrr_wind_grid(times, bounds_lonlat, cache_dir=None, *, n_threads: int = 4,
                         max_gap_h: int = 3, verbose: bool = True) -> dict:
    """
    Hourly HRRR 10 m U/V on the native cells covering a lon/lat box.

    Parameters
    ----------
    times : DatetimeIndex
        Hourly UTC analysis times (e.g. an episode frame's ``datetime_utc``).
    bounds_lonlat : tuple
        ``(min_lon, min_lat, max_lon, max_lat)``, longitudes in −180..180.
    cache_dir : Path, optional
        GRIB subset cache; default :func:`default_hrrr_cache`.
    n_threads : int
        Concurrent downloads (network-bound; ~2 MB per hour).
    max_gap_h : int
        Longest run of missing hours to interpolate linearly; longer raises.

    Returns
    -------
    dict
        ``u, v`` float32 ``(n_hours, ny, nx)`` m/s; ``lat, lon`` ``(ny, nx)`` with
        ``lon`` in −180..180; ``times``; ``missing`` (list of interpolated hours).
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    times = pd.DatetimeIndex(times)
    if times.min() < HRRR_ARCHIVE_START:
        raise ValueError(f"HRRR archive starts {HRRR_ARCHIVE_START.date()}; asked for {times.min()}")

    min_lon, min_lat, max_lon, max_lat = bounds_lonlat
    box, lock = {}, Lock()          # the crop window, set from the first hour read (the grid is fixed)

    def one(t):
        """One hour cropped to the box, so the CONUS arrays (about 45 MB an hour) are not all held at once."""
        try:
            g = hrrr_uv10(t, cache_dir)
        except FileNotFoundError:
            return t, None
        with lock:
            if not box:
                lon = ((g["lon"] + 180.0) % 360.0) - 180.0
                inside = (lon >= min_lon) & (lon <= max_lon) & (g["lat"] >= min_lat) & (g["lat"] <= max_lat)
                if not inside.any():
                    raise ValueError(f"No HRRR cells inside {bounds_lonlat}")
                rr, cc = np.where(inside)
                sl = (slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1))
                box.update(sl=sl, lat=g["lat"][sl].copy(), lon=lon[sl].copy())
        return t, (g["u"][box["sl"]].copy(), g["v"][box["sl"]].copy())

    with ThreadPoolExecutor(max(1, n_threads)) as ex:
        got = dict(ex.map(one, times))
    if not box:
        raise RuntimeError(f"No HRRR hours retrieved for {times[0]}..{times[-1]}")
    lat, lon = box["lat"], box["lon"]

    u = np.full((len(times), *lat.shape), np.nan, dtype="float32")
    v = u.copy()
    missing = []
    for i, t in enumerate(times):
        if got[t] is None:
            missing.append(t)
            continue
        u[i], v[i] = got[t]
    if missing:
        flags = np.isin(times, pd.DatetimeIndex(missing))
        gap = longest_true_run(flags)
        if gap > max_gap_h:
            raise ValueError(f"HRRR gap of {gap} h in {times[0]}..{times[-1]} (max_gap_h={max_gap_h})")
        for arr in (u, v):
            flat = pd.DataFrame(arr.reshape(len(times), -1)).interpolate(limit_direction="both")
            arr[:] = flat.to_numpy(dtype="float32").reshape(arr.shape)
    if verbose:
        print(f"[fetch_hrrr_wind_grid] {len(times)} h, {lat.shape[0]}x{lat.shape[1]} cells, "
              f"{len(missing)} missing hour(s) interpolated")
    return {"u": u, "v": v, "lat": lat, "lon": lon, "times": times, "missing": missing}


# ═══════════════════════════════════════════════════════════════════════════════
# Point sampling: any fields, any points, any UTC valid hours
# ═══════════════════════════════════════════════════════════════════════════════

# field name -> (GRIB variable, level) as written in the .idx; "uv10" is the U/V pair, kept in one file
HRRR_FIELDS = {"uv10": (("UGRD", "10 m above ground"), ("VGRD", "10 m above ground")),
               "gust": (("GUST", "surface"),)}


def _field_byte_ranges(idx_text: str, messages) -> list[tuple[int, int | None]]:
    """Byte ranges of the ``(variable, level)`` messages in a ``.idx``, in index order; raises unless each is found once."""
    recs = [l.split(":") for l in idx_text.strip().splitlines() if l.strip()]
    starts = [int(r[1]) for r in recs]
    out = [(starts[i], starts[i + 1] - 1 if i + 1 < len(starts) else None)
           for i, r in enumerate(recs) if (r[3], r[4]) in messages]
    if len(out) != len(messages):
        raise ValueError(f"Expected {len(messages)} message(s) {messages} in the index; found {len(out)}")
    return out


def hrrr_field_file(valid_time, field: str = "uv10", fxx: int = 0, cache_dir=None, *, timeout: int = 60) -> Path:
    """
    Download (or find in the cache) the GRIB2 subset holding one HRRR field at one valid hour.

    Parameters
    ----------
    valid_time : datetime-like
        Valid hour, UTC. The file read is the run started ``fxx`` hours earlier.
    field : str
        A key of :data:`HRRR_FIELDS` (``"uv10"``: 10 m U and V; ``"gust"``: surface gust potential).
    fxx : int
        Forecast hour: 0 = analysis, 1 = one-hour forecast, ...
    cache_dir : Path, optional
        Default :func:`default_hrrr_cache`. Analysis U/V keeps the name :func:`hrrr_uv10` uses, so the
        two share files.

    Returns
    -------
    Path of the cached file.

    Raises
    ------
    FileNotFoundError (HTTP 404, hour not in the archive) or PermissionError (HTTP 403).
    """
    valid_time = pd.Timestamp(valid_time)
    valid_time = valid_time.tz_convert("UTC").tz_localize(None) if valid_time.tzinfo else valid_time
    run = valid_time - pd.Timedelta(hours=fxx)
    cache_dir = Path(cache_dir) if cache_dir is not None else default_hrrr_cache()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = field if fxx == 0 else f"f{fxx:02d}.{field}"
    fp = cache_dir / f"hrrr.{run:%Y%m%d}.t{run:%H}z.{tag}.grib2"
    if fp.exists():
        return fp
    url = hrrr_url(run, f"wrfsfcf{fxx:02d}")
    r = _get_retry(url + ".idx", timeout=timeout)
    if r.status_code == 404:
        raise FileNotFoundError(f"No HRRR f{fxx:02d} file valid {valid_time}: {url}")
    if r.status_code == 403:
        raise PermissionError(f"HRRR archive refused the request for {valid_time} (HTTP 403): {url}")
    r.raise_for_status()
    buf = b""
    for a, b in _field_byte_ranges(r.text, HRRR_FIELDS[field]):
        g = _get_retry(url, headers={"Range": f"bytes={a}-{'' if b is None else b}"}, timeout=timeout)
        g.raise_for_status()
        buf += g.content
    tmp = fp.with_suffix(".part")
    tmp.write_bytes(buf)
    tmp.replace(fp)
    return fp


def _read_scalar_grib(fp) -> dict:
    """The single field of a one-message GRIB subset, with its grid."""
    import xarray as xr
    ds = xr.open_dataset(fp, engine="cfgrib", backend_kwargs={"indexpath": ""})
    try:
        (name,) = list(ds.data_vars)
        return {"values": np.asarray(ds[name].values, dtype="float32"),
                "lat": np.asarray(ds["latitude"].values, dtype="float64"),
                "lon": np.asarray(ds["longitude"].values, dtype="float64")}
    finally:
        ds.close()


def hrrr_fields(valid_time, fields=("uv10", "gust"), fxx: int = 0, cache_dir=None) -> dict:
    """
    HRRR fields on the native grid at one valid hour.

    Returns ``lat``, ``lon`` (as stored, 0-360) and, per requested field, ``u`` and ``v`` (``"uv10"``;
    m/s, earth-relative) or the field's own name (``"gust"``, m/s).
    """
    out = {}
    for f in fields:
        fp = hrrr_field_file(valid_time, f, fxx, cache_dir)
        g = _read_uv10_grib(fp) if f == "uv10" else _read_scalar_grib(fp)
        out.setdefault("lat", g["lat"]); out.setdefault("lon", g["lon"])
        if f == "uv10":
            out["u"], out["v"] = g["u"], g["v"]
        else:
            out[f] = g["values"]
    return out


_SAMPLE_COLUMNS = {"uv10": ("u10_ms", "v10_ms"), "gust": ("gust_ms",)}


def sample_hrrr_at_points(points, times, *, fields=("uv10", "gust"), fxx: int = 0, fill_fxx: "int | None" = None,
                          id_col: str = "id", lon_col: str = "lon", lat_col: str = "lat",
                          time_col: str = "valid_time_utc", cache_dir=None, keep_grib: bool = True,
                          checkpoint_dir=None, n_threads: int = 4, verbose: bool = True) -> pd.DataFrame:
    """
    Hourly HRRR values at arbitrary points and UTC valid hours (nearest native cell).

    Parameters
    ----------
    points : DataFrame
        One row per point: ``id_col``, ``lon_col``, ``lat_col`` (WGS 84 degrees, lon -180..180).
    times : DatetimeIndex or DataFrame
        A DatetimeIndex samples every point at every hour. A DataFrame of (``id_col``, ``time_col``)
        pairs samples each point at its own hours only. Times are UTC valid hours (naive or UTC-aware,
        on the hour). Hours before :data:`HRRR_ARCHIVE_START` are returned empty, not requested.
    fields : sequence of str
        Keys of :data:`HRRR_FIELDS`.
    fxx : int
        Forecast hour read for every valid hour (0 = analysis).
    fill_fxx : int, optional
        Forecast hour read instead when the ``fxx`` file is not in the archive; the row's ``fxx``
        column says which one supplied it.
    cache_dir : Path, optional
        GRIB subset cache; default :func:`default_hrrr_cache`.
    keep_grib : bool
        False deletes each subset after reading (a file already in the cache is never deleted);
        use with ``checkpoint_dir`` so the values are kept. A full CONUS message is downloaded per field and hour whatever the
        number of points (U/V 2.4 MB, gust about 1.2 MB), so cost scales with distinct hours.
    checkpoint_dir : Path, optional
        If given, each UTC month's rows are written to ``hrrr_points_YYYYMM.parquet`` there as it
        completes, and a month already present is read back instead of fetched (resume), provided
        the file holds every requested point-hour of that month; otherwise the month is fetched again.
    n_threads : int
        Concurrent downloads; decoding is serial.

    Returns
    -------
    DataFrame
        ``id_col``, ``time_col`` (UTC-aware), one column per field component (``u10_ms``, ``v10_ms``,
        ``gust_ms``), ``wind10m_ms`` and ``wind_dir_deg`` (meteorological FROM) when ``"uv10"`` is
        requested, ``fxx`` (forecast hour that supplied the row; <NA> where the hour is missing, with
        NaN values), ``grid_km`` (distance from the point to the cell centre used).
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.spatial import cKDTree

    pts = points[[id_col, lon_col, lat_col]].drop_duplicates(id_col).reset_index(drop=True)
    if isinstance(times, pd.DataFrame):
        req = times[[id_col, time_col]].copy()
    else:
        t = pd.DatetimeIndex(times)
        req = pd.DataFrame({id_col: np.repeat(pts[id_col].to_numpy(), len(t)), time_col: np.tile(t, len(pts))})
    tt = pd.to_datetime(req[time_col], utc=True)
    if (tt != tt.dt.floor("h")).any():
        raise ValueError("times must be on the hour (HRRR valid hours)")
    req[time_col] = tt
    req = req.drop_duplicates().merge(pts.reset_index().rename(columns={"index": "_p"})[[id_col, "_p"]], on=id_col, how="left")
    if req["_p"].isna().any():
        raise ValueError(f"{int(req['_p'].isna().sum())} requested rows name a point that is not in `points`")
    req["_p"] = req["_p"].astype(int)
    value_cols = [c for f in fields for c in _SAMPLE_COLUMNS[f]]
    start_utc = HRRR_ARCHIVE_START.tz_localize("UTC")
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = {"tree_shape": None, "idx": None, "km": None}

    def download(vt):
        """Files of one valid hour: (fxx used, {field: path}) or (None, {}) when neither forecast hour exists."""
        for fx in [fxx] + ([fill_fxx] if fill_fxx is not None else []):
            try:
                return vt, fx, {f: hrrr_field_file(vt, f, fx, cache_dir) for f in fields}
            except FileNotFoundError:
                continue
        return vt, None, {}

    def nearest(g):
        if state["tree_shape"] != g["lat"].shape:                  # the grid is fixed; built once
            d, i = cKDTree(_unit_xyz(g["lat"], g["lon"])).query(_unit_xyz(pts[lat_col], pts[lon_col]))
            state.update(tree_shape=g["lat"].shape, idx=i, km=2 * np.arcsin(np.clip(d / 2, 0, 1)) * 6371.0)
        return state["idx"]

    def one_month(part):
        hours = sorted(h for h in part[time_col].unique() if h >= start_utc)
        cache = Path(cache_dir) if cache_dir is not None else default_hrrr_cache()
        had = set(cache.glob("*.grib2")) if not keep_grib and cache.exists() else set()
        vals = {}
        with ThreadPoolExecutor(max(1, n_threads)) as ex:
            for vt, fx, files in ex.map(download, hours):
                if fx is None:
                    continue
                row = {}
                for f, fp in files.items():
                    g = _read_uv10_grib(fp) if f == "uv10" else _read_scalar_grib(fp)
                    i = nearest(g)
                    if f == "uv10":
                        row["u10_ms"], row["v10_ms"] = g["u"].ravel()[i], g["v"].ravel()[i]
                    else:
                        row[_SAMPLE_COLUMNS[f][0]] = g["values"].ravel()[i]
                    if not keep_grib and fp not in had:
                        fp.unlink()
                vals[vt] = (fx, row)
        out = part.copy()
        for c in value_cols:
            out[c] = np.nan
        out["fxx"] = pd.array([pd.NA] * len(out), dtype="Int64")
        for vt, sub in out.groupby(time_col).groups.items():
            if vt in vals:
                fx, row = vals[vt]
                p = out.loc[sub, "_p"].to_numpy()
                for c in value_cols:
                    out.loc[sub, c] = row[c][p]
                out.loc[sub, "fxx"] = fx
        out["grid_km"] = state["km"][out["_p"].to_numpy()] if state["km"] is not None else np.nan
        if "uv10" in fields:
            out["wind10m_ms"], out["wind_dir_deg"] = uv_to_speed_dir(out["u10_ms"], out["v10_ms"])
        return out.drop(columns="_p"), len(hours), len(vals)

    parts, n_hours, n_got = [], 0, 0
    month = req[time_col].dt.strftime("%Y%m")
    for ym, part in req.groupby(month, sort=True):
        fp = checkpoint_dir / f"hrrr_points_{ym}.parquet" if checkpoint_dir is not None else None
        if fp is not None and fp.exists():
            done = part[[id_col, time_col]].merge(pd.read_parquet(fp), on=[id_col, time_col], how="left", indicator=True)
            if (done["_merge"] == "both").all():                    # a file from a smaller request is fetched again
                parts.append(done.drop(columns="_merge"))
                continue
        out, nh, ng = one_month(part)
        n_hours, n_got = n_hours + nh, n_got + ng
        if fp is not None:
            tmp = fp.with_suffix(".part"); out.to_parquet(tmp, index=False); tmp.replace(fp)
        if verbose:
            print(f"  [sample_hrrr_at_points] {ym}: {ng} of {nh} hour(s) read, {len(out):,} point-hours", flush=True)
        parts.append(out)
    res = pd.concat(parts, ignore_index=True) if parts else req.drop(columns="_p")
    if verbose:
        filled = int((res["fxx"] == fill_fxx).sum()) if fill_fxx is not None else 0
        print(f"[sample_hrrr_at_points] {len(res):,} point-hours at {len(pts):,} points; fetched {n_got} of {n_hours} "
              f"hour(s) this call; {int(res['fxx'].isna().sum()):,} point-hours empty, {filled:,} from f{fill_fxx or 0:02d}")
    return res.sort_values([id_col, time_col]).reset_index(drop=True)


def summarise_wind_windows(hourly, windows, *, id_col: str = "id", time_col: str = "valid_time_utc",
                           start_col: str = "start_utc", end_col: str = "end_utc", speed_col: str = "wind10m_ms",
                           dir_col: str = "wind_dir_deg", gust_col: "str | None" = "gust_ms",
                           prefix: str = "") -> pd.DataFrame:
    """
    Summarise hourly wind at points over one time window per row.

    Parameters
    ----------
    hourly : DataFrame
        ``id_col``, ``time_col``, ``speed_col``, ``dir_col`` (meteorological FROM) and optionally
        ``gust_col``; e.g. :func:`sample_hrrr_at_points` output, in any speed unit or height.
    windows : DataFrame
        ``id_col``, ``start_col``, ``end_col``; hourly stamps from start to end, both included, are used.
    prefix : str
        Prepended to the output column names.

    Returns
    -------
    DataFrame indexed like ``windows``: ``wind_max``, ``wind_mean``, ``gust_max`` (if ``gust_col``),
    ``wind_dir_deg`` (direction of the mean wind vector, so strong hours weigh more; NaN if the vector
    is zero), ``hours`` (stamps with a wind value). Units follow the inputs. Missing hours are skipped.
    """
    h = hourly.dropna(subset=[speed_col]).copy()
    h[time_col] = pd.to_datetime(h[time_col], utc=True)
    by_id = {k: g.sort_values(time_col) for k, g in h.groupby(id_col)}
    start, end = pd.to_datetime(windows[start_col], utc=True), pd.to_datetime(windows[end_col], utc=True)
    cols = ["wind_max", "wind_mean"] + (["gust_max"] if gust_col else []) + ["wind_dir_deg", "hours"]
    out = np.full((len(windows), len(cols)), np.nan)
    out[:, -1] = 0
    for k, (pid, a, b) in enumerate(zip(windows[id_col].to_numpy(), start, end)):
        g = by_id.get(pid)
        if g is None:
            continue
        t = g[time_col]
        w = g[(t >= a) & (t <= b)]
        if w.empty:
            continue
        ws = w[speed_col].to_numpy(dtype="float64")
        u, v = speed_dir_to_uv(ws, w[dir_col].to_numpy(dtype="float64"))
        um, vm = u.mean(), v.mean()
        wd = uv_to_speed_dir(um, vm)[1] if np.hypot(um, vm) > 1e-9 else np.nan
        row = [ws.max(), ws.mean()] + ([np.nanmax(w[gust_col].to_numpy(dtype="float64")) if w[gust_col].notna().any() else np.nan]
                                       if gust_col else []) + [wd, len(ws)]
        out[k] = row
    res = pd.DataFrame(out, index=windows.index, columns=[prefix + c for c in cols])
    res[prefix + "hours"] = res[prefix + "hours"].astype(int)
    return res
