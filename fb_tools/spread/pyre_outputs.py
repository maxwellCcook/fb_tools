"""
Read, summarize, and aggregate pyretechnics realizations.

Per realization ``run_realization`` writes ``time_of_arrival`` (minutes),
``fire_type``, ``spread_rate`` (m/min), ``fireline_intensity`` (kW/m) and
``flame_length`` (m), NaN outside the burn. This module turns those into
per-realization metrics (growth, arrival at zones, firebrand production),
exactly paired deltas, and the ensemble rasters: burn probability, arrival
probability by day, mean arrival, mean flame length, expected firebrands.
Engine-free.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.geo import rasterize_mask
from ..utils.io import write_geotiff

DAY_MARKS = (1, 2, 3, 5, 7, 14, 21)

#: Columns that identify one paired realization across arms (the seed is a function of these).
PAIR_KEY = ["condition_id", "ignition_id", "episode_id"]

#: What one realization writes (``models.pyre`` imports this; the first entry is spread-only).
REALIZATION_LAYERS = ("time_of_arrival", "fire_type", "spread_rate", "spread_direction",
                      "fireline_intensity", "flame_length")

#: What the per-run summaries read; ``spread_direction`` is written but not summarized.
SUMMARY_LAYERS = tuple(n for n in REALIZATION_LAYERS if n != "spread_direction")

DEFAULT_FIREBRAND_FLUX = 5e-11        # pyretechnics' ``firebrands_per_unit_heat``


def _flux(manifest, override=None):
    """Firebrand flux for a run: explicit override, else its ``spot_config``, else the engine default."""
    if override is not None:
        return override
    return (manifest.get("spot_config") or {}).get("firebrands_per_unit_heat", DEFAULT_FIREBRAND_FLUX)


def raster_grid(fp):
    """``{shape, transform, crs}`` of a raster, from its header."""
    import rasterio
    with rasterio.open(fp) as src:
        return {"shape": src.shape, "transform": src.transform, "crs": src.crs}


def assert_same_grid(ref, other, label="raster", atol=1e-4):
    """
    Raise unless two grids match in shape, transform and CRS.

    Parameters
    ----------
    ref, other : dict
        ``shape``, ``transform``, ``crs`` (:func:`raster_grid` or
        :func:`read_realization`). A grid with no ``transform`` (a bare array)
        is checked on shape only.
    label : str
        Names ``other`` in the error.
    atol : float
        Tolerance on the affine coefficients, CRS units.

    Raises
    ------
    ValueError
    """
    if tuple(ref["shape"]) != tuple(other["shape"]):
        raise ValueError(f"{label} is not on the same grid: shape {tuple(other['shape'])} != {tuple(ref['shape'])}")
    if ref.get("transform") is None or other.get("transform") is None:
        return
    a, b = np.asarray(ref["transform"])[:6], np.asarray(other["transform"])[:6]
    if not np.allclose(a, b, rtol=0.0, atol=atol):
        raise ValueError(f"{label} is not on the same grid: transform {tuple(np.round(b, 4))} != {tuple(np.round(a, 4))}")
    if ref.get("crs") is not None and other.get("crs") is not None and ref["crs"] != other["crs"]:
        raise ValueError(f"{label} is not on the same grid: CRS {other['crs']} != {ref['crs']}")


def read_realization(run_dir, layers=REALIZATION_LAYERS):
    """
    Load a realization's rasters and manifest.

    Returns
    -------
    dict
        ``{layer: 2-D float32 array}`` plus ``manifest`` (dict), ``shape``,
        ``transform``, ``crs`` and ``res_m``.
    """
    import rasterio
    run_dir = Path(run_dir)
    out = {"manifest": json.loads((run_dir / "manifest.json").read_text())}
    gone = [n for n in layers if n in out["manifest"].get("pruned_layers", [])]
    if gone:
        raise FileNotFoundError(f"{run_dir}: {gone} removed by prune_realizations; re-run with overwrite=True to restore")
    for name in layers:
        with rasterio.open(run_dir / f"{name}.tif") as src:
            out[name] = src.read(1)
            out["shape"], out["transform"], out["crs"] = src.shape, src.transform, src.crs
    out["res_m"] = abs(out["transform"].a)
    return out


def prune_realizations(run_dirs, keep=("time_of_arrival",), verbose=True):
    """
    Delete realization rasters that are no longer needed, once the summaries
    and ensemble rasters have been taken from them.

    Parameters
    ----------
    run_dirs : iterable of Path
    keep : tuple of str
        ``REALIZATION_LAYERS`` to keep. Files that are not realization layers
        (manifest, treatment shadow) are never touched.

    Returns
    -------
    int
        Bytes freed. Each manifest gains ``pruned_layers``; the run still
        counts as done for ``run_batch``, and :func:`read_realization` names
        the fix when a pruned layer is asked for.
    """
    freed = n = 0
    for rd in map(Path, run_dirs):
        man_fp = rd / "manifest.json"
        if not man_fp.exists():
            continue
        man = json.loads(man_fp.read_text())
        gone = set(man.get("pruned_layers", []))
        for name in REALIZATION_LAYERS:
            fp = rd / f"{name}.tif"
            if name not in keep and fp.exists():
                freed += fp.stat().st_size
                fp.unlink()
                gone.add(name)
        man["pruned_layers"] = sorted(gone)
        man_fp.write_text(json.dumps(man, indent=2, default=str))
        n += 1
    if verbose:
        print(f"[prune_realizations] {n} runs, kept {list(keep)}, freed {freed / 1e6:,.0f} MB")
    return freed


def firebrand_production(fireline_intensity, spread_rate, cell_area_m2, *, slope=None,
                         firebrands_per_unit_heat=DEFAULT_FIREBRAND_FLUX):
    """
    Expected firebrands produced per cell — pyretechnics'
    ``spot_fire.expected_firebrand_production`` vectorized.

    ``heat/area = 60 * I / R`` (kJ/m2); cell area is slope-corrected by
    ``sqrt(1 + slope^2)`` when ``slope`` (rise/run) is given.
    """
    I = np.asarray(fireline_intensity, dtype="float64")
    R = np.asarray(spread_rate, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        heat = np.where(R > 0, 60.0 * I / R, 0.0)
    area = cell_area_m2 * (np.sqrt(1.0 + np.square(slope)) if slope is not None else 1.0)
    return np.nan_to_num(firebrands_per_unit_heat * heat * area)


def run_slope(manifest, shape, slope="layers", cache=None):
    """
    Slope (rise/run) for a run's firebrand cell area.

    Parameters
    ----------
    manifest : dict
    shape : tuple
        Run grid shape; the slope must match it.
    slope : "layers", 2-D array or None
        ``"layers"`` reads ``slope.tif`` from the run's ``layers_dir`` (the
        slope the engine burned on); an array is used as given; ``None`` means
        planimetric cells.
    cache : dict, optional
        ``{path: array}`` so a batch reads each layers folder once.

    Raises
    ------
    FileNotFoundError
        If ``"layers"`` is asked for and the run's slope layer is not on this
        machine — pass an array, or ``None`` for planimetric area.
    """
    if slope is None:
        return None
    if isinstance(slope, str):
        if slope != "layers":
            raise ValueError(f"slope must be 'layers', an array or None, got {slope!r}")
        fp = Path(manifest.get("layers_dir") or "") / "slope.tif"
        if cache is not None and fp in cache:
            slope = cache[fp]
        else:
            if not manifest.get("layers_dir") or not fp.exists():
                raise FileNotFoundError(
                    f"no slope layer for this run ({fp}); pass slope=<rise/run array> or slope=None "
                    f"for planimetric firebrand area")
            import rasterio
            with rasterio.open(fp) as src:
                slope = src.read(1)
            if cache is not None:
                cache[fp] = slope
    slope = np.asarray(slope, dtype="float64")
    if slope.shape != tuple(shape):
        raise ValueError(f"slope {slope.shape} is not on the run grid {tuple(shape)}")
    return slope


def zone_masks(zones, transform, shape, id_col="zone"):
    """
    Rasterize zone polygons -> ``{zone_id: bool mask}`` (all_touched). A dict of
    boolean masks is passed through — use masks for features a few cells wide,
    where an all_touched polygon leaks into its own collar
    (:func:`~fb_tools.spread.transmission.near_field_zones`).
    """
    if isinstance(zones, dict):
        return {k: np.asarray(v, bool) for k, v in zones.items()}
    return {zid: rasterize_mask(sub.geometry, transform, shape) for zid, sub in zones.groupby(id_col)}


def summarize_realization(run_dir, *, zones=None, id_col="zone", day_marks=DAY_MARKS,
                          firebrands_per_unit_heat=None, slope="layers", _slope_cache=None):
    """
    Per-realization metrics.

    Parameters
    ----------
    run_dir : Path
    zones : GeoDataFrame or dict, optional
        Reporting polygons in the raster CRS (treatment units, SFAs, collars),
        or ``{zone_id: 2-D bool mask}`` on the run grid.
    id_col : str
    day_marks : tuple of int
        Days at which burned area is read off ``time_of_arrival``. Marks past
        the run's ``duration_h`` are dropped.
    firebrands_per_unit_heat : float, optional
        Flux for :func:`firebrand_production`; defaults to the run's
        ``spot_config`` value, else pyretechnics' 5e-11.
    slope : "layers", 2-D array or None
        Slope for the firebrand cell area (:func:`run_slope`): the run's own
        slope layer (default), a rise/run array, or ``None`` for planimetric.

    Returns
    -------
    dict
        ``burned_ha, crown_frac, fl_p95_m, fi_p95_kw_m, max_toa_h, firebrands,
        area_d{D}_ha`` and, per zone, ``{zone}_arrival_h`` (NaN if never
        reached), ``{zone}_frac_burned``, ``{zone}_fi_mean``, ``{zone}_crown_frac``,
        ``{zone}_firebrands``.
    """
    r = read_realization(run_dir, layers=SUMMARY_LAYERS)
    man, toa, ft = r["manifest"], r["time_of_arrival"], r["fire_type"]
    burned = np.isfinite(toa)
    cell_ha = r["res_m"] ** 2 / 1e4
    flux = _flux(man, firebrands_per_unit_heat)
    fb = firebrand_production(r["fireline_intensity"], r["spread_rate"], r["res_m"] ** 2,
                              slope=run_slope(man, toa.shape, slope, _slope_cache), firebrands_per_unit_heat=flux)

    out = {k: man.get(k) for k in ("arm", "ignition_id", "episode_id", "condition_id", "seed")}
    out.update({
        "burned_ha": float(burned.sum() * cell_ha),
        "crown_frac": float((ft[burned] >= 2).mean()) if burned.any() else np.nan,
        "fl_p95_m": float(np.nanpercentile(r["flame_length"], 95)),
        "fi_p95_kw_m": float(np.nanpercentile(r["fireline_intensity"], 95)),
        "max_toa_h": float(np.nanmax(toa) / 60.0),
        "firebrands": float(fb.sum()),
    })
    max_h = float(man.get("duration_h", np.inf))
    for d in day_marks:
        if d * 24.0 <= max_h:
            out[f"area_d{d}_ha"] = float((toa <= d * 1440).sum() * cell_ha)

    if zones is not None:
        for zid, m in zone_masks(zones, r["transform"], toa.shape, id_col).items():
            zb = burned & m
            out[f"{zid}_arrival_h"] = float(np.nanmin(toa[m]) / 60.0) if zb.any() else np.nan
            out[f"{zid}_frac_burned"] = float(zb.sum() / max(m.sum(), 1))
            out[f"{zid}_fi_mean"] = float(r["fireline_intensity"][zb].mean()) if zb.any() else np.nan
            out[f"{zid}_crown_frac"] = float((ft[zb] >= 2).mean()) if zb.any() else np.nan
            out[f"{zid}_firebrands"] = float(fb[m].sum())
    return out


def suppression_summary(run_dir, changed=None):
    """
    What rule S1 did in one stepped run (``run_realization(..., suppression=...)``).

    Parameters
    ----------
    run_dir : Path
    changed : 2-D bool array, optional
        Cells whose fuels differ between the arms (:func:`~fb_tools.spread.transmission.changed_cells`);
        gives the share of the held line that lies on treated ground — the anchor statistic.

    Returns
    -------
    dict
        ``held_ha``, ``held_in_changed_ha``, ``held_in_changed_share``, ``containment_target``,
        ``frozen_sectors``, ``first_hold_h`` (NaN if no line was held), ``target_d{1,3}`` (target at
        the end of days 1 and 3), ``sdi_known_share`` plus the run keys. Empty except the keys for a
        run without suppression.
    """
    import rasterio
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    out = {k: man.get(k) for k in ("arm", "ignition_id", "episode_id", "condition_id")}
    if not man.get("suppression"):
        return out
    with rasterio.open(run_dir / "held_line.tif") as src:
        held = src.read(1)
        cell_ha = abs(src.transform.a) ** 2 / 1e4
    h = np.isfinite(held)
    log = pd.DataFrame(man.get("suppression_log") or [])
    step_h = float(man.get("step_h") or 1.0)
    first = held[h].min() if h.any() else np.nan
    out.update({
        "held_ha": float(h.sum() * cell_ha),
        "held_in_changed_ha": float((h & changed).sum() * cell_ha) if changed is not None else np.nan,
        "held_in_changed_share": float((h & changed).sum() / h.sum()) if changed is not None and h.any() else np.nan,
        "containment_target": man.get("containment_target"),
        "frozen_sectors": man.get("frozen_sectors"),
        "first_hold_h": float(first * step_h) if h.any() else np.nan,
        "sdi_known_share": man.get("sdi_known_share"),
    })
    for d in (1, 3):
        at = log[log.hour <= d * 24] if len(log) else log
        out[f"target_d{d}"] = float(at.target.iloc[-1]) if len(at) and "target" in at else np.nan
        out[f"held_ha_d{d}"] = float(np.isfinite(held[(held > 0) & (held * step_h <= d * 24)]).sum() * cell_ha)
    return out


def suppression_batch(results, changed=None):
    """:func:`suppression_summary` over a ``run_batch`` result (rows with ``status == "ok"``)."""
    rows = [suppression_summary(r["out_dir"], changed=changed) for _, r in results.iterrows() if r["status"] == "ok"]
    return pd.DataFrame(rows)


def summarize_runs(results, **kwargs):
    """:func:`summarize_realization` over a ``run_batch`` result; skips rows with ``status != "ok"``."""
    cache = {}
    rows = [summarize_realization(r["out_dir"], _slope_cache=cache, **kwargs)
            for _, r in results.iterrows() if r["status"] == "ok"]
    return pd.DataFrame(rows)


def paired_deltas(summary, *, baseline, treated, cols=None):
    """
    Treated minus baseline on the shared ``(condition_id, ignition_id, episode_id)`` key.

    Returns one row per realization with ``d_<col>`` for every numeric column
    (or ``cols``). Positive arrival delta = treatment delayed arrival.

    An arrival delta is NaN unless both arms arrived, so each ``<x>_arrival_h``
    column also gets ``d_<x>_reached``: ``"both"``, ``"prevented"`` (baseline
    only), ``"induced"`` (treated only) or ``"neither"``. Report the prevented
    rate first, then the delay among ``"both"``.
    """
    key = PAIR_KEY
    b = summary[summary.arm == baseline].set_index(key)
    t = summary[summary.arm == treated].set_index(key)
    if not b.index.equals(t.index):
        t, b = t.align(b, join="inner", axis=0)
    cols = cols or [c for c in b.columns if c not in ("arm", "seed")
                    and pd.api.types.is_numeric_dtype(b[c])]
    d = (t[cols] - b[cols]).add_prefix("d_")
    for c in [c for c in cols if c.endswith("_arrival_h")]:
        in_b, in_t = b[c].notna().to_numpy(), t[c].notna().to_numpy()
        d[f"d_{c[:-len('_arrival_h')]}_reached"] = np.select(
            [in_b & in_t, in_b, in_t], ["both", "prevented", "induced"], "neither")
    d.insert(0, "seed", b["seed"])
    return d.reset_index()


def ignition_cells(manifest, shape):
    """
    Boolean footprint of a run's ignition on the run grid, or ``None``.

    The engine writes no arrival time inside the footprint, so the manifest's
    ``ignition_mask`` (rows of ``"0"``/``"1"`` over ``ignition_window``) is the
    only record of it. Runs written before 2026-12-03 have none.
    """
    rows, win = manifest.get("ignition_mask"), manifest.get("ignition_window")
    if not rows or not win:
        return None
    r0, c0, h, w = win
    out = np.zeros(shape, dtype=bool)
    out[r0:r0 + h, c0:c0 + w] = np.array([[ch == "1" for ch in row] for row in rows], dtype=bool)
    return out


def one_arm(run_dirs, arm=None):
    """
    Run directories of a single arm, with their manifests.

    Returns ``(run_dirs, manifests, arm)``. Raises ``ValueError`` if the runs
    span several arms and ``arm`` is not given, or if no run is in ``arm``.
    """
    run_dirs = [Path(p) for p in run_dirs]
    mans = [json.loads((rd / "manifest.json").read_text()) for rd in run_dirs]
    arms = sorted({str(m.get("arm")) for m in mans})
    if arm is not None:
        keep = [m.get("arm") == arm for m in mans]
        run_dirs = [rd for rd, k in zip(run_dirs, keep) if k]
        mans = [m for m, k in zip(mans, keep) if k]
        if not run_dirs:
            raise ValueError(f"no run in arm {arm!r}; arms present: {arms}")
    elif len(arms) > 1:
        raise ValueError(f"run_dirs hold arms {arms}; an ensemble is one arm — pass arm= or one arm's runs")
    return run_dirs, mans, arm if arm is not None else (arms[0] if arms else None)


def _run_weights(weights, ignition_ids):
    """Per-run weights from per-ignition ``weights``: each ignition's weight is split over its runs."""
    n = len(ignition_ids)
    if weights is None:
        return np.ones(n, dtype="float64"), float(n)
    from .bp import _resolve_weights
    if not isinstance(weights, (dict, pd.Series)):
        raise TypeError("weights must be a dict or Series keyed by ignition_id")
    if any(i is None for i in ignition_ids):
        raise ValueError("weights need an ignition_id in every run's manifest")
    counts = pd.Series(ignition_ids).value_counts()
    lost = [k for k, v in dict(weights).items() if v > 0 and k not in counts.index]
    if lost:
        raise ValueError(f"weighted ignition(s) with no run to aggregate: {lost[:5]}{' …' if len(lost) > 5 else ''}")
    w_ign = dict(zip(counts.index, _resolve_weights(weights, len(counts), keys=list(counts.index))))
    w = np.array([w_ign[i] / counts[i] for i in ignition_ids], dtype="float64")
    return w, float(w.sum())


def aggregate_realizations(run_dirs, out_dir, *, arm=None, weights=None, day_marks=DAY_MARKS, firebrands=True,
                           firebrands_per_unit_heat=None, slope="layers", verbose=True):
    """
    Collapse one arm's realizations into ensemble rasters, streaming one run at a time.

    Parameters
    ----------
    run_dirs : iterable of Path
        Realization directories (``run_batch`` rows with ``status == "ok"``).
    out_dir : Path
    arm : str, optional
        Arm to aggregate. Required when ``run_dirs`` hold more than one arm.
    weights : dict or pandas.Series, optional
        ``{ignition_id: w_i}``. Each ignition keeps its weight, split equally
        over the runs it has; default every run counts equally.
    day_marks : tuple of int
        Days ``d`` for which ``ArrivalProb_d{d}.tif`` = fraction of realizations
        that reached the cell by day ``d``. Marks past the longest run are dropped.
    firebrands : bool
        Also write ``Firebrands.tif``: expected firebrands produced per cell,
        averaged over realizations (:func:`firebrand_production`; 0 where unburned).
    firebrands_per_unit_heat : float, optional
        Flux override; default each run's ``spot_config`` value.
    slope : "layers", 2-D array or None
        Slope for the firebrand cell area (:func:`run_slope`): each run's own
        slope layer (default), a rise/run array, or ``None`` for planimetric.
        ``Firebrands.tif`` is tagged ``FIREBRAND_AREA`` = ``slope`` or ``planimetric``.

    Returns
    -------
    dict
        ``{name: Path}`` for ``BurnProb`` (fraction burned, 0 unburned),
        ``AvgFlameLength`` (m, NaN outside), ``AvgTime`` (**days**, NaN outside),
        ``n_burned`` (count of runs, unweighted), ``ArrivalProb_d{d}``, ``Firebrands``,
        and ``n_ignited`` (count of runs that started in the cell; written when any
        run's manifest holds its footprint). A run's own footprint carries no
        arrival time, so it is **not** in ``BurnProb``, ``n_burned`` or the
        averages — mask with ``n_ignited > 0`` where that matters.

    Raises
    ------
    ValueError
        If the runs span several arms and ``arm`` is not given, if no run is in
        ``arm``, or if a weighted ignition has no run.
    """
    run_dirs = [Path(p) for p in run_dirs]
    if not run_dirs:
        raise ValueError("aggregate_realizations needs at least one run directory")
    run_dirs, mans, arm = one_arm(run_dirs, arm)
    w_run, w_total = _run_weights(weights, [m.get("ignition_id") for m in mans])
    layers = ["time_of_arrival", "flame_length"] + (["fireline_intensity", "spread_rate"] if firebrands else [])
    sums = None
    max_h = 0.0
    n_no_mask = 0
    slope_cache = {}
    for rd, w in zip(run_dirs, w_run):
        r = read_realization(rd, layers=layers)
        toa = r["time_of_arrival"]
        b = np.isfinite(toa)
        if sums is None:
            z = lambda dt: np.zeros(b.shape, dtype=dt)          # noqa: E731
            sums = {"ign": z("int32"), "n": z("int32"), "w": z("float64"), "fl": z("float64"), "toa": z("float64"), "fb": z("float64"),
                    "arr": {d: z("float64") for d in day_marks}}
            cell_m2 = r["res_m"] ** 2
            ref = r
        else:
            assert_same_grid(ref, r, label=str(rd))
        ign = ignition_cells(r["manifest"], b.shape)
        if ign is None:
            n_no_mask += 1
        else:
            sums["ign"] += ign
        sums["n"] += b
        sums["w"] += w * b
        sums["fl"][b] += w * r["flame_length"][b]
        sums["toa"][b] += w * toa[b] / 1440.0
        for d, a in sums["arr"].items():
            a += w * (toa <= d * 1440.0)
        if firebrands:
            fb = firebrand_production(r["fireline_intensity"], r["spread_rate"], cell_m2,
                                      slope=run_slope(r["manifest"], b.shape, slope, slope_cache),
                                      firebrands_per_unit_heat=_flux(r["manifest"], firebrands_per_unit_heat))
            sums["fb"][b] += w * fb[b]
        max_h = max(max_h, float(r["manifest"].get("duration_h", np.nanmax(toa) / 60.0 if b.any() else 0.0)))

    n_runs, n_b, w_b = len(run_dirs), sums["n"], sums["w"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rasters = {
            "BurnProb": (w_b / w_total).astype("float32"),
            "AvgFlameLength": np.where(w_b > 0, sums["fl"] / w_b, np.nan).astype("float32"),
            "AvgTime": np.where(w_b > 0, sums["toa"] / w_b, np.nan).astype("float32"),
            "n_burned": n_b,
        }
    for d, a in sums["arr"].items():
        if d * 24.0 <= max_h or d == min(day_marks):
            rasters[f"ArrivalProb_d{d}"] = (a / w_total).astype("float32")
    if firebrands:
        rasters["Firebrands"] = (sums["fb"] / w_total).astype("float32")
    if n_no_mask < n_runs:
        rasters["n_ignited"] = sums["ign"]
    if n_no_mask and verbose:
        print(f"[aggregate_realizations] {n_no_mask} of {n_runs} runs hold no ignition footprint (written before "
              f"2026-12-03): {'not counted in n_ignited' if n_no_mask < n_runs else 'n_ignited not written'}")

    out_dir = Path(out_dir)
    paths = {name: write_geotiff(out_dir / f"{name}.tif", a, transform=ref["transform"], crs=ref["crs"],
                                 nodata=None if a.dtype.kind == "i" else np.nan,
                                 tags={"FIREBRAND_AREA": "planimetric" if slope is None else "slope"}
                                 if name == "Firebrands" else None)
             for name, a in rasters.items()}
    if verbose:
        print(f"[aggregate_realizations] {n_runs} realizations{'' if weights is None else ', weighted'} "
              f"(arm {arm}) -> {out_dir} ({', '.join(rasters)})")
    return paths


def aggregate_paired_deltas(run_dirs, out_dir, *, baseline, treated, weights=None, verbose=True):
    """
    Ensemble rasters of the paired change between two arms, treated minus baseline.

    Runs are paired on ``(condition_id, ignition_id, episode_id)``; with common
    random numbers each pair differs only by the treatment, so the difference
    is taken pair by pair and then averaged — no null band is needed, unlike
    :func:`fb_tools.spread.bp.aggregate_ignition_bp`.

    Parameters
    ----------
    run_dirs : iterable of Path
        Realization directories holding both arms (other arms are ignored).
    out_dir : Path
    baseline, treated : str
        Arm names.
    weights : dict or pandas.Series, optional
        ``{ignition_id: w_i}``, as in :func:`aggregate_realizations`.

    Returns
    -------
    dict
        ``{name: Path}``: ``DeltaBurnProb`` (change in the share of fires that
        burned the cell; negative = the treatment lowered it; equals
        ``InducedProb − PreventedProb``), ``PreventedProb`` (burned in the
        baseline run only), ``InducedProb`` (burned in the treated run only),
        ``DeltaArrival`` (**hours**, mean over pairs where both arms burned the
        cell; positive = delayed; NaN where no pair did) and ``n_both`` (count
        of those pairs). Delta rasters carry the ``DELTA_SIGN`` tag. A run's
        own ignition footprint holds no arrival time in either arm, so it
        contributes 0.

    Raises
    ------
    ValueError
        If no run pairs across the two arms, or a pair is not on one grid.
    """
    from .bp import DELTA_SIGN
    run_dirs = [Path(p) for p in run_dirs]
    by_arm = {baseline: {}, treated: {}}
    for rd in run_dirs:
        m = json.loads((rd / "manifest.json").read_text())
        if m.get("arm") in by_arm:
            by_arm[m["arm"]][tuple(m.get(k) for k in PAIR_KEY)] = rd
    keys = sorted(set(by_arm[baseline]) & set(by_arm[treated]), key=str)
    if not keys:
        raise ValueError(f"no run pairs across arms {baseline!r} and {treated!r} on {PAIR_KEY}")
    n_unpaired = len(by_arm[baseline]) + len(by_arm[treated]) - 2 * len(keys)
    w_pair, w_total = _run_weights(weights, [k[PAIR_KEY.index("ignition_id")] for k in keys])

    sums = ref = None
    for key, w in zip(keys, w_pair):
        rb = read_realization(by_arm[baseline][key], layers=["time_of_arrival"])
        rt = read_realization(by_arm[treated][key], layers=["time_of_arrival"])
        if sums is None:
            ref = rb
            z = lambda dt: np.zeros(rb["shape"], dtype=dt)       # noqa: E731
            sums = {"prev": z("float64"), "ind": z("float64"), "dt": z("float64"), "w_both": z("float64"),
                    "n_both": z("int32")}
        for r, rd in ((rb, by_arm[baseline][key]), (rt, by_arm[treated][key])):
            assert_same_grid(ref, r, label=str(rd))
        tb, tt = rb["time_of_arrival"], rt["time_of_arrival"]
        b, t = np.isfinite(tb), np.isfinite(tt)
        both = b & t
        sums["prev"] += w * (b & ~t)
        sums["ind"] += w * (t & ~b)
        sums["dt"][both] += w * (tt[both].astype("float64") - tb[both]) / 60.0
        sums["w_both"] += w * both
        sums["n_both"] += both

    with np.errstate(invalid="ignore", divide="ignore"):
        rasters = {
            "DeltaBurnProb": ((sums["ind"] - sums["prev"]) / w_total).astype("float32"),
            "PreventedProb": (sums["prev"] / w_total).astype("float32"),
            "InducedProb": (sums["ind"] / w_total).astype("float32"),
            "DeltaArrival": np.where(sums["w_both"] > 0, sums["dt"] / sums["w_both"], np.nan).astype("float32"),
            "n_both": sums["n_both"],
        }
    out_dir = Path(out_dir)
    tags = {"DELTA_SIGN": DELTA_SIGN, "baseline": str(baseline), "treated": str(treated), "n_pairs": str(len(keys))}
    paths = {name: write_geotiff(out_dir / f"{name}.tif", a, transform=ref["transform"], crs=ref["crs"],
                                 nodata=None if a.dtype.kind == "i" else np.nan, tags=tags)
             for name, a in rasters.items()}
    if verbose:
        print(f"[aggregate_paired_deltas] {len(keys)} pairs ({treated} − {baseline})"
              f"{'' if weights is None else ', weighted'}"
              f"{f', {n_unpaired} unpaired run(s) left out' if n_unpaired else ''} -> {out_dir}")
    return paths


def burned_perimeter(run_dirs):
    """
    Outline of everything any of the runs burned.

    Returns
    -------
    (shapely geometry, CRS)
        Union of the burned cells of all ``run_dirs`` as polygons on the run
        grid (``None`` geometry if nothing burned), and the grid's CRS.
    """
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    burned = ref = None
    for rd in run_dirs:
        r = read_realization(rd, layers=["time_of_arrival"])
        if ref is None:
            ref, burned = r, np.zeros(r["shape"], dtype=bool)
        else:
            assert_same_grid(ref, r, label=str(rd))
        burned |= np.isfinite(r["time_of_arrival"])
    if ref is None:
        raise ValueError("burned_perimeter needs at least one run directory")
    polys = [shape(g) for g, _ in shapes(burned.astype("uint8"), mask=burned, transform=ref["transform"])]
    return (unary_union(polys) if polys else None), ref["crs"]


def split_half_burnprob(run_dirs, *, seed=0):
    """
    Split-half check of an ensemble's burn probability: is it converged?

    Ignition sites are split at random into two halves (all runs of a site stay
    together) and burn probability is taken in each.

    Returns
    -------
    dict
        ``bp_a``, ``bp_b`` (2-D float32), ``abs_diff`` (1-D, cells burned in
        either half), ``p90_abs_diff``, ``median_bp`` (over the same cells) and
        ``n_sites`` ``(a, b)``. A ``p90_abs_diff`` near ``median_bp`` means the
        surface is still mostly sampling noise.

    Raises
    ------
    ValueError
        With fewer than two ignition sites.
    """
    run_dirs = [Path(p) for p in run_dirs]
    ids = [json.loads((rd / "manifest.json").read_text()).get("ignition_id") for rd in run_dirs]
    sites = sorted({str(i) for i in ids})
    if len(sites) < 2:
        raise ValueError("split_half_burnprob needs runs from at least two ignition sites")
    half = set(np.random.default_rng(seed).choice(sites, len(sites) // 2, replace=False))
    acc, n, ref = {}, {"a": 0, "b": 0}, None
    for rd, i in zip(run_dirs, ids):
        r = read_realization(rd, layers=["time_of_arrival"])
        if ref is None:
            ref = r
            acc = {k: np.zeros(r["shape"], dtype="float64") for k in n}
        else:
            assert_same_grid(ref, r, label=str(rd))
        k = "a" if str(i) in half else "b"
        acc[k] += np.isfinite(r["time_of_arrival"])
        n[k] += 1
    bp = {k: (acc[k] / n[k]).astype("float32") for k in n}
    either = (bp["a"] > 0) | (bp["b"] > 0)
    diff = np.abs(bp["a"] - bp["b"])[either]
    return {"bp_a": bp["a"], "bp_b": bp["b"], "abs_diff": diff,
            "p90_abs_diff": float(np.quantile(diff, 0.9)) if diff.size else np.nan,
            "median_bp": float(np.median((bp["a"][either] + bp["b"][either]) / 2.0)) if diff.size else np.nan,
            "n_sites": (len(half), len(sites) - len(half))}


def size_variance_shares(table, *, value="burned_ha", by=("ignition_id", "episode_id")):
    """
    Share of the variance of log fire size explained by each factor alone.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per run with ``value`` and the ``by`` columns
        (``summarize_runs`` or ``edge_contact`` output).
    value : str
    by : tuple of str

    Returns
    -------
    dict
        ``{factor: share}`` — between-group sum of squares over the total, on
        ``log(value)``. Each is a one-way share; they need not sum to 1. Runs
        with ``value <= 0`` are left out (``n_used`` reports how many remain).
    """
    t = table[table[value] > 0]
    y = np.log(t[value].astype("float64"))
    ss = float(((y - y.mean()) ** 2).sum())
    out = {f: float(((y.groupby(t[f]).transform("mean") - y.mean()) ** 2).sum() / ss) if ss > 0 else np.nan
           for f in by}
    out["n_used"] = int(len(t))
    return out


def edge_contact(run_dirs, *, edge_cells=3):
    """
    When each realization first touched the domain edge — the domain-adequacy
    diagnostic for spread runs (fires that reach the edge are truncated, not
    stopped, so their size and everything downwind of the edge is biased).

    Returns
    -------
    pandas.DataFrame
        One row per run: ``out_dir, burned_ha, edge_day`` (NaN if the fire
        never reached the outer ``edge_cells`` rows/columns).
    """
    import rasterio
    rows = []
    for rd in run_dirs:
        rd = Path(rd)
        with rasterio.open(rd / "time_of_arrival.tif") as src:
            toa = src.read(1)
            cell_ha = abs(src.transform.a) ** 2 / 1e4
        e = edge_cells
        border = np.concatenate([toa[:e].ravel(), toa[-e:].ravel(), toa[:, :e].ravel(), toa[:, -e:].ravel()])
        border = border[np.isfinite(border)]
        rows.append({"out_dir": str(rd), "burned_ha": float(np.isfinite(toa).sum() * cell_ha),
                     "edge_day": float(border.min() / 1440.0) if border.size else np.nan})
    return pd.DataFrame(rows)
