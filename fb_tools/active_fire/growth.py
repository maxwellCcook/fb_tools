"""
Fire events without perimeters, and daily growth, from first-detection cells.

The input is the cell table from ``first_detection_grid`` (optionally joined to
``gridded_frp``) with a day column from ``timeutil.burn_day``. ``group_events``
links cells that are close in space and time and labels the connected groups;
``merge_events_by_perimeter`` optionally joins groups that sit in one mapped
perimeter; ``daily_growth`` and ``summarize_events`` report new cells per day.

Growth here is the area of cells first detected on a day. It is a count of newly
detected cells, not a perimeter difference, and is not interpolated.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

from ..utils.units import ACRE_M2


def _days(col: pd.Series, t0=None) -> np.ndarray:
    """A datetime column as float days since ``t0`` (default: its minimum)."""
    if col.isna().any():
        raise ValueError(f"{col.name!r} has {int(col.isna().sum())} missing value(s).")
    return ((col - (col.min() if t0 is None else t0)) / pd.Timedelta(days=1)).to_numpy(float)


def _centres(cells) -> np.ndarray:
    """Cell centres as an (n, 2) array; the CRS must be projected (metres)."""
    if cells.crs is None or not cells.crs.is_projected:
        raise ValueError("cells need a projected CRS (metres), e.g. the EPSG:5070 grid from afd_grid.")
    c = cells.geometry.centroid
    return np.c_[c.x.to_numpy(), c.y.to_numpy()]


def _flag_size(cells, event_col: str, min_cells: int):
    """Set ``n_cells`` and ``small_event`` from the current ``event_col`` (in place, on a copy made by the caller)."""
    cells["n_cells"] = cells.groupby(event_col)[event_col].transform("size").to_numpy(np.int64)
    cells["small_event"] = cells["n_cells"] < min_cells
    return cells


def _linked_pairs(xy, t, max_dist_m, max_gap_days):
    """Index pairs (i, j) of points within ``max_dist_m`` and ``max_gap_days`` of each other."""
    from scipy.spatial import cKDTree

    if max_gap_days > 0:
        # time scaled so the gap equals the distance: one box query prunes on both, then the exact circle
        pts = np.c_[xy, t * (max_dist_m / max_gap_days)]
        pairs = cKDTree(pts).query_pairs(max_dist_m * (1 + 1e-9), p=np.inf, output_type="ndarray")
    else:
        pairs = cKDTree(xy).query_pairs(max_dist_m, output_type="ndarray")
        pairs = pairs[t[pairs[:, 0]] == t[pairs[:, 1]]]
    i, j = pairs[:, 0], pairs[:, 1]
    near = ((xy[i] - xy[j]) ** 2).sum(axis=1) <= max_dist_m ** 2
    return i[near], j[near]


def group_events(
    cells,
    detections=None,
    *,
    max_dist_m: float = 5000.0,
    max_gap_days: float = 7.0,
    min_cells: int = 6,
    day_col: str = "burn_day",
    id_col: str = "grid_id",
):
    """
    Group first-detection cells into fire events by distance and time, without perimeters.

    Two records are linked when their cell centres are within ``max_dist_m`` and
    their days are within ``max_gap_days``; an event is a connected group of linked
    records (single linkage), so an event can be much longer and wider than either
    threshold. Every cell gets an event, including a cell with no link (an event
    of one cell). Small events are kept and flagged, not dropped.

    Pass ``detections`` (recommended): every day a cell was detected is then a
    record, so burning that continues inside the fire carries the event across a
    pause in growth, and each cell takes the event of its first day. A detection
    after a longer gap, such as a reburn in a later year, starts a new event.
    Without it the records are the cells' first-detection days alone, and a fire
    that adds no new cells for longer than ``max_gap_days`` is split.

    The defaults (5,000 m, 7 days, with ``detections``) were chosen by Max on
    2026-12-03 from the 2014-2026 northern Colorado VIIRS record: the tightest
    setting tried that kept Cameron Peak 2020 in one event (it had five days
    with no detection and re-emerged more than 2.5 km away), with no merge of
    the neighbouring fires checked. See docs/ACTIVE_FIRE_PLAN.md.

    Parameters
    ----------
    cells : GeoDataFrame
        One row per cell, e.g. ``first_detection_grid`` output with a ``burn_day``
        column from :func:`fb_tools.active_fire.burn_day`. Projected CRS.
    detections : DataFrame, optional
        Each cell's detection record: ``id_col`` and ``day_col``, e.g.
        ``cell_detections`` output with ``day_col`` added by the same ``burn_day``
        call as for ``cells``. Rows for cells not in ``cells`` are ignored.
    max_dist_m : float
        Largest centre-to-centre distance for a link, metres (inclusive).
    max_gap_days : float
        Largest difference in ``day_col`` for a link, days (inclusive).
    min_cells : int
        Events with fewer cells are flagged ``small_event`` (6 cells of 480 m is
        about 140 ha). 1 flags nothing.
    day_col : str
        Datetime column holding each cell's first day; also the day column of
        ``detections``.
    id_col : str
        Cell id shared by ``cells`` and ``detections``.

    Returns
    -------
    GeoDataFrame
        Copy of ``cells`` with ``event_id`` (int, 0..n-1, ordered by the event's
        first day), ``n_cells`` and ``small_event``. Row order and index are kept.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if max_dist_m <= 0 or max_gap_days < 0:
        raise ValueError("max_dist_m must be > 0 and max_gap_days >= 0.")
    out = cells.copy()
    n = len(out)
    if n == 0:
        return out.assign(event_id=np.array([], np.int64), n_cells=np.array([], np.int64), small_event=np.array([], bool))

    t0 = out[day_col].min()
    xy, t = _centres(out), _days(out[day_col], t0)
    if detections is not None:
        # records = the cells' first days (rows 0..n-1), then their other detection days
        pos = pd.Series(np.arange(n), index=out[id_col].to_numpy())
        d = detections[detections[id_col].isin(pos.index)]
        rec = pd.DataFrame({"pos": pos.reindex(d[id_col]).to_numpy(), "t": _days(d[day_col], t0)})
        rec = pd.concat([pd.DataFrame({"pos": np.arange(n), "t": t}), rec]).drop_duplicates(ignore_index=True)
        xy, t = xy[rec["pos"].to_numpy()], rec["t"].to_numpy()
    i, j = _linked_pairs(xy, t, float(max_dist_m), float(max_gap_days))
    m = len(t)
    _, label = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(m, m)), directed=False)
    label = label[:n]                                                    # each cell: the event of its first day

    # number events by first day, ties by first row
    first = pd.DataFrame({"label": label, "t": t[:n], "pos": np.arange(n)}).groupby("label").agg(t=("t", "min"), pos=("pos", "min"))
    rank = pd.Series(np.arange(len(first)), index=first.sort_values(["t", "pos"]).index)
    out["event_id"] = rank.reindex(label).to_numpy(np.int64)
    out = _flag_size(out, "event_id", min_cells)
    ev = out.drop_duplicates("event_id")
    how = "all detection days" if detections is not None else "first-detection days only"
    print(f"group_events: {n:,} cells -> {len(ev):,} event(s) at {max_dist_m:g} m / {max_gap_days:g} d ({how}); "
          f"{int(ev['small_event'].sum()):,} flagged small (< {min_cells} cells), {int((ev['n_cells'] == 1).sum()):,} of one cell")
    return out


def merge_events_by_perimeter(
    cells,
    perimeters,
    *,
    id_col=None,
    start_col=None,
    end_col=None,
    pad_before_days: float = 0,
    pad_after_days: float = 0,
    buffer_m: float = 0,
    min_fraction: float = 0.5,
    min_cells: int = 6,
    event_col: str = "event_id",
    day_col: str = "burn_day",
):
    """
    Merge events that fall inside the same mapped perimeter (WFIGS, FIRED, ...).

    A cell matches a perimeter when its centre is inside it (buffered by
    ``buffer_m``) and, when dates are given, its day falls in
    ``[start − pad_before, end + pad_after]``. An event belongs to the perimeter
    holding the most of its cells, if that is at least ``min_fraction`` of them.
    Events belonging to one perimeter become one event. Events with no perimeter
    are left as they are, and no event is ever split.

    Parameters
    ----------
    cells : GeoDataFrame
        From :func:`group_events`.
    perimeters : GeoDataFrame
        e.g. ``fetch_wfigs_perimeters`` or ``fired_events`` output.
    id_col : str, optional
        Perimeter id column; the index when omitted.
    start_col, end_col : str, optional
        Perimeter date columns, read as days. A missing date leaves that side open.
    pad_before_days, pad_after_days : float
    buffer_m : float
    min_fraction : float
        Share of an event's cells that must match the perimeter.
    min_cells : int
        As in :func:`group_events`; ``small_event`` is set again after merging.
    event_col, day_col : str

    Returns
    -------
    GeoDataFrame
        Copy of ``cells`` with ``event_col`` updated (a merged event takes the
        lowest id of its members, so ids are no longer consecutive), ``perimeter_id``
        (missing where the event has none), and ``n_cells`` / ``small_event`` recomputed.
    """
    out = cells.copy()
    geom = perimeters.geometry.to_crs(out.crs)
    if buffer_m:
        geom = geom.buffer(buffer_m)
    zones = gpd.GeoDataFrame({"perimeter_id": (perimeters[id_col] if id_col else perimeters.index).to_numpy()},
                             geometry=geom.to_numpy(), crs=out.crs)
    for name, col in (("_start", start_col), ("_end", end_col)):
        zones[name] = (pd.to_datetime(perimeters[col], utc=True).dt.tz_localize(None).dt.normalize().to_numpy()
                       if col else np.datetime64("NaT"))

    day = out[day_col]
    day = day.dt.tz_convert("UTC").dt.tz_localize(None) if day.dt.tz is not None else day
    pts = gpd.GeoDataFrame({"event": out[event_col].to_numpy(), "day": day.to_numpy()},
                           geometry=out.geometry.centroid.to_numpy(), crs=out.crs)
    j = gpd.sjoin(pts, zones, predicate="intersects", how="inner")
    start = j["_start"] - pd.Timedelta(days=pad_before_days)
    end = j["_end"] + pd.Timedelta(days=pad_after_days)
    j = j[(start.isna() | (j["day"] >= start)) & (end.isna() | (j["day"] <= end))]

    n = j.groupby(["event", "perimeter_id"]).size().rename("n").reset_index()
    n["share"] = n["n"] / n["event"].map(pts["event"].value_counts())
    top = n.sort_values(["event", "n"], ascending=[True, False], kind="stable").drop_duplicates("event")
    top = top[top["share"] >= min_fraction]
    new_id = top.groupby("perimeter_id")["event"].transform("min")
    n_before = out[event_col].nunique()
    out["perimeter_id"] = out[event_col].map(top.set_index("event")["perimeter_id"])
    out[event_col] = out[event_col].replace(dict(zip(top["event"], new_id)))
    out = _flag_size(out, event_col, min_cells)
    print(f"merge_events_by_perimeter: {len(top):,} of {n_before:,} event(s) matched {top['perimeter_id'].nunique():,} "
          f"perimeter(s); {n_before:,} -> {out[event_col].nunique():,} event(s)")
    return out


def daily_growth(
    cells,
    *,
    event_col: str = "event_id",
    day_col: str = "burn_day",
    frp_cols=("frp_max",),
    percentiles=(90,),
):
    """
    New cells per event and day: area, centre and FRP of the cells first detected that day.

    Parameters
    ----------
    cells : GeoDataFrame
        From :func:`group_events`: one row per cell with its event and first day.
    event_col, day_col : str
    frp_cols : sequence of str
        Per-cell columns to summarise over the day's new cells, e.g. ``frp_max`` /
        ``frp_csum`` from ``gridded_frp``. Columns not present are skipped.
    percentiles : sequence of int

    Returns
    -------
    GeoDataFrame
        One row per event and day with growth, ordered by event and day; the
        geometry is the mean centre of the day's new cells (the cells' CRS).
        ``new_cells``, ``growth_ha``, ``growth_ac``, ``cum_ha`` (running total in
        the event), ``day_index`` (days since the event's first day), ``lon``,
        ``lat``, ``small_event`` when present, and for each FRP column
        ``<col>_max``, ``<col>_mean`` and ``<col>_p<XX>`` over the new cells.
        Days with no new cells have no row.
    """
    xy = _centres(cells)
    d = pd.DataFrame({event_col: cells[event_col].to_numpy(), day_col: cells[day_col].to_numpy(),
                      "x": xy[:, 0], "y": xy[:, 1], "m2": cells.geometry.area.to_numpy()})
    frp_cols = [c for c in frp_cols if c in cells]
    for c in frp_cols:
        d[c] = pd.to_numeric(cells[c], errors="coerce").to_numpy(float)
    g = d.groupby([event_col, day_col])
    days = g.agg(new_cells=("m2", "size"), m2=("m2", "sum"), x=("x", "mean"), y=("y", "mean"))
    days["growth_ha"] = days["m2"] / 1e4
    days["growth_ac"] = days["m2"] / ACRE_M2
    for c in frp_cols:
        days = days.join(g[c].agg(["max", "mean"]).add_prefix(f"{c}_"))
        for p in percentiles:
            days[f"{c}_p{p}"] = g[c].quantile(p / 100)
    days = days.drop(columns="m2").reset_index()
    by_event = days.groupby(event_col)
    days.insert(3, "cum_ha", by_event["growth_ha"].cumsum())
    days.insert(2, "day_index", ((days[day_col] - by_event[day_col].transform("min")) / pd.Timedelta(days=1)).round().astype(int))
    if "small_event" in cells:
        days["small_event"] = days[event_col].map(cells.groupby(event_col)["small_event"].first())
    pts = gpd.GeoSeries(gpd.points_from_xy(days.pop("x"), days.pop("y")), crs=cells.crs)
    ll = pts.to_crs(4326)
    days["lon"], days["lat"] = ll.x.to_numpy(), ll.y.to_numpy()
    return gpd.GeoDataFrame(days, geometry=pts.to_numpy(), crs=cells.crs)


def summarize_events(days, *, event_col: str = "event_id", day_col: str = "burn_day"):
    """
    One row per event from the :func:`daily_growth` table.

    Returns
    -------
    DataFrame
        ``start``, ``end``, ``duration_days`` (first to last growth day, inclusive),
        ``growth_days`` (days with new cells), ``n_cells``, ``total_ha``,
        ``total_ac``, ``max_day``, ``max_day_ha``, ``max_day_lon`` / ``max_day_lat``
        (centre of that day's new cells; the earliest day on a tie) and
        ``small_event`` when present. Ordered by ``total_ha``, largest first.
    """
    g = days.groupby(event_col)
    ev = g.agg(start=(day_col, "min"), end=(day_col, "max"), growth_days=(day_col, "size"),
               n_cells=("new_cells", "sum"), total_ha=("growth_ha", "sum"), total_ac=("growth_ac", "sum"))
    ev.insert(2, "duration_days", ((ev["end"] - ev["start"]) / pd.Timedelta(days=1)).round().astype(int) + 1)
    top = days.loc[g["growth_ha"].idxmax()].set_index(event_col)
    ev["max_day"], ev["max_day_ha"] = top[day_col], top["growth_ha"]
    ev["max_day_lon"], ev["max_day_lat"] = top["lon"], top["lat"]
    if "small_event" in days:
        ev["small_event"] = g["small_event"].first()
    return ev.sort_values("total_ha", ascending=False, kind="stable").reset_index()
