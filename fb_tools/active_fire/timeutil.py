"""Time helpers for detections: local time, day bins, burn days and overpass grouping. Times are stored in UTC."""
import numpy as np
import pandas as pd


def to_local(gdf, tz: str, *, col: str = "acq_datetime", out: str = "acq_local"):
    """Copy of ``gdf`` with ``out`` = ``col`` converted to time zone ``tz`` (e.g. ``"America/Denver"``)."""
    return gdf.assign(**{out: gdf[col].dt.tz_convert(tz)})


def day_of(times: pd.Series, tz=None) -> pd.Series:
    """Calendar day of each time as a naive midnight timestamp: UTC days, or local days when ``tz`` is given."""
    return times.dt.tz_convert(tz or "UTC").dt.tz_localize(None).dt.normalize()


def burn_day(times: pd.Series, *, tz=None, utc_offset_h=None, day_start_h: float = 6.0) -> pd.Series:
    """
    Burn day of each time: the local calendar day of ``time − day_start_h``, as a naive midnight timestamp.

    A burn day runs from ``day_start_h`` local time to the same hour the next day,
    so the VIIRS overpass near 01:30 counts toward the burning of the day before.

    Parameters
    ----------
    times : Series
        tz-aware times (``acq_datetime``, ``first_detection``).
    tz : str, optional
        Time zone name, e.g. ``"America/Denver"`` (follows daylight saving).
    utc_offset_h : float, optional
        Fixed offset from UTC in hours instead of ``tz``, e.g. ``-7`` for a
        standard-time convention all year. UTC when neither is given.
    day_start_h : float
        Local hour at which a burn day starts. 0 gives calendar days (``day_of``).
    """
    if tz is not None and utc_offset_h is not None:
        raise ValueError("Give tz or utc_offset_h, not both.")
    if utc_offset_h is not None:
        local = times.dt.tz_convert("UTC").dt.tz_localize(None) + pd.Timedelta(hours=utc_offset_h)
    else:
        local = times.dt.tz_convert(tz or "UTC").dt.tz_localize(None)
    return (local - pd.Timedelta(hours=day_start_h)).dt.normalize()


def assign_overpass(gdf, *, gap_min: float = 30, by: str = "satellite"):
    """
    Group detections into overpasses.

    Within each ``by`` group (one satellite), detections are ordered by time and a new
    overpass starts when the gap to the previous detection exceeds ``gap_min``.
    FIRMS times are to the minute, so one pass can carry two timestamps; consecutive
    VIIRS orbits are ~100 minutes apart. Satellites are never merged.

    Returns
    -------
    GeoDataFrame
        Copy with ``overpass_id`` (int, unique across groups) and ``overpass_time``
        (earliest ``acq_datetime`` in the overpass). Row order and index are kept.
    """
    out = gdf.copy()
    o = out[[by, "acq_datetime"]].reset_index(drop=True).sort_values([by, "acq_datetime"], kind="stable")
    new = (o["acq_datetime"].diff() > pd.Timedelta(minutes=gap_min)) | (o[by] != o[by].shift())
    oid = new.cumsum() - 1
    out["overpass_id"] = oid.sort_index().to_numpy(np.int64)
    out["overpass_time"] = o["acq_datetime"].groupby(oid).transform("min").sort_index().to_numpy()
    out["overpass_time"] = pd.to_datetime(out["overpass_time"], utc=True)
    return out
