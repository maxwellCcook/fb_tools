"""
fb_tools/weather/nfdrs78.py
===========================
Faithful NFDRS 1978 daily fuel-moisture, live-fuel and ERC equations
(Cohen & Deeming 1985, PSW-GTR-82), the form FireFamilyPlus 5 (FFP5)
computes with the "1978 model" option.

This module exists alongside :mod:`fb_tools.weather.nfdrs` and does not change
it. ``nfdrs.calc_1hr_fm`` (1.03 x EMC on *air* T/RH), ``calc_10hr_fm_instantaneous``
(1.28 x EMC) and the hourly ``calc_lagged_fm`` are a different construction
from NFDRS78 as FFP5 runs it: no state-of-weather fuel-level correction, no
weighted 10-h sticks, no 24-h boundary equations and no seven-day-lag 1000-hr
update. Against FFP5 daily listings the uncorrected 1-hr ran 0.6 points wetter
on average (MAE 0.8) and the 10-hr 1.4 wetter (MAE 1.8) (NW_NCFC QC_LOG
2026-12-02). The functions here reproduce FFP5 when fed FFP5's own inputs:

* ``dead_fm_1_10``        MC1 MAE 0.015 (99.9 % within 0.15), MC10 MAE 0.03 (weighted sticks)
* ``nfdrs78_100_1000``    in-season MAE 0.36 (100-hr) and 0.9 (1000-hr)
* ``erc``                 MAE 0.05-0.12 given FFP's moistures; full chain MAE 0.10-0.19,
                          96-99.8 % of days within 0.5 (eight RAWS, 2006-2025)
* ``live_fuel_moisture``  woody MAE 0.05-0.09, herb MAE 0.8-1.5
* ``wind_table_ffp``      reproduces the FFP5 "Fire Risk Export for FlamMap" table to 0.00 %

(NW_NCFC ``.claude/QC_LOG.md`` entries of 2026-12-01 and 2026-12-02; ported from
``NW_NCFC/code/nwfb/raws.py``, ``nwfb/nfdrs78.py`` and ``nwfb/livefuel78.py``
without changing the numerics.)

Workflow
--------
1. An hourly frame (RAWS or an RTMA point series) with columns
   ``station_id, datetime_lst, temp_f, rh_pct, wind_speed_mph, wind_dir_deg,
   precip_in, solar_rad, snow`` (``gust_mph`` / ``gust_dir_deg`` for the wind
   table) goes through :func:`daily_observations`, which takes the 13:00 LST
   row, the 24-h extremes ending at 13:00, the 24-h precipitation and its
   duration, and the state-of-weather code from solar radiation.
2. :func:`nfdrs78_100_1000` integrates the 100-hr and 1000-hr boundaries per
   station (needs latitude); :func:`dead_fm_1_10` gives MC1 and MC10.
3. :func:`live_fuel_moisture` runs the 1978 herbaceous / woody model.
4. :func:`erc` gives the energy release component for a fuel model.
:func:`nfdrs78_daily` chains 2-4 for one station.

References
----------
Cohen, J.D. and Deeming, J.E. (1985). The National Fire-Danger Rating System:
  Basic Equations. Gen. Tech. Rep. PSW-GTR-82. USDA Forest Service, Pacific
  Southwest Forest and Range Experiment Station. 16 p.
Burgan, R.E. (1979). Estimating live fuel moisture for the 1978 National Fire
  Danger Rating System. Res. Pap. INT-226.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .nfdrs import calc_emc

__all__ = [
    "SOW_CORRECTION",
    "SOW_WET_AT_OBS",
    "SOW_SOLAR_THRESHOLDS",
    "K100",
    "K1000",
    "fuel_level_tr",
    "dead_fm_1_10",
    "daylight_hours",
    "nfdrs78_100_1000",
    "peak_hour_obs",
    "daily_extremes",
    "sow_from_solar",
    "daily_observations",
    "wind_table_ffp",
    "FuelModel78",
    "FUEL_MODELS",
    "herb_transfer",
    "erc",
    "HERBGA", "HERBGB", "ANNTA", "ANNTB", "PERTA", "PERTB", "WOODGA", "WOODGB", "PREGRN",
    "live_fuel_moisture",
    "nfdrs78_daily",
]


# ──────────────────────────────────────────────────────────────────────────────
# Dead fuel moisture (Cohen & Deeming 1985 pp. 3-5)
# ──────────────────────────────────────────────────────────────────────────────

#: State-of-weather fuel-level correction (Cohen & Deeming 1985 p. 3, after
#: Byram & Jemison 1943): code -> (temperature increment °F, RH multiplier).
SOW_CORRECTION = {0: (25.0, 0.75), 1: (19.0, 0.83), 2: (12.0, 0.92), 3: (5.0, 1.00)}
#: Drizzle, rain, snow at observation time -> MC1 = MC10 = 35 (FFP5 behaviour, verified).
SOW_WET_AT_OBS = (5, 6, 7)
#: 100-hr daily response fraction, 1 - 0.87 e^-0.24 (p. 4).
K100 = 1 - 0.87 * np.exp(-0.24)
#: 1000-hr seven-day response fraction, 1 - 0.82 e^-0.168 (p. 5).
K1000 = 1 - 0.82 * np.exp(-0.168)


def fuel_level_tr(temp_f, rh_pct, sow) -> tuple[np.ndarray, np.ndarray]:
    """
    Fuel-atmosphere interface temperature and RH (TMPPRM, RHPRM).

    Cohen & Deeming 1985 p. 3, after Byram & Jemison 1943: the observed air
    temperature and RH are corrected to fuel level by the state-of-weather
    code (0 clear, 1 scattered, 2 broken, 3 overcast) with
    :data:`SOW_CORRECTION`. Codes > 3 (fog, drizzle, rain, snow) and missing
    codes take the overcast correction.

    Parameters
    ----------
    temp_f, rh_pct : array-like
        Observed dry-bulb temperature (°F) and relative humidity (%).
    sow : array-like
        State-of-weather code per observation.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(TMPPRM, RHPRM)``; RHPRM clipped to [0, 100].
    """
    sow = np.clip(np.nan_to_num(np.asarray(sow, float), nan=3), 0, 3).astype(int)
    dT = np.array([SOW_CORRECTION[i][0] for i in sow.ravel()]).reshape(sow.shape)
    fR = np.array([SOW_CORRECTION[i][1] for i in sow.ravel()]).reshape(sow.shape)
    return np.asarray(temp_f, float) + dT, np.clip(np.asarray(rh_pct, float) * fR, 0, 100)


def dead_fm_1_10(temp_f, rh_pct, sow=None, snow=None, mc100=None) -> tuple[np.ndarray, np.ndarray]:
    """
    NFDRS78 1-hr and 10-hr fuel moisture at the observation (Cohen & Deeming 1985 pp. 3-4).

    ``MC1 = 1.03 * EMCPRM`` where ``EMCPRM = EMC(TMPPRM, RHPRM)`` from
    :func:`fuel_level_tr` when ``sow`` is given (without a state-of-weather
    code the air values are used, which is NOT the NFDRS form).
    ``MC10 = 1.28 * EMCPRM`` is the paper's no-sticks form; when ``mc100`` is
    passed, FireFamilyPlus 5's default "weighted 10-h sticks" form
    ``MC10 = (4 * MC1 + MC100) / 5`` is returned instead (verified against
    FFP5 2026-12-01, MAE 0.03; the no-sticks form gives MAE 0.74 against FFP5).
    Rain or snow at the observation (``sow`` in :data:`SOW_WET_AT_OBS`, or
    ``snow`` True) sets both to 35.

    Parameters
    ----------
    temp_f, rh_pct : array-like
        Observed air temperature (°F) and RH (%) at the observation hour.
    sow : array-like, optional
        State-of-weather code; see :func:`sow_from_solar`.
    snow : array-like of bool, optional
        Snow on the ground / snowing at the observation.
    mc100 : array-like, optional
        Same-day 100-hr moisture (from :func:`nfdrs78_100_1000`) for the
        weighted-sticks MC10.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(MC1, MC10)`` in percent.
    """
    if sow is not None:
        t, r = fuel_level_tr(temp_f, rh_pct, sow)
    else:
        t, r = np.asarray(temp_f, float), np.asarray(rh_pct, float)
    emcprm = calc_emc(t, r)
    mc1 = 1.03 * emcprm
    mc10 = (4 * mc1 + np.asarray(mc100, float)) / 5 if mc100 is not None else 1.28 * emcprm
    mc1 = np.atleast_1d(mc1)
    mc10 = np.broadcast_to(np.atleast_1d(mc10), mc1.shape)
    wet = np.zeros(mc1.shape, bool)
    if sow is not None:
        wet |= np.isin(np.nan_to_num(np.asarray(sow, float), nan=-1), SOW_WET_AT_OBS)
    if snow is not None:
        wet |= np.asarray(snow, bool)
    return np.where(wet, 35.0, mc1), np.where(wet, 35.0, mc10)


def daylight_hours(lat_deg: float, dates) -> np.ndarray:
    """
    NFDRS78 DAYLIT (Cohen & Deeming 1985 pp. 4-5).

    ``PHI = LAT * 0.01745``; ``DECL = 0.41008 * sin((JDATE - 82) * 0.01745)``;
    ``DAYLIT = 24 * (1 - acos(tan(PHI) * tan(DECL)) / pi)``.

    Parameters
    ----------
    lat_deg : float
        Station latitude, decimal degrees north.
    dates : array-like of datetime
        Dates; only the day of year is used.

    Returns
    -------
    np.ndarray
        Hours of daylight.
    """
    jd = pd.DatetimeIndex(dates).dayofyear.to_numpy(float)
    decl = 0.41008 * np.sin((jd - 82) * 0.01745)
    x = np.clip(np.tan(lat_deg * 0.01745) * np.tan(decl), -1, 1)
    return 24 * (1 - np.arccos(x) / np.pi)


def nfdrs78_100_1000(
    daily: pd.DataFrame,
    daylight_hr: float | pd.Series | np.ndarray | None = None,
    lat_deg: float | None = None,
    climate_class: int = 2,
    fm100_init: float | None = None,
    fm1000_init: float | None = None,
    snow_col: str | None = "snow",
) -> pd.DataFrame:
    """
    NFDRS78 100-hr and 1000-hr fuel moisture for ONE station's daily frame (Cohen & Deeming 1985 pp. 4-5).

    Needs: ``temp_f`` / ``rh_pct`` (obs), ``tmax_f`` / ``tmin_f`` / ``rhmax_pct`` /
    ``rhmin_pct`` (24-h extremes; fall back to the obs values), ``precip_dur24_hr``,
    ``date``; ``daylight_hr`` or ``lat_deg`` (DAYLIT from latitude and Julian date, pp. 4-5). ::

        EMCBAR = (DAYLIT*EMCMIN + (24-DAYLIT)*EMCMAX) / 24
        BNDRYH = ((24-PPTDUR)*EMCBAR + PPTDUR*(0.5*PPTDUR + 41)) / 24 ;  MC100 = YMC100 + (BNDRYH - YMC100)*K100
        BNDRYT = ((24-PPTDUR)*EMCBAR + PPTDUR*(2.7*PPTDUR + 76)) / 24 ;  BDYBAR = 7-day mean of BNDRYT
        MC1000 = PM1000 + (BDYBAR - PM1000)*K1000, PM1000 = MC1000 of the SEVENTH previous day (p. 5)

    Initial values: ``YMC100 = 5 + 5*CLIMAT``, ``MC1000 = BNDRYT = 10 + 5*CLIMAT`` unless given.
    Snow (column ``snow_col``, True when snow on the ground at the observation):
    ``RHMAX = RHMIN = 100`` (pp. 5-6, "snowing or fuels covered by ice, snow"); the
    observed precipitation duration is kept, which matched FireFamilyPlus 5 better
    than ``PPTDUR = 0`` (season MAE 0.36 vs 0.49; QC_LOG 2026-12-01). Gaps in the
    record continue from the last values. The seven-day lag matters: a one-day
    form moved six times too fast (day-to-day sd 1.45 vs FFP 0.75).
    VERIFIED against FFP5 (Pickle Gulch 2005-2025): in-season MAE 0.36 (100-hr) and 0.9 (1000-hr).

    Parameters
    ----------
    daily : pd.DataFrame
        One station, one row per day (output of :func:`daily_observations`).
    daylight_hr : float or array-like, optional
        Daylight hours; computed from ``lat_deg`` when None.
    lat_deg : float, optional
        Station latitude (decimal degrees) for DAYLIT.
    climate_class : int
        NFDRS climate class 1-4 (sets the initial values).
    fm100_init, fm1000_init : float, optional
        Starting moistures; defaults from the climate class.
    snow_col : str or None
        Column holding the snow flag; None disables the snow rule.

    Returns
    -------
    pd.DataFrame
        Copy sorted by date with ``daylight_hr, emcbar, fm100, fm1000`` added.

    Raises
    ------
    ValueError
        If neither ``daylight_hr`` nor ``lat_deg`` is given.
    """
    d = daily.sort_values("date").reset_index(drop=True)
    tmax = d["tmax_f"].fillna(d["temp_f"]) if "tmax_f" in d else d["temp_f"]
    tmin = d["tmin_f"].fillna(d["temp_f"]) if "tmin_f" in d else d["temp_f"]
    rhmax = (d["rhmax_pct"].fillna(d["rh_pct"]) if "rhmax_pct" in d else d["rh_pct"]).to_numpy(float)
    rhmin = (d["rhmin_pct"].fillna(d["rh_pct"]) if "rhmin_pct" in d else d["rh_pct"]).to_numpy(float)
    if snow_col and snow_col in d:
        sn = d[snow_col].fillna(False).to_numpy(bool)
        rhmax = np.where(sn, 100.0, rhmax)
        rhmin = np.where(sn, 100.0, rhmin)
    emc_min = calc_emc(tmax.to_numpy(float), rhmin)   # afternoon: hot and dry
    emc_max = calc_emc(tmin.to_numpy(float), rhmax)   # night: cool and humid
    if daylight_hr is None:
        if lat_deg is None:
            raise ValueError("give daylight_hr or lat_deg")
        dl = daylight_hours(lat_deg, d["date"])
    else:
        dl = np.broadcast_to(np.asarray(daylight_hr, float), emc_min.shape)
    emcbar = (dl * emc_min + (24 - dl) * emc_max) / 24
    pdur_series = d["precip_dur24_hr"] if "precip_dur24_hr" in d else pd.Series(0, index=d.index)
    pdur = np.clip(pdur_series.fillna(0).to_numpy(float), 0, 24)
    bndryh = ((24 - pdur) * emcbar + pdur * (0.5 * pdur + 41)) / 24
    bndryt = ((24 - pdur) * emcbar + pdur * (2.7 * pdur + 76)) / 24
    y100 = (5 + 5 * climate_class) if fm100_init is None else fm100_init
    init1000 = (10 + 5 * climate_class) if fm1000_init is None else fm1000_init
    bt_arr = [init1000] * 7
    mc_arr = [init1000] * 7
    mc100 = np.empty(len(d))
    mc1000 = np.empty(len(d))
    for i in range(len(d)):
        y100 = y100 + (bndryh[i] - y100) * K100
        bt_arr = bt_arr[1:] + [bndryt[i]]
        new = mc_arr[0] + (float(np.mean(bt_arr)) - mc_arr[0]) * K1000
        mc_arr = mc_arr[1:] + [new]
        mc100[i], mc1000[i] = y100, new
    d["daylight_hr"], d["emcbar"], d["fm100"], d["fm1000"] = dl, emcbar, mc100, mc1000
    return d


# ──────────────────────────────────────────────────────────────────────────────
# Hourly record -> daily NFDRS observation
# ──────────────────────────────────────────────────────────────────────────────

def _with_station(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.copy()
    if "station_id" not in h:
        h["station_id"] = "_"
    h["datetime_lst"] = pd.to_datetime(h["datetime_lst"])
    return h


def peak_hour_obs(hourly: pd.DataFrame, hour: int = 13, tolerance_hr: int = 0) -> pd.DataFrame:
    """
    One row per station-day at ``hour`` LST (NFDRS / FFP 13:00 convention).

    ``tolerance_hr > 0`` accepts the nearest observation within that many hours
    when the hour is missing. Adds ``date`` and ``hour_used``. The 24-h
    precipitation ending at the observation hour (``precip24_in``) and its
    duration (``precip_dur24_hr``, hours with precipitation > 0) are appended
    for the NFDRS boundary equations: the record's own 24-h fields are used
    where the frame carries them (FW13 archives), otherwise they are derived
    from the hourly ``precip_in`` amounts. Verified against NFDRS4 on 7,639
    station-days (100 % equal 13:00 observation and 24-h precipitation).

    Parameters
    ----------
    hourly : pd.DataFrame
        Hourly frame with ``datetime_lst`` and ``precip_in``; ``station_id`` optional.
    hour : int
        Observation hour, local standard time.
    tolerance_hr : int
        Accept the nearest row within this many hours when ``hour`` is missing.

    Returns
    -------
    pd.DataFrame
        One row per station-day.
    """
    h = _with_station(hourly)
    h["date"] = h["datetime_lst"].dt.normalize()
    h["hour"] = h["datetime_lst"].dt.hour
    h["_d"] = (h["hour"] - hour).abs()
    cand = h[h["_d"] <= tolerance_hr].sort_values(["station_id", "date", "_d"])
    obs = cand.drop_duplicates(["station_id", "date"], keep="first").rename(columns={"hour": "hour_used"})
    for c in ("precip24_in", "precip_dur24_hr"):
        if c not in obs:
            obs[c] = np.nan
    if "precip_in" not in h:
        h["precip_in"] = np.nan
    # 24-h precip ending at the obs hour: the record's own 24-h fields where present,
    # else the sum of the hourly amounts over the 24 h ending at the observation
    h["pday"] = (h["datetime_lst"] - pd.Timedelta(hours=hour + 1)).dt.normalize() + pd.Timedelta(days=1)
    pr = h.groupby(["station_id", "pday"]).agg(
        _p24=("precip_in", lambda s: s.sum(min_count=1)),
        _d24=("precip_in", lambda s: int((s.fillna(0) > 0).sum()) if s.notna().any() else np.nan),
    ).reset_index().rename(columns={"pday": "date"})
    obs = obs.merge(pr, on=["station_id", "date"], how="left")
    obs["precip24_in"] = obs["precip24_in"].astype(float).fillna(obs["_p24"])
    obs["precip_dur24_hr"] = obs["precip_dur24_hr"].astype(float).fillna(obs["_d24"])
    return obs.drop(columns=["_d", "_p24", "_d24"]).reset_index(drop=True)


def daily_extremes(hourly: pd.DataFrame, hour: int = 13) -> pd.DataFrame:
    """
    24-h max/min temperature and RH over the 24 h ending at ``hour`` LST, per station-day.

    The NFDRS78 100/1000-hr boundary uses these extremes (the FW13 'O' record
    carried them). Verified against NFDRS4's 24-h window (100 % equal).

    Parameters
    ----------
    hourly : pd.DataFrame
        Hourly frame with ``datetime_lst, temp_f, rh_pct``; ``station_id`` optional.
    hour : int
        Observation hour the 24-h window ends at.

    Returns
    -------
    pd.DataFrame
        ``station_id, date, tmax_f, tmin_f, rhmax_pct, rhmin_pct, n_hours``
        (hours with a temperature).
    """
    h = _with_station(hourly)[["station_id", "datetime_lst", "temp_f", "rh_pct"]]
    h["date"] = (h["datetime_lst"] - pd.Timedelta(hours=hour + 1)).dt.normalize() + pd.Timedelta(days=1)
    g = h.groupby(["station_id", "date"]).agg(
        tmax_f=("temp_f", "max"), tmin_f=("temp_f", "min"),
        rhmax_pct=("rh_pct", "max"), rhmin_pct=("rh_pct", "min"),
        n_hours=("temp_f", "count"),
    ).reset_index()
    return g


#: Fraction of clear-sky 13:00 solar -> SOW 0 / 1 / 2 / 3 (fit to FFP5's calculated SOW, 88 % agreement).
SOW_SOLAR_THRESHOLDS = (0.96, 0.84, 0.55)


def sow_from_solar(
    hourly: pd.DataFrame,
    hour: int = 13,
    thresholds=SOW_SOLAR_THRESHOLDS,
    window_days: int = 7,
    clear_sky_pct: float = 98.0,
) -> pd.DataFrame:
    """
    State-of-weather code (0 clear, 1 scattered, 2 broken, 3 overcast) per station-day from solar radiation.

    The solar radiation at ``hour`` is taken as a fraction of a per-station
    clear-sky reference (the ``clear_sky_pct`` percentile of that hour's solar
    within ±``window_days`` of the day of year, needing > 20 observations).
    Thresholds were fit to FireFamilyPlus 5's calculated SOW at Pickle Gulch
    (88 % agreement, misses almost all between neighbouring classes; absolute
    W/m² thresholds only 66 %). FFP5's own thresholds (Weather -> Hourly Data
    Analysis) should replace this once known. Rain or snow at the observation
    is not a solar signal; combine with the snow flag and precipitation separately.

    Parameters
    ----------
    hourly : pd.DataFrame
        Hourly frame with ``datetime_lst, solar_rad``; ``station_id`` optional.
    hour : int
        Observation hour.
    thresholds : tuple of 3 floats
        Descending cut points on the clear-sky fraction for codes 0 / 1 / 2.
    window_days : int
        Half-width of the day-of-year window for the clear-sky reference.
    clear_sky_pct : float
        Percentile of windowed solar taken as the clear-sky reference.

    Returns
    -------
    pd.DataFrame
        ``station_id, date, solar_frac, sow`` (NaN where no reference).
    """
    h = _with_station(hourly)
    h = h[h["datetime_lst"].dt.hour == hour][["station_id", "datetime_lst", "solar_rad"]].copy()
    h["date"] = h["datetime_lst"].dt.normalize()
    h["doy"] = h["date"].dt.dayofyear
    out = []
    for sid, g in h.groupby("station_id"):
        doy = g["doy"].to_numpy()
        sol = g["solar_rad"].to_numpy(float)
        ref = np.full(367, np.nan)
        for dd in range(1, 367):
            w = np.abs(((doy - dd + 183) % 366) - 183) <= window_days
            if (w & ~np.isnan(sol)).sum() > 20:
                ref[dd] = np.nanpercentile(sol[w], clear_sky_pct)
        frac = sol / ref[doy]
        a, b, c = thresholds
        sow = np.where(np.isnan(frac), np.nan,
                       np.where(frac >= a, 0, np.where(frac >= b, 1, np.where(frac >= c, 2, 3))))
        out.append(pd.DataFrame({"station_id": sid, "date": g["date"].to_numpy(), "solar_frac": frac, "sow": sow}))
    if not out:
        return pd.DataFrame(columns=["station_id", "date", "solar_frac", "sow"])
    return pd.concat(out, ignore_index=True)


def daily_observations(
    hourly: pd.DataFrame,
    hour: int = 13,
    tolerance_hr: int = 0,
    sow_col: str | None = None,
    snow_col: str = "snow",
) -> pd.DataFrame:
    """
    Hourly frame -> the NFDRS daily observation ready for the NFDRS78 equations.

    Combines :func:`peak_hour_obs` (the ``hour`` LST row, 24-h precipitation and
    duration), :func:`daily_extremes` (24-h T/RH extremes ending at ``hour``) and
    :func:`sow_from_solar` (state of weather from ``solar_rad``) into one row per
    station-day. When the hourly frame already carries an observed state-of-weather
    code, name it with ``sow_col`` and it takes precedence over the solar estimate
    where present (FFP5's "Use SR_SOW if SOW is missing"). Snow is carried as its
    own column and handled by :func:`dead_fm_1_10` / :func:`nfdrs78_100_1000`; rain
    at the observation is not coded here (the verified pipeline did not), pass an
    observed SOW 5-7 through ``sow_col`` for the 35 % rule.

    Parameters
    ----------
    hourly : pd.DataFrame
        Columns ``datetime_lst, temp_f, rh_pct`` required; ``precip_in, solar_rad,
        wind_speed_mph, wind_dir_deg, snow`` used when present; ``station_id`` optional.
    hour : int
        Observation hour, local standard time (13 for NFDRS / FFP).
    tolerance_hr : int
        Passed to :func:`peak_hour_obs`.
    sow_col : str, optional
        Hourly column with an observed SOW code.
    snow_col : str
        Hourly column with the snow flag (bool / 0-1); carried to the daily frame
        as ``snow`` (False when absent).

    Returns
    -------
    pd.DataFrame
        One row per station-day: the observation-hour columns plus ``date,
        hour_used, precip24_in, precip_dur24_hr, tmax_f, tmin_f, rhmax_pct,
        rhmin_pct, n_hours, solar_frac, sow, snow``.
    """
    h = _with_station(hourly)
    obs = peak_hour_obs(h, hour=hour, tolerance_hr=tolerance_hr)
    ext = daily_extremes(h, hour=hour)
    obs = obs.merge(ext, on=["station_id", "date"], how="left")
    if "solar_rad" in h:
        s = sow_from_solar(h, hour=hour)
        obs = obs.merge(s, on=["station_id", "date"], how="left")
    else:
        obs["solar_frac"] = np.nan
        if "sow" not in obs:          # keep an hourly "sow" column (sow_col="sow") instead of blanking it
            obs["sow"] = np.nan
    if sow_col and sow_col in obs:
        obs["sow"] = obs[sow_col].astype(float).fillna(obs["sow"])
    if snow_col in obs:
        obs["snow"] = obs[snow_col].fillna(False).astype(bool)
    else:
        obs["snow"] = False
    return obs.sort_values(["station_id", "date"]).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Wind table (FireFamilyPlus "Fire Risk Export for FlamMap")
# ──────────────────────────────────────────────────────────────────────────────

def wind_table_ffp(
    hourly: pd.DataFrame,
    bin_mph: float = 5.0,
    max_bin: float = 300.0,
    n_sectors: int = 8,
    include_gusts: bool = True,
    drop_calm: bool = True,
) -> pd.DataFrame:
    """
    Wind speed x direction frequency table as FireFamilyPlus 5's "Fire Risk Export for FlamMap" writes it.

    Verified to 0.00 % (half-L1) against the Harbison Meadow export (2026-12-02):
    10-min average records and, when ``include_gusts``, gust records pooled;
    calms (speed 0) dropped but kept in the denominator, so the table sums to
    less than 100; speed bins half-open ``[k*bin, (k+1)*bin)`` labelled by the
    UPPER edge (a 5 mph hour is in bin 10); sectors of ``360/n_sectors`` degrees
    CENTRED on their labels (45, 90, ... 360 = north). Values are % of all pooled
    observations. Filter ``hourly`` to the season / hours of day first.

    Parameters
    ----------
    hourly : pd.DataFrame
        ``wind_speed_mph, wind_dir_deg`` and, with ``include_gusts``,
        ``gust_mph, gust_dir_deg``.
    bin_mph, max_bin : float
        Speed bin width and the top bin label (speeds above are folded in).
    n_sectors : int
        Number of direction sectors.
    include_gusts, drop_calm : bool
        Pool gust records; drop calms from the numerator only.

    Returns
    -------
    pd.DataFrame
        Rows ``speed_upper_mph``, columns ``sector_centre_deg``, percent.
    """
    parts = [(hourly["wind_speed_mph"], hourly["wind_dir_deg"])]
    if include_gusts:
        parts.append((hourly["gust_mph"], hourly["gust_dir_deg"]))
    sp = np.concatenate([np.asarray(a, float) for a, _ in parts])
    dr = np.concatenate([np.asarray(b, float) for _, b in parts])
    ok = ~np.isnan(sp) & ~np.isnan(dr)
    n_all = int(ok.sum())
    if drop_calm:
        ok &= sp > 0
    sp, dr = sp[ok], dr[ok]
    sb = np.minimum(np.floor(sp / bin_mph) * bin_mph + bin_mph, max_bin)
    w = 360.0 / n_sectors
    sec = (np.round(dr / w) * w) % 360
    sec[sec == 0] = 360
    t = pd.crosstab(sb, sec) / n_all * 100
    t = t.reindex(index=np.arange(bin_mph, max_bin + bin_mph, bin_mph),
                  columns=np.arange(w, 360 + w, w)).fillna(0.0)
    t.index.name, t.columns.name = "speed_upper_mph", "sector_centre_deg"
    return t


# ──────────────────────────────────────────────────────────────────────────────
# Energy release component (Cohen & Deeming 1985 pp. 9-12, appendix p. 15)
# ──────────────────────────────────────────────────────────────────────────────

LB_PER_FT2_PER_TON_AC = 0.0459137
STD = STL = 0.0555     # inert mineral fraction, dead / live
SD = SL = 0.01         # silica-free mineral fraction
RHOD = RHOL = 32.0     # particle density lb/ft3


@dataclass(frozen=True)
class FuelModel78:
    """One row of the 1978 fuel-model table (PSW-GTR-82 appendix, p. 15)."""
    code: str
    sg1: float; sg10: float; sg100: float; sg1000: float; sgwood: float; sgherb: float   # ft^-1 (0 = absent)
    w1: float; w10: float; w100: float; w1000: float; wwood: float; wherb: float           # tons/acre
    depth: float   # ft
    mxd: float     # % dead moisture of extinction
    hd: float      # Btu/lb, dead and live heat of combustion (HD = HL in the 1978 table)
    scm: float
    wndfc: float

    @property
    def hl(self) -> float:
        return self.hd


#: Appendix, p. 15 (surface-area-to-volume ratios ft^-1; loadings tons/acre).
FUEL_MODELS = {
    "G": FuelModel78("G", 2000, 109, 30, 8, 1500, 2000, 2.5, 2.0, 5.0, 12.0, 0.5, 0.5, 1.00, 25, 8000, 30, 0.4),
    "H": FuelModel78("H", 2000, 109, 30, 8, 1500, 2000, 1.5, 1.0, 2.0, 2.0, 0.5, 0.5, 0.30, 20, 8000, 8, 0.4),
    "C": FuelModel78("C", 2000, 109, 0, 0, 1500, 2500, 0.4, 1.0, 0.0, 0.0, 0.5, 0.8, 0.75, 20, 8000, 32, 0.4),
    "T": FuelModel78("T", 2500, 109, 0, 0, 1500, 2000, 1.0, 1.5, 0.0, 0.0, 2.5, 0.5, 1.25, 15, 8000, 73, 0.6),
}


def _safe_div(a, b):
    b = np.asarray(b, float)
    shape = np.broadcast(a, b).shape
    return np.divide(a, b, out=np.zeros_like(np.broadcast_to(a, shape), dtype=float), where=b != 0)


def herb_transfer(mcherb, fm: FuelModel78):
    """
    Herbaceous load transferred to the 1-hr class (Cohen & Deeming 1985 p. 7, eqs. 5-8).

    ``FCTCUR = 1.33 - 0.0111 * MCHERB`` in [0, 1].

    Parameters
    ----------
    mcherb : array-like
        Herbaceous moisture (%).
    fm : FuelModel78
        Fuel model.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(W1P, WHERBP)`` in tons/acre.
    """
    fctcur = np.clip(1.33 - 0.0111 * np.asarray(mcherb, float), 0.0, 1.0)
    wherbc = fctcur * fm.wherb
    return fm.w1 + wherbc, fm.wherb - wherbc


def erc(mc1, mc10, mc100, mc1000, mcherb, mcwood, fm: FuelModel78 | str = "G", wet=None,
        round_: bool = False, return_parts: bool = False):
    """
    NFDRS78 energy release component, ``ERC = 0.04 * IRE * TAU`` (Cohen & Deeming 1985 pp. 9-12).

    The paper rounds (IRND); FFP5 reports one decimal, so ``round_=False``
    matches FFP5. Moistures in percent. ``wet`` (bool array) zeroes ERC where
    given; FFP5 does NOT apply the wet/snow zero rule of p. 5 to ERC (verified
    2026-12-01: on snow days ERC falls to zero through the moisture damping
    alone), so leave it None for FFP parity. Verified against FFP5 at eight
    stations, 2006-2025: MAE 0.05-0.12 given FFP's moistures; pooled fire-season
    percentiles ours / FFP5 p50 39.6 / 39.7, p97 70.9 / 71.2, p99 76.7 / 77.0.

    Parameters
    ----------
    mc1, mc10, mc100, mc1000 : array-like
        Dead fuel moistures (%).
    mcherb, mcwood : array-like
        Live herbaceous and woody moistures (%).
    fm : FuelModel78 or str
        Fuel model or its code in :data:`FUEL_MODELS` (G, H, C, T).
    wet : array-like of bool, optional
        Zero ERC where True (not FFP5 behaviour).
    round_ : bool
        Apply the paper's IRND.
    return_parts : bool
        Also return a dict of intermediates (IRE, TAU, MXL, BETBAR, ...).

    Returns
    -------
    np.ndarray or (np.ndarray, dict)
    """
    fm = FUEL_MODELS[fm] if isinstance(fm, str) else fm
    mc1, mc10, mc100, mc1000 = (np.asarray(x, float) for x in (mc1, mc10, mc100, mc1000))
    mcherb, mcwood = np.asarray(mcherb, float), np.asarray(mcwood, float)
    k = LB_PER_FT2_PER_TON_AC
    w1p_ta, wherbp_ta = herb_transfer(mcherb, fm)
    w1p, wherbp = w1p_ta * k, wherbp_ta * k
    w10, w100, w1000, wwood = fm.w10 * k, fm.w100 * k, fm.w1000 * k, fm.wwood * k
    # total and net loadings (p. 9)
    wtotd = w1p + w10 + w100 + w1000
    wtotl = wherbp + wwood
    wtot = wtotd + wtotl
    w1n, w10n, w100n = w1p * (1 - STD), w10 * (1 - STD), w100 * (1 - STD)
    wherbn, wwoodn = wherbp * (1 - STL), wwood * (1 - STL)
    rhobed = (wtot - w1000) / fm.depth
    rhobar = ((wtotl * RHOL) + (wtotd * RHOD)) / wtot
    betbar = rhobed / rhobar
    etasd = 0.174 * SD ** -0.19
    etasl = 0.174 * SL ** -0.19
    # heating numbers and dead-to-live ratio (p. 10)
    hn1 = w1n * np.exp(-138.0 / fm.sg1)
    hn10 = w10n * np.exp(-138.0 / fm.sg10)
    hn100 = w100n * np.exp(-138.0 / fm.sg100) if fm.sg100 > 0 else 0.0
    hnherb = wherbn * np.exp(-500.0 / fm.sgherb) if fm.sgherb > 0 else 0.0
    hnwood = wwoodn * np.exp(-500.0 / fm.sgwood) if fm.sgwood > 0 else 0.0
    wrat = _safe_div(hn1 + hn10 + hn100, hnherb + hnwood)
    # spread-component surface areas, for SGBRT used in TAU (pp. 10, 12)
    sa1, sa10 = (w1p / RHOD) * fm.sg1, (w10 / RHOD) * fm.sg10
    sa100 = (w100 / RHOD) * fm.sg100
    saherb, sawood = (wherbp / RHOL) * fm.sgherb, (wwood / RHOL) * fm.sgwood
    sadead, salive = sa1 + sa10 + sa100, saherb + sawood
    f1, f10, f100 = _safe_div(sa1, sadead), _safe_div(sa10, sadead), _safe_div(sa100, sadead)
    fherb, fwood = _safe_div(saherb, salive), _safe_div(sawood, salive)
    fdead, flive = _safe_div(sadead, sadead + salive), _safe_div(salive, sadead + salive)
    sgbrd = f1 * fm.sg1 + f10 * fm.sg10 + f100 * fm.sg100
    sgbrl = fherb * fm.sgherb + fwood * fm.sgwood
    sgbrt = fdead * sgbrd + flive * sgbrl
    # ERC weighting by loading (pp. 11-12)
    f1e, f10e, f100e, f1000e = w1p / wtotd, w10 / wtotd, w100 / wtotd, w1000 / wtotd
    fherbe, fwoode = _safe_div(wherbp, wtotl), _safe_div(wwood, wtotl)
    fdeade, flivee = wtotd / wtot, wtotl / wtot
    wdedne, wlivne = wtotd * (1 - STD), wtotl * (1 - STL)
    sgbrde = f1e * fm.sg1 + f10e * fm.sg10 + f100e * fm.sg100 + f1000e * fm.sg1000
    sgbrle = fwoode * fm.sgwood + fherbe * fm.sgherb
    sgbrte = fdeade * sgbrde + flivee * sgbrle
    betope = 3.348 * sgbrte ** -0.8189
    gmamxe = sgbrte ** 1.5 / (495.0 + 0.0594 * sgbrte ** 1.5)
    ade = 133.0 * sgbrte ** -0.7913
    gmaope = gmamxe * (betbar / betope) ** ade * np.exp(ade * (1.0 - betbar / betope))
    wtmcde = f1e * mc1 + f10e * mc10 + f100e * mc100 + f1000e * mc1000
    wtmcle = fwoode * mcwood + fherbe * mcherb
    # live moisture of extinction (pp. 10-11)
    mclfe = _safe_div(mc1 * hn1 + mc10 * hn10 + mc100 * hn100, hn1 + hn10 + hn100)
    mxl = np.maximum((2.9 * wrat * (1.0 - mclfe / fm.mxd) - 0.226) * 100.0, fm.mxd)
    dedrte = wtmcde / fm.mxd
    livrte = _safe_div(wtmcle, mxl)
    etamde = np.clip(1.0 - 2.0 * dedrte + 1.5 * dedrte ** 2 - 0.5 * dedrte ** 3, 0.0, 1.0)
    etamle = np.clip(1.0 - 2.0 * livrte + 1.5 * livrte ** 2 - 0.5 * livrte ** 3, 0.0, 1.0)
    ire = gmaope * ((fdeade * wdedne * fm.hd * etasd * etamde) + (flivee * wlivne * fm.hl * etasl * etamle))
    tau = 384.0 / sgbrt
    erc_val = 0.04 * ire * tau
    if round_:
        erc_val = np.rint(erc_val)
    if wet is not None:
        erc_val = np.where(np.asarray(wet, bool), 0.0, erc_val)
    if return_parts:
        return erc_val, dict(ire=ire, tau=tau, mxl=mxl, betbar=betbar, betope=betope, sgbrte=sgbrte, sgbrt=sgbrt,
                             wtmcde=wtmcde, wtmcle=wtmcle, etamde=etamde, etamle=etamle,
                             w1p_ta=w1p_ta, wherbp_ta=wherbp_ta)
    return erc_val


# ──────────────────────────────────────────────────────────────────────────────
# Live fuel moisture, 1978 model (Cohen & Deeming 1985 pp. 6-9; Burgan 1979)
# ──────────────────────────────────────────────────────────────────────────────

HERBGA = {1: -70.0, 2: -100.0, 3: -137.5, 4: -185.0}
HERBGB = {1: 12.8, 2: 14.0, 3: 15.5, 4: 17.4}
ANNTA = {1: -150.5, 2: -187.7, 3: -245.2, 4: -305.2}
ANNTB = {1: 18.4, 2: 19.6, 3: 22.0, 4: 24.3}
PERTA = {1: 11.2, 2: -10.3, 3: -42.7, 4: -93.5}
PERTB = {1: 7.4, 2: 8.3, 3: 9.8, 4: 12.2}
WOODGA = {1: 12.5, 2: -5.0, 3: -22.5, 4: -45.0}
WOODGB = {1: 7.5, 2: 8.2, 3: 8.9, 4: 9.8}
PREGRN = {1: 50.0, 2: 60.0, 3: 70.0, 4: 80.0}


def _kwet(mc1000, diff):
    if diff <= 0:
        return 1.0
    if mc1000 > 25:
        return 1.0
    if mc1000 < 10:
        return 0.5
    return 0.0333 * mc1000 + 0.1675


def live_fuel_moisture(
    daily: pd.DataFrame,
    climate_class: int = 2,
    annual: bool = False,
    greenup: tuple[int, int] = (6, 7),
    brush_dormant: tuple[int, int] | None = (9, 15),
    freeze_rule: bool = True,
    freeze_after: tuple[int, int] = (12, 31),
) -> pd.DataFrame:
    """
    NFDRS 1978 herbaceous (annual / perennial) and woody live-fuel moisture for ONE station.

    Stages (herbaceous): pregreen (MCHERB = MC1, whole herb load in the 1-hr class)
    -> greenup (declared on a date; MCHERB phased from MCHRBI to the potential
    MCHRBP over 7 x climate-class days) -> green (MCHERB = HERBGA + HERBGB * X1000
    while > 120) -> transition (perennials PERTA + PERTB * X1000 in [30, 150]) ->
    cured (<= 30) or frozen (FFP rule: first TMPMIN <= 25 F, or fifth day with
    TMPMIN 26-32 F -> MCHERB = MC1 until next greenup). Woody: PREGRN (50/60/70/80
    by climate class) until greenup, phased to WOODGA + WOODGB * MC1000, then that in
    [PREGRN, 200]; dormant again at the brush-dormant date or on freeze. X1000 is
    MC1000 integrated with the wetting (KWET) and temperature (KTMP) factors from
    the greenup day (p. 7).

    FFP5 details (verified 2026-12-01, eight stations): during greenup MCHRBI is the
    day's MC1 (the pregreen herb value), not a 30 % floor; greenup lasts 7 x climate
    class days starting on the greenup date (13 ramp days + switch at class 2);
    perennials return to the green stage whenever HERBGA + HERBGB * X1000 > 120;
    herbs freeze (MCHERB = MC1) the day AFTER the brush-dormant date; the TMPMIN
    frost rule is gated by ``freeze_after`` (FFP's 'Freeze DOY', 12/31 at the
    benchmark stations, so August frosts do not end greenup). Residual: FFP's
    X1000 integrator moves ~0.6 of the 1000-hr change in both directions against
    the paper's KWET/KTMP form (ours ~1.3 too high in July at one station) —
    left as is, ERC effect < 0.2.

    Parameters
    ----------
    daily : pd.DataFrame
        One station, columns ``date, mc1, mc1000, tmax_f, tmin_f``.
    climate_class : int
        NFDRS climate class 1-4.
    annual : bool
        Annual herbs (cannot rise in transition, stay cured) instead of perennial.
    greenup : (month, day)
        FFP 'Greenup DOY'; declared every year.
    brush_dormant : (month, day) or None
        FFP 'Brush Dormant DOY' with 'Use' checked: woody returns to PREGRN and
        herbs freeze from the following day. None = only on freeze.
    freeze_rule : bool
        Apply the TMPMIN frost rule.
    freeze_after : (month, day)
        FFP 'Freeze DOY'; the frost rule applies on and after this date.

    Returns
    -------
    pd.DataFrame
        Copy sorted by date with ``mcherb, mcwood, herb_stage, x1000`` added.
    """
    d = daily.sort_values("date").reset_index(drop=True)
    cc = int(climate_class)
    mc1 = d["mc1"].to_numpy(float)
    mc1000 = d["mc1000"].to_numpy(float)
    tmax = d["tmax_f"].to_numpy(float)
    tmin = d["tmin_f"].to_numpy(float)
    md = (d["date"].dt.month * 100 + d["date"].dt.day).to_numpy()
    year = d["date"].dt.year.to_numpy()
    g_md = greenup[0] * 100 + greenup[1]
    f_md = freeze_after[0] * 100 + freeze_after[1]
    b_md = None if brush_dormant is None else brush_dormant[0] * 100 + brush_dormant[1]
    n = len(d)
    mcherb = np.empty(n)
    mcwood = np.empty(n)
    stage = np.empty(n, dtype=object)
    x1000 = np.full(n, np.nan)
    st = "pregreen"
    herb = np.nan
    wood = PREGRN[cc]
    grnday = 0
    x = np.nan
    yx = np.nan
    ym1000 = np.nan
    mcwodi = PREGRN[cc]
    cold_days = 0
    last_year = None
    frozen = False
    for i in range(n):
        if last_year is not None and year[i] != last_year:
            cold_days = 0
        last_year = year[i]
        prev_herb = herb if not np.isnan(herb) else mc1[i]
        # greenup declaration
        if st in ("pregreen", "cured", "frozen") and md[i] == g_md:
            st = "greenup"
            grnday = 0
            frozen = False
            mcwodi = max(PREGRN[cc], wood)
            x = mc1000[i]
            yx = x
            ym1000 = mc1000[i]
        # X1000 integration from greenup on
        if st in ("greenup", "green", "transition") and not np.isnan(ym1000):
            diff = mc1000[i] - ym1000
            ktmp = 0.6 if (tmax[i] + tmin[i]) / 2.0 <= 50.0 else 1.0
            x = yx + diff * _kwet(mc1000[i], diff) * ktmp
            yx = x
            ym1000 = mc1000[i]
        # dormancy date: herbs frozen from the day after (FFP5)
        if b_md is not None and st in ("greenup", "green", "transition", "cured") and md[i] > b_md:
            frozen = True
            st = "frozen"
        # freeze rule (FFP): first TMPMIN <= 25 F, or fifth day with TMPMIN in 26-32, after the Freeze DOY
        if freeze_rule and st in ("greenup", "green", "transition", "cured") and md[i] >= f_md:
            if tmin[i] <= 25:
                frozen = True
            elif 26 <= tmin[i] <= 32:
                cold_days += 1
                if cold_days >= 5:
                    frozen = True
            if frozen:
                st = "frozen"
        # herbaceous
        if st == "pregreen" or st == "frozen":
            herb = mc1[i]
        elif st == "greenup":
            grnday += 1
            gren = min(grnday / (7.0 * cc), 1.0)
            mchrbp = HERBGA[cc] + HERBGB[cc] * x
            mchrbi = mc1[i]
            herb = mchrbi + (mchrbp - mchrbi) * gren
            if gren >= 1.0:
                st = "green" if mchrbp > 120 else "transition"
        if st in ("green", "transition", "cured"):
            mchrbp = HERBGA[cc] + HERBGB[cc] * x
            if annual and st == "cured":
                herb = mc1[i]                                   # annuals stay cured until the next greenup
            elif mchrbp > 120.0 and not (annual and st == "transition"):
                st = "green"
                herb = min(mchrbp, 250.0)                       # green while the potential exceeds 120 (pp. 7-8)
            elif annual:
                herb = max(min(ANNTA[cc] + ANNTB[cc] * x, prev_herb), 30.0)   # annuals cannot rise in transition
                st = "cured" if herb <= 30.0 else "transition"
                if st == "cured":
                    herb = mc1[i]
            else:
                herb = float(np.clip(PERTA[cc] + PERTB[cc] * x, 30.0, 150.0))  # perennials may re-green
                st = "cured" if herb <= 30.0 else "transition"
        # woody
        if st in ("pregreen", "frozen"):
            wood = PREGRN[cc]
        elif st == "greenup":
            gren = min(grnday / (7.0 * cc), 1.0)
            mcwodp = WOODGA[cc] + WOODGB[cc] * mc1000[i]
            wood = mcwodi + (mcwodp - mcwodi) * gren
        else:
            wood = float(np.clip(WOODGA[cc] + WOODGB[cc] * mc1000[i], PREGRN[cc], 200.0))
        if b_md is not None and md[i] >= b_md:
            wood = PREGRN[cc]
        mcherb[i], mcwood[i], stage[i], x1000[i] = herb, wood, st, x
    d["mcherb"], d["mcwood"], d["herb_stage"], d["x1000"] = mcherb, mcwood, stage, x1000
    return d


# ──────────────────────────────────────────────────────────────────────────────
# One-station chain
# ──────────────────────────────────────────────────────────────────────────────

def nfdrs78_daily(
    daily: pd.DataFrame,
    lat_deg: float,
    climate_class: int = 2,
    fuel_model: str | FuelModel78 = "G",
    weighted_sticks: bool = True,
    live_kwargs: dict | None = None,
    **boundary_kwargs,
) -> pd.DataFrame:
    """
    Daily observations -> MC1, MC10, MC100, MC1000, MCHERB, MCWOOD and ERC for ONE station.

    Chains :func:`nfdrs78_100_1000`, :func:`dead_fm_1_10` (weighted 10-h sticks
    from the same-day MC100 by default, as FFP5), :func:`live_fuel_moisture` and
    :func:`erc` (FFP form: one decimal, no wet-zeroing).

    Parameters
    ----------
    daily : pd.DataFrame
        Output of :func:`daily_observations` for one station (``temp_f, rh_pct,
        sow, snow, tmax_f, tmin_f, rhmax_pct, rhmin_pct, precip_dur24_hr, date``).
    lat_deg : float
        Station latitude for DAYLIT.
    climate_class : int
        NFDRS climate class 1-4.
    fuel_model : str or FuelModel78
        ERC fuel model (default G, as FFP5 / Rhea et al. 2022).
    weighted_sticks : bool
        FFP5's ``(4*MC1 + MC100)/5`` 10-hr form; False gives the paper's 1.28 x EMCPRM.
    live_kwargs : dict, optional
        Extra keywords for :func:`live_fuel_moisture` (greenup, brush_dormant, ...).
    **boundary_kwargs
        Extra keywords for :func:`nfdrs78_100_1000` (fm100_init, snow_col, ...).

    Returns
    -------
    pd.DataFrame
        Sorted by date with ``fm100, fm1000, mc1, mc10, mc1000, mcherb, mcwood,
        herb_stage, x1000, erc`` added (``mc1000`` duplicates ``fm1000`` for the
        live model's column name).
    """
    d = nfdrs78_100_1000(daily, lat_deg=lat_deg, climate_class=climate_class, **boundary_kwargs)
    sow = d["sow"].to_numpy(float) if "sow" in d else None
    snow = d["snow"].fillna(False).to_numpy(bool) if "snow" in d else None
    mc1, mc10 = dead_fm_1_10(
        d["temp_f"].to_numpy(float), d["rh_pct"].to_numpy(float),
        sow=sow, snow=snow, mc100=d["fm100"].to_numpy(float) if weighted_sticks else None,
    )
    d["mc1"], d["mc10"] = mc1, mc10
    d["mc1000"] = d["fm1000"]
    if "tmax_f" not in d:
        d["tmax_f"] = d["temp_f"]
    if "tmin_f" not in d:
        d["tmin_f"] = d["temp_f"]
    d = live_fuel_moisture(d, climate_class=climate_class, **(live_kwargs or {}))
    d["erc"] = erc(d["mc1"], d["mc10"], d["fm100"], d["fm1000"], d["mcherb"], d["mcwood"], fuel_model)
    return d
