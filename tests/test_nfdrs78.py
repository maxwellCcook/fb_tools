"""Synthetic-data checks for fb_tools.weather.nfdrs78 (no station data needed).

Ported from NW_NCFC ``code/tests/test_raws.py`` (fuel-moisture, daily-observation
and wind-table checks; the FW13/FW21 reader tests are left out) and
``test_nfdrs78.py`` (ERC and live-fuel checks). The numerics they pin were
verified against FireFamilyPlus 5 at eight RAWS (NW_NCFC QC_LOG 2026-12-01/02).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fb_tools.weather import nfdrs78
from fb_tools.weather.nfdrs import calc_1hr_fm, calc_10hr_fm_instantaneous, calc_emc
from fb_tools.weather.nfdrs78 import (
    FUEL_MODELS,
    PREGRN,
    daily_observations,
    dead_fm_1_10,
    erc,
    fuel_level_tr,
    herb_transfer,
    live_fuel_moisture,
    nfdrs78_100_1000,
    nfdrs78_daily,
    wind_table_ffp,
)


def make_hourly(days=40, start="2010-06-01", sid="050101", solar=True) -> pd.DataFrame:
    """Synthetic hourly record: diurnal T/RH, rain 02:00-03:00 on day 20 (0.25 in each hour)."""
    t0 = pd.Timestamp(start)
    rows = []
    for d in range(days):
        for h in range(24):
            ts = t0 + pd.Timedelta(days=d, hours=h)
            temp = int(60 + 25 * np.sin((h - 6) / 24 * 2 * np.pi))  # peak ~15:00
            rh = int(np.clip(70 - 45 * np.sin((h - 6) / 24 * 2 * np.pi), 8, 99))
            rain = 0.25 if (d == 20 and h in (2, 3)) else 0.0
            rows.append({
                "station_id": sid, "datetime_lst": ts, "temp_f": temp, "rh_pct": rh,
                "wind_dir_deg": 270, "wind_speed_mph": 5 + (h % 7), "precip_in": rain,
                "solar_rad": (800 if 10 <= h <= 16 else 0) if solar else np.nan, "snow": False,
            })
    return pd.DataFrame(rows)


# ── daily observation helper ──────────────────────────────────────────────────

def test_daily_observations_from_hourly():
    h = make_hourly()
    d = daily_observations(h, hour=13)
    assert len(d) == 40 and (d["hour_used"] == 13).all()
    assert d["date"].is_monotonic_increasing
    # the 24-h window ending 13:00 on 06-21 holds the 02:00/03:00 rain
    r = d[d["date"] == pd.Timestamp("2010-06-21")].iloc[0]
    assert r["precip24_in"] == pytest.approx(0.5) and r["precip_dur24_hr"] == 2
    assert d.loc[d["date"] == pd.Timestamp("2010-06-22"), "precip24_in"].iloc[0] == 0.0
    # 24-h extremes bracket the 13:00 observation
    assert (d["tmax_f"] >= d["temp_f"]).all() and (d["tmin_f"] <= d["temp_f"]).all()
    assert (d["rhmax_pct"] >= d["rh_pct"]).all() and (d["rhmin_pct"] <= d["rh_pct"]).all()
    assert (d["n_hours"].iloc[1:] == 24).all()
    # the clear-sky reference needs > 20 observations within +-7 days of the DOY,
    # so a 40-day record gives no SOW; the column is there and the frame is usable
    assert "sow" in d and d["sow"].dropna().isin([0.0]).all()
    assert (d["snow"] == False).all()  # noqa: E712


def test_daily_observations_without_station_or_solar():
    h = make_hourly(days=5, solar=False).drop(columns=["station_id", "snow"])
    d = daily_observations(h)
    assert len(d) == 5 and d["sow"].isna().all() and (d["snow"] == False).all()  # noqa: E712


def test_sow_from_solar_classes():
    h = make_hourly(days=3 * 365, start="2009-01-01")   # three years so the +-7 d DOY window holds > 20 obs
    t0 = pd.Timestamp("2010-06-01")
    # dim the 13:00 solar on three days to hit each class
    for day, frac in ((10, 0.9), (20, 0.7), (30, 0.3)):
        m = h["datetime_lst"] == t0 + pd.Timedelta(days=day, hours=13)
        h.loc[m, "solar_rad"] = 800 * frac
    s = nfdrs78.sow_from_solar(h, hour=13).set_index("date")["sow"]
    assert s.notna().all()
    assert s[t0 + pd.Timedelta(days=5)] == 0
    assert s[t0 + pd.Timedelta(days=10)] == 1
    assert s[t0 + pd.Timedelta(days=20)] == 2
    assert s[t0 + pd.Timedelta(days=30)] == 3


# ── dead fuel moisture ────────────────────────────────────────────────────────

def test_fuel_level_correction_table():
    t, r = fuel_level_tr([70, 70, 70, 70, 70, 70], [40, 40, 40, 40, 40, 40], [0, 1, 2, 3, 6, np.nan])
    assert np.allclose(t, [95, 89, 82, 75, 75, 75])
    assert np.allclose(r, [30, 33.2, 36.8, 40, 40, 40])


def test_dead_fm_1_10_forms():
    h = make_hourly()
    d = daily_observations(h, hour=13)
    temp = d["temp_f"].to_numpy(float)
    rh = d["rh_pct"].to_numpy(float)
    # no SOW: paper's no-sticks forms on air T/RH equal the legacy nfdrs functions
    fm1, fm10 = dead_fm_1_10(temp, rh)
    assert (fm1 > 0).all() and np.allclose(fm10, fm1 * 1.28 / 1.03)
    assert np.allclose(fm1, calc_1hr_fm(temp, rh)) and np.allclose(fm10, calc_10hr_fm_instantaneous(temp, rh))
    # clear-sky fuel-level correction dries the fine fuels
    f1s, f10s = dead_fm_1_10(temp, rh, sow=np.zeros(len(d)))
    assert (f1s < fm1).all()
    assert np.allclose(f1s, 1.03 * calc_emc(temp + 25, rh * 0.75))
    # rain at observation -> 35; weighted sticks (4*MC1 + MC100)/5
    f1w, f10w = dead_fm_1_10([70.0, 70.0], [30.0, 30.0], sow=[6, 2], mc100=[10.0, 10.0])
    assert f1w[0] == 35.0 and f10w[0] == 35.0
    assert abs(f10w[1] - (4 * f1w[1] + 10.0) / 5) < 1e-9
    # snow flag alone also triggers the 35 rule
    f1n, f10n = dead_fm_1_10([70.0, 70.0], [30.0, 30.0], sow=[0, 0], snow=[True, False])
    assert f1n[0] == 35.0 and f10n[0] == 35.0 and f1n[1] < 10


def test_nfdrs78_100_1000_boundaries():
    h = make_hourly()
    d = daily_observations(h, hour=13)
    d = nfdrs78_100_1000(d, lat_deg=40.5)
    assert d["daylight_hr"].between(14.5, 15.3).all()
    # constant forcing except the rain day: fm100 converges toward emcbar before day 20
    pre = d[d["date"] < "2010-06-21"]
    assert abs(pre["fm100"].iloc[-1] - pre["emcbar"].iloc[-1]) < 0.5
    # 1000-hr: seven-day-lag update moves ~0.307 of the gap per week, i.e. slowly
    assert abs(pre["fm1000"].iloc[-1] - pre["emcbar"].iloc[-1]) > abs(pre["fm100"].iloc[-1] - pre["emcbar"].iloc[-1])
    # rain raises both boundaries on day 21 and fm1000 lags fm100
    i = d.index[d["date"] == "2010-06-21"][0]
    assert d["fm100"].iloc[i] > d["fm100"].iloc[i - 1]
    assert abs(d["fm1000"].iloc[i] - d["fm1000"].iloc[i - 1]) < abs(d["fm100"].iloc[i] - d["fm100"].iloc[i - 1])
    assert d["fm1000"].iloc[-1] > 0
    # snow rule: humidity extremes forced to 100 -> wetter boundary
    ds = d.copy()
    ds["snow"] = True
    ds = nfdrs78_100_1000(ds, lat_deg=40.5)
    assert (ds["emcbar"] > d["emcbar"]).all()
    # initial values from the climate class; explicit daylight accepted
    d3 = nfdrs78_100_1000(d.iloc[:1], daylight_hr=12.0, climate_class=3)
    assert d3["daylight_hr"].iloc[0] == 12.0
    y100 = 5 + 5 * 3
    assert d3["fm100"].iloc[0] == pytest.approx(y100 + (d3["emcbar"].iloc[0] - y100) * nfdrs78.K100)
    with pytest.raises(ValueError):
        nfdrs78_100_1000(d)


def test_seven_day_lag_1000hr():
    """The 1000-hr update uses the MC1000 of the SEVENTH previous day (PM1000, p. 5), not yesterday's."""
    n = 30
    daily = pd.DataFrame({
        "date": pd.date_range("2010-06-01", periods=n),
        "temp_f": 70.0, "rh_pct": 30.0, "tmax_f": 70.0, "tmin_f": 70.0,
        "rhmax_pct": 30.0, "rhmin_pct": 30.0, "precip_dur24_hr": 0.0,
    })
    daily.loc[10:, ["rh_pct", "rhmax_pct", "rhmin_pct"]] = 95.0
    bt_dry = float(calc_emc(70.0, 30.0))
    bt_wet = float(calc_emc(70.0, 95.0))
    out = nfdrs78_100_1000(daily, daylight_hr=12.0, fm1000_init=bt_dry)   # start in equilibrium
    mc = out["fm1000"].to_numpy()
    assert np.allclose(mc[:10], bt_dry)
    delta = bt_wet - bt_dry
    # day k of the wet spell (k = 1..7): PM1000 is still the dry equilibrium and BDYBAR holds k wet days
    for k in range(1, 8):
        assert mc[9 + k] == pytest.approx(bt_dry + nfdrs78.K1000 * delta * k / 7)
    # a one-day lag would have moved the full K1000 share on the first wet day
    assert mc[10] - mc[9] == pytest.approx(nfdrs78.K1000 * delta / 7)


# ── wind table ────────────────────────────────────────────────────────────────

def test_wind_table_ffp():
    h = pd.DataFrame({"wind_speed_mph": [0, 3, 5, 9, 12, 20], "wind_dir_deg": [10, 20, 350, 100, 200, 270],
                      "gust_mph": [0, 6, 10, 15, 25, 40], "gust_dir_deg": [10, 15, 355, 95, 205, 265]})
    t = wind_table_ffp(h, max_bin=50)
    u = 100 / 12
    assert abs(t.values.sum() - 100 * 10 / 12) < 1e-9, "two calms dropped, kept in the denominator"

    def eq(a, b):
        return abs(a - b) < 1e-9

    # half-open bins labelled by the upper edge; sectors centred on 45..360 (360 = north)
    assert eq(t.loc[5, 360], u)            # 3 mph @ 20 deg
    assert eq(t.loc[10, 360], 2 * u)       # 5 mph @ 350 and 6 mph gust @ 15
    assert eq(t.loc[15, 360], u)           # 10 mph gust @ 355 -> bin 15
    assert eq(t.loc[10, 90], u) and eq(t.loc[20, 90], u)     # 9 @ 100, 15 gust @ 95
    assert eq(t.loc[15, 180], u) and eq(t.loc[30, 225], u)   # 12 @ 200 -> 180; 25 gust @ 205 -> 225
    assert eq(t.loc[25, 270], u) and eq(t.loc[45, 270], u)   # 20 @ 270, 40 gust @ 265
    assert list(t.columns) == [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 360.0]
    t2 = wind_table_ffp(h, max_bin=50, include_gusts=False)
    assert abs(t2.values.sum() - 100 * 5 / 6) < 1e-9


# ── ERC ───────────────────────────────────────────────────────────────────────

def test_erc_g():
    fm = FUEL_MODELS["G"]
    assert (fm.w1, fm.w10, fm.w100, fm.w1000, fm.wwood, fm.wherb, fm.depth, fm.mxd) == (2.5, 2.0, 5.0, 12.0, 0.5, 0.5, 1.0, 25)
    w1p, wherbp = herb_transfer([0, 30, 75, 120, 200], fm)
    exp = 2.5 + 0.5 * np.clip(1.33 - 0.0111 * np.array([0, 30, 75, 120, 200]), 0, 1)
    assert np.allclose(w1p, exp) and np.allclose(w1p + wherbp, 3.0)
    # drier -> higher ERC; fully saturated dead fuels -> 0
    e = erc([2, 5, 10, 25], [3, 7, 12, 25], [6, 10, 15, 25], [9, 14, 20, 25], [30, 60, 120, 200], [60, 90, 120, 150], "G")
    assert np.all(np.diff(e) < 0) and e[-1] == 0 and 60 < e[0] < 100, e
    # a typical Front Range p97 day sits near FFP5's pooled p97 of ~71 (QC_LOG 2026-12-01)
    e97 = erc(2.0, 3.2, 6.0, 9.1, 30, 60, "G")
    assert 62 < e97 < 80, e97
    assert erc(2.0, 3.2, 6.0, 9.1, 30, 60, "G", round_=True) == np.rint(e97)
    assert erc(2.0, 3.2, 6.0, 9.1, 30, 60, "G", wet=[True]) == 0
    e, parts = erc(2.0, 3.2, 6.0, 9.1, 30, 60, "G", return_parts=True)
    assert parts["mxl"] >= fm.mxd and parts["tau"] > 0


def test_erc_other_models_run():
    for code in ("H", "C", "T"):
        e = erc(3.0, 4.0, 7.0, 10.0, 60, 90, code)
        assert np.isfinite(e) and e > 0, code
    with pytest.raises(KeyError):
        erc(3.0, 4.0, 7.0, 10.0, 60, 90, "Z")


# ── live fuel ─────────────────────────────────────────────────────────────────

def _live_frame():
    days = pd.date_range("2011-01-01", "2012-12-31", freq="D")
    doy = days.dayofyear.to_numpy()
    mc1 = 9 + 6 * np.cos((doy - 15) / 365 * 2 * np.pi)                     # dry summer, never below 3
    mc1000 = 16 + 6 * np.cos((doy - 100) / 365 * 2 * np.pi)                 # wet spring, drier autumn
    return pd.DataFrame({"date": days, "mc1": mc1, "mc1000": mc1000,
                         "tmax_f": 50 + 30 * np.sin((doy - 100) / 365 * 2 * np.pi),
                         "tmin_f": 25 + 30 * np.sin((doy - 100) / 365 * 2 * np.pi)})


def test_livefuel():
    d = _live_frame()
    o = live_fuel_moisture(d, climate_class=2, annual=False, greenup=(6, 7), brush_dormant=(9, 15))
    y = o[o.date.dt.year == 2012]
    pre = y[y.date < "2012-06-07"]
    assert np.allclose(pre.mcherb, pre.mc1) and (pre.mcwood == PREGRN[2]).all()
    g = y[(y.date >= "2012-06-07") & (y.date < "2012-06-20")]
    assert (g.herb_stage == "greenup").all()
    # 13 ramp days + switch, as FFP5 (7 x climate class 2 = 14 greenup days)
    assert y.loc[y.date == "2012-06-19", "herb_stage"].iloc[0] == "greenup"
    assert y.loc[y.date == "2012-06-20", "herb_stage"].iloc[0] in ("green", "transition")
    # greenup starts from the day's MC1, not a 30 % floor
    first = y[y.date == "2012-06-07"].iloc[0]
    assert abs(first.mcherb - first.mc1) < (abs(-100 + 14 * first.x1000 - first.mc1) / 14) + 1e-9
    # brush dormancy: woody back to PREGRN on the date, herbs frozen from the next day
    assert y.loc[y.date == "2012-09-15", "mcwood"].iloc[0] == PREGRN[2]
    assert y.loc[y.date == "2012-09-14", "mcwood"].iloc[0] > PREGRN[2]
    assert y.loc[y.date == "2012-09-15", "herb_stage"].iloc[0] != "frozen"
    post = y[y.date >= "2012-09-16"]
    assert (post.herb_stage == "frozen").all() and np.allclose(post.mcherb, post.mc1)
    assert o.mcwood.between(PREGRN[2], 200).all() and o.mcherb.between(0, 250).all()
    # annual: herb cannot rise during transition
    oa = live_fuel_moisture(d, climate_class=2, annual=True, greenup=(6, 7), brush_dormant=(9, 15))
    t = oa[(oa.date.dt.year == 2012) & (oa.herb_stage == "transition")]
    assert (t.mcherb.diff().dropna() <= 1e-9).all()


def test_livefuel_freeze_doy_gate():
    """August frosts do not end greenup while the Freeze DOY is 12/31; they do once it is 8/1."""
    d = _live_frame()
    d.loc[(d.date >= "2012-08-10") & (d.date <= "2012-08-12"), "tmin_f"] = 20.0
    o = live_fuel_moisture(d, greenup=(6, 7), brush_dormant=None, freeze_after=(12, 31))
    assert o.loc[o.date == "2012-08-20", "herb_stage"].iloc[0] != "frozen"
    o2 = live_fuel_moisture(d, greenup=(6, 7), brush_dormant=None, freeze_after=(8, 1))
    assert o2.loc[o2.date == "2012-08-20", "herb_stage"].iloc[0] == "frozen"
    assert o2.loc[o2.date == "2012-08-20", "mcwood"].iloc[0] == PREGRN[2]


# ── chain ─────────────────────────────────────────────────────────────────────

def test_nfdrs78_daily_chain():
    h = make_hourly(days=60, start="2010-05-20")
    d = daily_observations(h, hour=13)
    out = nfdrs78_daily(d, lat_deg=40.5, climate_class=2, live_kwargs={"greenup": (6, 7)})
    for c in ("mc1", "mc10", "fm100", "fm1000", "mcherb", "mcwood", "herb_stage", "erc"):
        assert c in out and out[c].notna().all(), c
    # weighted sticks: MC10 between MC1 and MC100
    lo = np.minimum(out["mc1"], out["fm100"])
    hi = np.maximum(out["mc1"], out["fm100"])
    assert ((out["mc10"] >= lo - 1e-9) & (out["mc10"] <= hi + 1e-9)).all()
    assert (out["erc"] > 0).all() and (out["erc"] < 120).all()
    out2 = nfdrs78_daily(d, lat_deg=40.5, weighted_sticks=False)
    assert not np.allclose(out2["mc10"], out["mc10"])


def test_daily_observations_keeps_hourly_sow_named_sow():
    """sow_col="sow" must reach the daily frame (it was blanked before the sow_col read)."""
    import pandas as pd
    from fb_tools.weather.nfdrs78 import daily_observations
    idx = pd.date_range("2020-07-01", periods=48, freq="h")
    h = pd.DataFrame({"datetime_lst": idx, "temp_f": 70.0, "rh_pct": 30.0, "precip_in": 0.0, "sow": 2})
    d = daily_observations(h, hour=13, sow_col="sow")
    assert (d["sow"] == 2).all()
