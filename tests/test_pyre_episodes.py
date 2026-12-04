"""Episodes, weather units, seeds, CRN contract, and outputs — no engine required."""

import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from fb_tools.models import pyre
from fb_tools.spread import episodes as ep
from fb_tools.spread import pyre_outputs as po


# ── select_episodes ──────────────────────────────────────────────────────────

@pytest.fixture
def erc_cache(tmp_path):
    rng = np.random.default_rng(1)
    years = list(range(2011, 2021))
    erc = rng.uniform(20, 60, size=(len(years), 214))
    erc[:, 100:140] += 40                     # a hot mid-season block every year
    (tmp_path / "pyrome_9_gridmet.json").write_text(json.dumps(
        {"pyrome_id": "9", "years": years, "HistoricERCValues": erc.tolist()}))
    return tmp_path, erc


def test_episodes_meet_threshold_and_do_not_overlap(erc_cache):
    cache, erc = erc_cache
    df = ep.select_episodes(9, cache, severity="p90", n=5, duration_days=21, seed=3)
    assert len(df) == 5
    assert (df.erc_day1 >= np.percentile(erc, 90)).all()
    assert (df.end_date - df.start_date).dt.days.eq(20).all()
    assert (df.season_day + 20 <= 214).all()
    for y, sub in df.groupby("year"):
        d = np.sort(sub.season_day.values)
        assert (np.diff(d) >= 21).all()


def test_year_filter_and_too_few_raise(erc_cache):
    cache, _ = erc_cache
    df = ep.select_episodes(9, cache, severity="p90", n=2, years=[2015, 2016], seed=0)
    assert set(df.year) <= {2015, 2016}
    with pytest.raises(ValueError, match="non-overlapping"):
        ep.select_episodes(9, cache, severity="p90", n=50, seed=0)


def test_rtma_coverage_filter_skips_gappy_windows(erc_cache):
    cache, _ = erc_cache
    yrs = [2014, 2015]
    full = pd.DataFrame({"datetime_utc": pd.concat(
        [pd.Series(pd.date_range(f"{y}-04-01", f"{y}-10-31 23:00", freq="h")) for y in yrs])})
    df = ep.select_episodes(9, cache, severity="p90", n=2, years=yrs, rtma_df=full, seed=0)
    # punch a 2-day hole into each chosen window; neither may be chosen again
    holes = pd.concat([pd.Series(pd.date_range(r.start_date + pd.Timedelta(days=5), periods=48, freq="h"))
                       for r in df.itertuples()])
    gappy = full[~full.datetime_utc.isin(holes)]
    df2 = ep.select_episodes(9, cache, severity="p90", n=2, years=yrs, rtma_df=gappy, seed=0)
    assert all(ep._longest_gap_h(gappy, r.start_date, 22) <= 3 for r in df2.itertuples())
    assert not set(df2.start_date) & set(df.start_date)


# ── episode_hourly_frame ─────────────────────────────────────────────────────

@pytest.fixture
def rtma_df():
    idx = pd.date_range("2018-07-01", periods=10 * 24, freq="h")
    return pd.DataFrame({
        "datetime_utc": idx, "tmp_f": 86.0, "FM1": 4.0, "FM10": 5.5, "FM100": 8.0,
        "u_ms": -5.0, "v_ms": 0.0, "ws_ms": 5.0,
    })


def test_frame_units_match_engine(rtma_df):
    row = {"episode_id": "ep_000", "start_date": "2018-07-02", "end_date": "2018-07-04"}
    f = ep.episode_hourly_frame(row, rtma_df, ignition_hour_local=12, utc_offset_h=-6)
    assert len(f) == 72
    assert f.datetime_utc.iloc[0] == pd.Timestamp("2018-07-02 18:00")   # noon MDT
    assert f.tmp_c.iloc[0] == pytest.approx(30.0)                        # °F -> °C
    assert f.ws_kmh.iloc[0] == pytest.approx(18.0)                       # m/s -> km/h
    assert f.wd_from_deg.iloc[0] == pytest.approx(90.0)                  # u<0 blows west: FROM east
    assert f.fm1.iloc[0] == pytest.approx(0.04)                          # % -> fraction
    assert f.fm_herb.iloc[0] == pytest.approx(0.52) and f.fm_woody.iloc[0] == pytest.approx(0.72)
    assert f.attrs["wind_source"] == "rtma"
    arrs = ep.weather_arrays(f)
    assert set(arrs) == set(ep.WEATHER_CUBES) and all(a.dtype == np.float32 for a in arrs.values())


def test_missing_wind_and_gap_raise(rtma_df):
    row = {"start_date": "2018-07-02", "end_date": "2018-07-03"}
    with pytest.raises(ValueError, match="lacks"):
        ep.episode_hourly_frame(row, rtma_df.drop(columns=["u_ms"]))
    gappy = rtma_df.drop(rtma_df.index[50:60])      # inside the window
    with pytest.raises(ValueError, match="gap"):
        ep.episode_hourly_frame(row, gappy)


def test_weather_from_scenario_units():
    sc = {"WIND_SPEED": 23.1, "FM_1hr": 4.0, "FM_10hr": 5.5, "FM_100hr": 6.6, "FM_herb": 59.3, "FM_woody": 78.7}
    w = ep.weather_from_scenario(sc, wind_from_deg=292.5, tmp_c=30.0, n_hours=3)
    assert set(w) == set(ep.WEATHER_CUBES) and all(v.shape == (3,) and v.dtype == np.float32 for v in w.values())
    assert w["wind_speed_10m"][0] == pytest.approx(23.1 * 1.609344, rel=1e-5)
    assert w["fuel_moisture_dead_1hr"][0] == pytest.approx(0.04) and w["upwind_direction"][0] == 292.5


# ── seeds and the CRN contract ───────────────────────────────────────────────

def test_pad_bands_gives_one_spare_hour():
    """The engine reads band ``stop_time // 60`` on its last step: that must be a real band."""
    w = {"temperature": np.arange(10, dtype="float32"), "wind_speed_10m": np.ones((10, 2, 3), "float32")}
    out = pyre.pad_bands(w, duration_h=8)
    assert out["temperature"].shape == (9,) and out["wind_speed_10m"].shape == (9, 2, 3)   # ceil(8) + 1
    assert out["temperature"].tolist() == list(range(9))                                    # trimmed, not repeated
    exact = pyre.pad_bands({"temperature": np.arange(5, dtype="float32")}, duration_h=4.5)
    assert exact["temperature"].tolist() == [0, 1, 2, 3, 4, 4]                              # ceil(4.5) + 1, only the spare repeated
    const = pyre.pad_bands({"temperature": np.full(1, 30, "float32")}, duration_h=4.5)
    assert const["temperature"].tolist() == [30] * 6                                        # one band = constant weather
    with pytest.raises(ValueError, match="3 hourly bands"):                                 # never the last hour stretched over a run
        pyre.pad_bands({"temperature": np.arange(3, dtype="float32")}, duration_h=4.5)
    assert all(a.dtype == np.float32 for a in out.values())


def test_seed_is_arm_independent_and_key_sensitive():
    s = pyre.seed_for(617327, "ign_000", "ep_000", "central")
    assert s == pyre.seed_for(617327, "ign_000", "ep_000", "central")
    assert s != pyre.seed_for(617327, "ign_000", "ep_001", "central")
    assert s != pyre.seed_for(617328, "ign_000", "ep_000", "central")
    assert 0 <= s < 2 ** 31


def test_build_runs_pairs_arms_and_contract_catches_a_broken_seed(tmp_path):
    runs = pyre.build_runs({"a": "la", "b": "lb"}, {"i0": "i0.shp", "i1": "i1.shp"},
                           {"e0": "e0.csv"}, {"c": {"spot_config": None, "crown_gate": 0.0}},
                           base_seed=1, out_root=tmp_path)
    assert len(runs) == 4
    assert runs.groupby(["ignition_id", "episode_id"]).seed.nunique().eq(1).all()
    runs.loc[0, "seed"] += 1
    with pytest.raises(AssertionError, match="CRN"):
        pyre.assert_crn_contract(runs, n_arms=2)


# ── outputs ──────────────────────────────────────────────────────────────────

def test_firebrand_production_matches_engine_formula():
    fb = po.firebrand_production([1000.0, 500.0, 0.0], [10.0, 0.0, 5.0], 900.0,
                                 firebrands_per_unit_heat=1e-6)
    assert fb[0] == pytest.approx(1e-6 * 60 * 1000 / 10 * 900)
    assert fb[1] == 0.0 and fb[2] == 0.0
    sloped = po.firebrand_production([1000.0], [10.0], 900.0, slope=[1.0], firebrands_per_unit_heat=1e-6)
    assert sloped[0] == pytest.approx(fb[0] * np.sqrt(2))


def _write_run(run_dir, toa, meta):
    run_dir.mkdir(parents=True)
    prof = dict(driver="GTiff", height=toa.shape[0], width=toa.shape[1], count=1, dtype="float32",
                transform=from_origin(0, 100, 10, 10), crs="EPSG:32613", nodata=np.nan)
    layers = {"time_of_arrival": toa, "fire_type": np.where(np.isfinite(toa), 1.0, np.nan),
              "fireline_intensity": np.where(np.isfinite(toa), 100.0, np.nan),
              "flame_length": np.where(np.isfinite(toa), 2.0, np.nan),
              "spread_rate": np.where(np.isfinite(toa), 5.0, np.nan),
              "spread_direction": np.where(np.isfinite(toa), 90.0, np.nan)}
    for k, a in layers.items():
        with rasterio.open(run_dir / f"{k}.tif", "w", **prof) as dst:
            dst.write(a.astype("float32"), 1)
    (run_dir / "layers").mkdir()                                    # the slope the run burned on: 0.75 rise/run
    with rasterio.open(run_dir / "layers" / "slope.tif", "w", **prof) as dst:
        dst.write(np.full(toa.shape, 0.75, dtype="float32"), 1)
    (run_dir / "manifest.json").write_text(json.dumps({"layers_dir": str(run_dir / "layers"), **meta, "seed": 7,
                                                       "spot_config": None, "duration_h": 48.0}))


def test_aggregate_and_paired_deltas(tmp_path):
    toa_a = np.full((4, 4), np.nan, dtype="float32")
    toa_a[:2, :] = 1440.0                     # day 1
    toa_b = toa_a.copy()
    toa_b[:1, :] = 2880.0                     # treated: half the burn arrives day 2
    key = {"condition_id": "c", "ignition_id": "i", "episode_id": "e"}
    _write_run(tmp_path / "a", toa_a, {**key, "arm": "a"})
    _write_run(tmp_path / "b", toa_b, {**key, "arm": "b"})

    with pytest.raises(ValueError, match="one arm"):                # arms are never pooled silently
        po.aggregate_realizations([tmp_path / "a", tmp_path / "b"], tmp_path / "agg", verbose=False)
    with pytest.raises(ValueError, match="no run in arm"):
        po.aggregate_realizations([tmp_path / "a", tmp_path / "b"], tmp_path / "agg", arm="z", verbose=False)
    one = po.aggregate_realizations([tmp_path / "a", tmp_path / "b"], tmp_path / "agg_b", arm="b",
                                    firebrands=False, verbose=False)
    assert rasterio.open(one["n_burned"]).read(1).max() == 1        # arm= keeps b only
    assert rasterio.open(one["AvgTime"]).read(1)[0, 0] == pytest.approx(2.0)

    _write_run(tmp_path / "a2", toa_b, {**key, "arm": "a"})         # same arm, second realization
    paths = po.aggregate_realizations([tmp_path / "a", tmp_path / "a2"], tmp_path / "agg",
                                      day_marks=(1, 2, 21), verbose=False)
    rd = lambda k: rasterio.open(paths[k]).read(1)                  # noqa: E731
    bp, at = rd("BurnProb"), rd("AvgTime")
    assert bp[0, 0] == 1.0 and bp[3, 0] == 0.0
    assert at[0, 0] == pytest.approx(1.5) and np.isnan(at[3, 0])   # days, NaN outside
    # arrival probability: row 0 reached on day 1 in a, day 2 in b; row 1 day 1 in both
    assert rd("ArrivalProb_d1")[0, 0] == 0.5 and rd("ArrivalProb_d1")[1, 0] == 1.0
    assert rd("ArrivalProb_d2")[0, 0] == 1.0 and rd("ArrivalProb_d2")[3, 0] == 0.0
    assert "ArrivalProb_d21" not in paths                           # past the 2-day runs
    # expected firebrands: 5e-11 * 60 * I / R * cell area, averaged over realizations;
    # the area is on the slope the run burned on: sqrt(1 + 0.75^2) = 1.25
    fb, flat_fb = rd("Firebrands"), 5e-11 * 60 * 100.0 / 5.0 * 100.0
    assert fb[0, 0] == pytest.approx(1.25 * flat_fb, rel=1e-5) and fb[3, 0] == 0.0
    assert rasterio.open(paths["Firebrands"]).tags()["FIREBRAND_AREA"] == "slope"
    flat = po.aggregate_realizations([tmp_path / "a", tmp_path / "a2"], tmp_path / "flat", slope=None, verbose=False)
    with rasterio.open(flat["Firebrands"]) as src:
        assert src.read(1)[0, 0] == pytest.approx(flat_fb, rel=1e-5) and src.tags()["FIREBRAND_AREA"] == "planimetric"
    (tmp_path / "a2" / "layers" / "slope.tif").unlink()             # a run whose layers are not on this machine
    with pytest.raises(FileNotFoundError, match="slope=None"):
        po.aggregate_realizations([tmp_path / "a", tmp_path / "a2"], tmp_path / "gone", verbose=False)
    assert set(paths) == {"BurnProb", "AvgFlameLength", "AvgTime", "n_burned", "ArrivalProb_d1",
                          "ArrivalProb_d2", "Firebrands"}                  # no footprint in these manifests

    res = pd.DataFrame({"out_dir": [tmp_path / "a", tmp_path / "b"], "status": ["ok", "ok"]})
    summ = po.summarize_runs(res, day_marks=(1, 2, 21))
    assert "area_d2_ha" in summ and "area_d21_ha" not in summ       # past the 2-day runs
    assert summ.area_d1_ha.tolist() == pytest.approx([0.08, 0.04])
    d = po.paired_deltas(summ, baseline="a", treated="b")
    assert len(d) == 1 and d.d_area_d1_ha.iloc[0] == pytest.approx(-0.04)
    assert d.d_max_toa_h.iloc[0] == pytest.approx(24.0)


def test_aggregate_counts_ignition_footprints(tmp_path):
    """The footprint has no arrival time: it is out of BurnProb and counted in n_ignited."""
    toa = np.full((4, 4), np.nan, dtype="float32")
    toa[0, :] = 60.0
    foot = {"ignition_window": [1, 1, 2, 2], "ignition_mask": ["10", "11"]}
    _write_run(tmp_path / "a", toa, {"arm": "a", "ignition_id": "i", **foot})
    _write_run(tmp_path / "b", toa, {"arm": "a", "ignition_id": "j"})         # an older run, no mask
    assert po.ignition_cells(foot, (4, 4)).nonzero()[0].tolist() == [1, 2, 2]
    paths = po.aggregate_realizations([tmp_path / "a", tmp_path / "b"], tmp_path / "agg", firebrands=False,
                                      verbose=False)
    n_ign = rasterio.open(paths["n_ignited"]).read(1)
    assert n_ign.sum() == 3 and n_ign[1, 1] == 1 and n_ign[1, 2] == 0
    assert rasterio.open(paths["BurnProb"]).read(1)[1, 1] == 0.0
    only_old = po.aggregate_realizations([tmp_path / "b"], tmp_path / "old", firebrands=False, verbose=False)
    assert "n_ignited" not in only_old


def test_summaries_are_not_rounded_before_differencing(tmp_path):
    """A 3-minute paired delay survives: summaries used to round arrival to 0.1 h."""
    key = {"condition_id": "c", "ignition_id": "i", "episode_id": "e"}
    for arm, t in (("a", 61.0), ("b", 64.0)):
        _write_run(tmp_path / arm, np.full((4, 4), t, dtype="float32"), {**key, "arm": arm})
    res = pd.DataFrame({"out_dir": [tmp_path / "a", tmp_path / "b"], "status": ["ok", "ok"]})
    summ = po.summarize_runs(res, zones={"z": np.ones((4, 4), bool)}, day_marks=(1,))
    d = po.paired_deltas(summ, baseline="a", treated="b")
    assert d.d_z_arrival_h.iloc[0] == pytest.approx(0.05, abs=1e-5)
    assert d.d_max_toa_h.iloc[0] == pytest.approx(0.05, abs=1e-5)


def test_aggregate_paired_deltas(tmp_path):
    """Pair by pair, treated minus baseline: prevented and induced shares, and delay where both burned."""
    nan = np.nan
    base = {"i": [60.0, 60.0, nan, nan], "j": [60.0, 60.0, nan, nan]}        # row 0 of a 1x4 grid, minutes
    trt = {"i": [180.0, nan, 60.0, nan], "j": [60.0, 60.0, nan, nan]}        # i: delayed, prevented, induced; j: no change
    dirs = []
    for arm, runs in (("base", base), ("trt", trt)):
        for ign, row in runs.items():
            d = tmp_path / f"{arm}_{ign}"
            _write_run(d, np.array([row], dtype="float32"), {"arm": arm, "condition_id": "c", "ignition_id": ign,
                                                             "episode_id": "e"})
            dirs.append(d)
    _write_run(tmp_path / "lone", np.array([base["i"]], dtype="float32"),
               {"arm": "base", "condition_id": "c", "ignition_id": "k", "episode_id": "e"})   # no treated partner
    paths = po.aggregate_paired_deltas(dirs + [tmp_path / "lone"], tmp_path / "d", baseline="base", treated="trt",
                                       verbose=False)
    rd = lambda k: rasterio.open(paths[k]).read(1)[0]                        # noqa: E731
    assert rd("PreventedProb").tolist() == [0.0, 0.5, 0.0, 0.0]
    assert rd("InducedProb").tolist() == [0.0, 0.0, 0.5, 0.0]
    assert rd("DeltaBurnProb").tolist() == [0.0, -0.5, 0.5, 0.0]
    dt = rd("DeltaArrival")
    assert dt[0] == pytest.approx(1.0) and dt[1] == 0.0 and np.isnan(dt[2:]).all()   # hours; (2 h + 0 h) / 2 pairs
    assert rd("n_both").tolist() == [2, 1, 0, 0]
    tags = rasterio.open(paths["DeltaBurnProb"]).tags()
    assert tags["DELTA_SIGN"] == "treated_minus_baseline" and tags["n_pairs"] == "2"
    w = po.aggregate_paired_deltas(dirs, tmp_path / "w", baseline="base", treated="trt", weights={"i": 3, "j": 1},
                                   verbose=False)
    assert rasterio.open(w["DeltaBurnProb"]).read(1)[0].tolist() == [0.0, -0.75, 0.75, 0.0]
    with pytest.raises(ValueError, match="no run pairs"):
        po.aggregate_paired_deltas(dirs, tmp_path / "x", baseline="base", treated="nope", verbose=False)


def test_paired_deltas_reached_outcome():
    """A zone only one arm reaches is counted, not dropped as a NaN delay."""
    arr = {"a": [5.0, 5.0, np.nan, np.nan], "b": [7.0, np.nan, 3.0, np.nan]}
    summ = pd.concat([pd.DataFrame({"arm": arm, "condition_id": "c", "ignition_id": list("wxyz"),
                                    "episode_id": "e", "seed": 1, "z1_arrival_h": v})
                      for arm, v in arr.items()], ignore_index=True)
    d = po.paired_deltas(summ, baseline="a", treated="b").set_index("ignition_id")
    assert d.d_z1_reached.to_dict() == {"w": "both", "x": "prevented", "y": "induced", "z": "neither"}
    assert d.d_z1_arrival_h["w"] == pytest.approx(2.0) and d.d_z1_arrival_h.drop("w").isna().all()


# ── load_rtma_hourly: yearly and per-month export spellings ─────────────────

def test_load_rtma_hourly_accepts_yearly_and_monthly_files(tmp_path):
    def rows(start, n, pid=9):
        idx = pd.date_range(start, periods=n, freq="h")
        return pd.DataFrame({"pyrome_id": pid, "datetime_utc": idx.strftime("%Y-%m-%d %H:%M:%S"),
                             "tmp_f": 80.0, "rh_pct": 20.0, "emc_pct": 5.0, "vpd_pa": 2000.0,
                             "pcp_mm_hr": 0.0})
    emc, wind = tmp_path / "emc", tmp_path / "wind"
    emc.mkdir(); wind.mkdir()
    rows("2018-07-01", 48).to_csv(emc / "rtma_hourly_X_pyromes_2018_07.csv", index=False)
    rows("2018-08-01", 48).to_csv(emc / "rtma_hourly_X_pyromes_2018_08.csv", index=False)
    rows("2019-07-01", 48).to_csv(emc / "rtma_hourly_X_pyromes_2019.csv", index=False)
    rows("2018-07-01", 48, pid=8).to_csv(emc / "rtma_hourly_X_pyromes_2018_09.csv", index=False)
    for name, start in [("rtma_wind_X_pyromes_2018_07.csv", "2018-07-01"),
                        ("rtma_wind_X_pyromes_2018_08.csv", "2018-08-01"),
                        ("rtma_wind_X_pyromes_2019.csv", "2019-07-01")]:
        r = rows(start, 48)[["pyrome_id", "datetime_utc"]].assign(u_ms=-3.0, v_ms=0.0, ws_ms=4.0)
        r.to_csv(wind / name, index=False)
    # a header-only month (a failed GEE task) must not poison the dtypes of the concat
    (wind / "rtma_wind_X_pyromes_2018_09.csv").write_text("pyrome_id,datetime_utc,u_ms,v_ms,ws_ms\n")

    df = ep.load_rtma_hourly(emc, 9, [2018, 2019], wind_dir=wind)
    assert all(df[c].dtype.kind == "f" for c in ("u_ms", "v_ms", "ws_ms", "FM1"))
    assert len(df) == 144 and df["datetime_utc"].is_monotonic_increasing
    assert {"FM1", "FM10", "FM100", "u_ms", "v_ms", "ws_ms"} <= set(df.columns)
    assert df["ws_ms"].notna().all() and (df["pyrome_id"].astype(int) == 9).all()

    with pytest.raises(FileNotFoundError):
        ep.load_rtma_hourly(emc, 9, [2017])
    with pytest.raises(FileNotFoundError):
        ep.load_rtma_hourly(emc, 9, [2018], wind_dir=tmp_path)


def test_rank_top_by_erc_and_explicit_dates(erc_cache):
    cache, erc = erc_cache
    top = ep.select_episodes(9, cache, severity="p90", n=3, duration_days=7, rank="erc_day1", seed=0)
    rnd = ep.select_episodes(9, cache, severity="p90", n=3, duration_days=7, rank="random", seed=0)
    assert top.erc_day1.min() >= rnd.erc_day1.max() - 1e-9 or top.erc_day1.sum() >= rnd.erc_day1.sum()
    assert top.erc_day1.iloc[0] <= np.nanmax(erc) and (top.erc_pct >= 90).all()
    # explicit dates: a named event is kept without a severity filter, and its ERC percentile is reported
    named = ep.select_episodes(9, cache, severity=None, n=None, duration_days=7, dates=["2015-07-20", "2015-07-22", "2030-01-01"])
    assert len(named) == 1 and named.source.iloc[0] == "dates" and 0 <= named.erc_pct.iloc[0] <= 100   # overlap + out-of-range dropped
    assert named.start_date.iloc[0] == pd.Timestamp("2015-07-20")
    # a window must end inside the season: Oct 25 + 7 days is the last start, Oct 26 runs past Oct 31
    late = ep.select_episodes(9, cache, severity=None, n=None, duration_days=7, dates=["2015-10-25", "2015-10-26"])
    assert late.start_date.tolist() == [pd.Timestamp("2015-10-25")] and late.end_date.iloc[0] <= pd.Timestamp("2015-10-31")
    with pytest.raises(ValueError, match="No candidate"):
        ep.select_episodes(9, cache, severity=None, n=None, duration_days=7, dates=["2015-10-26"])
    with pytest.raises(ValueError, match="rank must be"):
        ep.select_episodes(9, cache, rank="hottest")


def test_dates_from_fod_groups_by_day():
    import geopandas as gpd
    f = gpd.GeoDataFrame({"DISCOVERY_DATE": ["07/06/2005", "07/06/2005", "06/22/2005", "05/01/2006"],
                          "FIRE_SIZE_CLASS": ["G", "D", "E", "C"], "FIRE_SIZE": [11357.0, 150.0, 1182.0, 20.0],
                          "FIRE_NAME": ["MASON", "SMALL", "RIO", "TINY"]}, geometry=gpd.points_from_xy([0, 0, 0, 0], [0, 0, 0, 0]))
    pool = ep.dates_from_fod(f, min_class="D")
    assert len(pool) == 2 and pool.fire_name.tolist() == ["RIO", "MASON"] and pool.n_fires.tolist() == [1, 2]


def test_dates_from_fod_uses_year_and_day_of_year_not_the_text_date():
    # FPA_FOD_20260615 values: the text field is a day early for both; the day-of-year is right
    import warnings
    import geopandas as gpd
    f = gpd.GeoDataFrame({"DISCOVERY_DATE": ["08/12/2020", "10/13/2020", "12/30/2021"],
                          "FIRE_YEAR": [2020, 2020, 2021], "DISCOVERY_DOY": [226, 288, 364],
                          "FIRE_SIZE_CLASS": ["G", "G", "G"], "FIRE_SIZE": [208913.0, 193812.0, 6026.0],
                          "FIRE_NAME": ["CAMERON PEAK", "EAST TROUBLESOME", "MARSHALL"]},
                         geometry=gpd.points_from_xy([0, 0, 0], [0, 0, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # no fallback warning on this path
        pool = ep.dates_from_fod(f)
    assert pool.date.tolist() == [pd.Timestamp("2020-08-13"), pd.Timestamp("2020-10-14"), pd.Timestamp("2021-12-30")]
    assert ep.fod_discovery_dates(f).index.equals(f.index)


def test_dates_from_fod_warns_when_it_must_use_the_text_date():
    import geopandas as gpd
    f = gpd.GeoDataFrame({"DISCOVERY_DATE": ["08/12/2020"], "FIRE_SIZE_CLASS": ["G"], "FIRE_SIZE": [208913.0],
                          "FIRE_NAME": ["CAMERON PEAK"]}, geometry=gpd.points_from_xy([0], [0]))
    with pytest.warns(UserWarning, match="one day early"):
        pool = ep.dates_from_fod(f)
    assert pool.date.iloc[0] == pd.Timestamp("2020-08-12")


def test_dates_from_fast_fires_windows_and_area():
    tab = pd.DataFrame({"fired_id": [1, 2, 3], "mx_grw_dte": ["2020-09-08", "2018-06-28", "2016-07-10"],
                        "mx_grw_ha": [15283.7, 13265.9, 1000.0], "tot_ar_ha": [48040.6, 41622.3, 6783.2],
                        "lon": [-105.69, -105.15, -106.1], "lat": [40.65, 37.55, 38.6]})
    pool = ep.dates_from_fast_fires(tab, bbox=(-106.0, 40.0, -105.0, 41.0), days_before=3)
    assert len(pool) == 1 and pool.date.iloc[0] == pd.Timestamp("2020-09-05")     # 3 d before the biggest day
    assert len(ep.dates_from_fast_fires(tab, days_before=0)) == 2                    # the 1,000 ha/day event is below the threshold
    assert len(ep.dates_from_fast_fires(tab, min_growth_ha=500, days_before=0)) == 3


def test_ignition_matrix_reprojects_to_the_grid_crs():
    import geopandas as gpd
    from shapely.geometry import box
    transform = from_origin(500_000, 4_400_000, 30, 30)                     # UTM 13N, 100 x 100 cells
    x0, y0 = transform * (40, 60)
    utm = gpd.GeoDataFrame(geometry=[box(x0 + 1, y0 - 89, x0 + 89, y0 - 1)], crs="EPSG:32613")
    want = pyre.ignition_matrix(utm, transform, (100, 100), "EPSG:32613")
    assert want[0] == (60, 40) and want[1].shape == (3, 3) and (want[1] == -1).all()

    got = pyre.ignition_matrix(utm.to_crs("EPSG:4326"), transform, (100, 100), "EPSG:32613")
    assert got[0] == want[0] and (got[1] == -1).sum() >= 8                  # same place, to within an edge cell

    with pytest.raises(ValueError, match="no CRS"):
        pyre.ignition_matrix(utm.set_crs(None, allow_override=True), transform, (100, 100), "EPSG:32613")
    with pytest.raises(ValueError, match="zero cells"):                     # off the grid: never a silent wrong place
        pyre.ignition_matrix(utm.set_geometry(utm.translate(xoff=1e6)), transform, (100, 100), "EPSG:32613")


def test_build_fast_fires_table_from_fired(tmp_path):
    from conftest import FIRED_EVENTS as fp
    if not fp.exists():
        pytest.skip("FIRED events file not on this machine (set FB_FIRED_EVENTS)")
    t = ep.build_fast_fires_table(fp, tmp_path / "fast.csv")
    assert (t.mx_grw_ha >= ep.FAST_FIRE_GROWTH_HA).all() and {"fired_id", "mx_grw_dte", "lon", "lat"} <= set(t.columns)
    assert (tmp_path / "fast.csv").exists() and len(t) > 1000


def test_bundled_fast_fires_table_is_present():
    assert ep.FAST_FIRES_CSV.exists()
    pool = ep.dates_from_fast_fires(bbox=(-109.1, 36.9, -102.0, 41.1), days_before=3)     # Colorado, from the bundled table
    assert len(pool) > 20 and (pool.mx_grw_ha >= ep.FAST_FIRE_GROWTH_HA).all()


@pytest.mark.parametrize("change", ["origin", "shape", "crs"])
def test_run_batch_rejects_arms_on_different_grids(tmp_path, change):
    def slope(name, n=20, x0=500000.0, crs="EPSG:32613"):
        d = tmp_path / name
        d.mkdir()
        with rasterio.open(d / "slope.tif", "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                           transform=from_origin(x0, 4400000.0, 30.0, 30.0), crs=crs) as dst:
            dst.write(np.zeros((n, n), dtype="float32"), 1)
        return d
    other = {"origin": dict(x0=500015.0), "shape": dict(n=21), "crs": dict(crs="EPSG:32612")}[change]
    runs = pd.DataFrame({"arm": ["untreated", "treated"], "footprint": "ign.shp",
                         "layers_dir": [slope("untreated"), slope("treated", **other)]})
    with pytest.raises(ValueError, match="not on a congruent grid"):
        pyre.run_batch(runs, duration_h=1, verbose=False)


def test_aggregate_weights_keep_each_ignitions_share(tmp_path):
    burn = lambda rows: np.where(np.arange(4)[:, None] < rows, 1440.0, np.nan) * np.ones((4, 4))   # noqa: E731
    meta = lambda i, e: {"arm": "a", "condition_id": "c", "ignition_id": i, "episode_id": e}       # noqa: E731
    _write_run(tmp_path / "i1e1", burn(1), meta("i1", "e1"))        # i1 burns row 0 in both episodes
    _write_run(tmp_path / "i1e2", burn(1), meta("i1", "e2"))
    _write_run(tmp_path / "i2e1", burn(2), meta("i2", "e1"))        # i2 lost its e2 run; burns rows 0-1
    dirs = [tmp_path / d for d in ("i1e1", "i1e2", "i2e1")]
    bp = lambda **kw: rasterio.open(po.aggregate_realizations(                                    # noqa: E731
        dirs, tmp_path / "agg", firebrands=False, verbose=False, **kw)["BurnProb"]).read(1)
    assert bp()[1, 0] == pytest.approx(1 / 3)                                    # unweighted: 1 run of 3
    assert bp(weights={"i1": 0.5, "i2": 0.5})[1, 0] == pytest.approx(0.5)        # i2 keeps its half
    assert bp(weights={"i1": 3.0, "i2": 1.0})[1, 0] == pytest.approx(0.25)       # normalized
    assert bp(weights={"i1": 0.5, "i2": 0.5})[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no run to aggregate"):
        bp(weights={"i1": 0.4, "i2": 0.4, "i3": 0.2})
    with pytest.raises(ValueError, match="missing entries"):
        bp(weights={"i1": 1.0})


def test_prune_realizations_keeps_what_is_asked_and_says_what_is_gone(tmp_path):
    toa = np.full((4, 4), 1440.0, dtype="float32")
    _write_run(tmp_path / "r", toa, {"arm": "a", "ignition_id": "i", "episode_id": "e", "condition_id": "c"})
    before = po.summarize_realization(tmp_path / "r", day_marks=(1,))
    freed = po.prune_realizations([tmp_path / "r", tmp_path / "missing"], verbose=False)
    assert freed > 0 and sorted(f.name for f in (tmp_path / "r").glob("*.tif")) == ["time_of_arrival.tif"]
    man = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert "flame_length" in man["pruned_layers"] and "time_of_arrival" not in man["pruned_layers"] and man["seed"] == 7
    assert po.edge_contact([tmp_path / "r"]).burned_ha.iloc[0] == pytest.approx(before["burned_ha"])   # arrival-only readers still work
    with pytest.raises(FileNotFoundError, match="prune_realizations"):
        po.summarize_realization(tmp_path / "r")
    assert po.prune_realizations([tmp_path / "r"], verbose=False) == 0                                  # idempotent


# ── minor audit fixes (2026-12-03) ───────────────────────────────────────────

def test_no_spread_is_judged_outside_the_footprint():
    """A footprint holding non-burnable cells must not hide spread beyond it."""
    win = np.full((3, 3), -1.0, dtype="float32")
    burned = np.zeros((10, 10), bool)
    burned[2:5, 2:4] = True                      # 6 of the 9 footprint cells burn (3 are non-burnable)
    assert not pyre._left_footprint(burned, (2, 2), win)
    burned[5, 2:4] = True                        # 8 burned cells: still fewer than the footprint, but it spread
    assert pyre._left_footprint(burned, (2, 2), win)


def test_flux_override_of_zero_is_kept():
    man = {"spot_config": {"firebrands_per_unit_heat": 7e-11}}
    assert po._flux(man, 0.0) == 0.0 and po._flux(man) == 7e-11 and po._flux({}) == po.DEFAULT_FIREBRAND_FLUX


def test_block_factors_rejects_a_prime_dimension():
    assert ep.block_factors((3000, 1000)) == (100, 100) and ep.block_factors((7, 60)) == (7, 60)
    with pytest.raises(ValueError, match="no divisor"):
        ep.block_factors((1009, 1000))


def test_transmission_batch_with_no_ok_run_raises_clearly():
    from fb_tools.spread import transmission as tr
    res = pd.DataFrame({"status": ["failed"], "arm": ["base"], "out_dir": ["x"]})
    with pytest.raises(ValueError, match="no ok run"):
        tr.transmission_batch(res, treated=None, block_ids=None)


def test_hrrr_403_is_not_a_missing_hour(tmp_path, monkeypatch):
    from fb_tools.weather import hrrr

    class _R:
        status_code = 403
    monkeypatch.setattr(hrrr, "_get_retry", lambda *a, **k: _R())
    with pytest.raises(PermissionError, match="403"):
        hrrr.hrrr_uv10("2020-08-14 20:00", cache_dir=tmp_path)


# ── helpers that replace hand-wiring in 01f ──────────────────────────────────

def test_build_runs_takes_the_sampled_ignition_table():
    sites = pd.DataFrame({"ign_id": [0, 7], "path": ["a.shp", "b.shp"], "w_i": [0.5, 0.5]})
    runs = pyre.build_runs({"a": "la"}, sites, {"e": "e.csv"}, {"c": {"crown_gate": 0.0}}, base_seed=1, out_root="o")
    assert runs.ignition_id.tolist() == ["ign_000", "ign_007"] and runs.footprint.tolist() == ["a.shp", "b.shp"]
    assert pyre.ignition_id(7) == "ign_007"
    with pytest.raises(ValueError, match="lacks"):
        pyre.ignition_paths(sites.drop(columns="path"))
    with pytest.raises(ValueError, match="repeated"):
        pyre.ignition_paths(pd.DataFrame({"ign_id": [1, 1], "path": ["a", "b"]}))


def test_episode_wind_cubes_names_and_reuses(tmp_path, monkeypatch):
    from fb_tools.weather import hrrr
    layers = tmp_path / "layers"
    layers.mkdir()
    with rasterio.open(layers / "slope.tif", "w", driver="GTiff", height=200, width=300, count=1, dtype="float32",
                       transform=from_origin(-902145.0, 1829955.0, 30.0, 30.0), crs="EPSG:5070") as dst:
        dst.write(np.zeros((200, 300), "float32"), 1)
    frames = {}
    for eid, n in (("ep_000", 48), ("ep_001", 30)):
        frames[eid] = tmp_path / f"{eid}.csv"
        pd.DataFrame({"datetime_utc": pd.date_range("2020-07-01 18:00", periods=n, freq="h")}).to_csv(frames[eid])
    calls = []

    def fake_fetch(times, bounds, cache_dir=None, **kw):
        calls.append(len(times))
        lon, lat = np.meshgrid(np.linspace(bounds[0], bounds[2], 6), np.linspace(bounds[1], bounds[3], 6))
        u = np.full((len(times), 6, 6), 5.0, "float32")                # 5 m/s toward the east = FROM 270
        return {"u": u, "v": np.zeros_like(u), "lat": lat, "lon": lon}

    monkeypatch.setattr(hrrr, "fetch_hrrr_wind_grid", fake_fetch)
    cubes = ep.episode_wind_cubes(frames, layers, tmp_path / "cubes", verbose=False)
    assert cubes["ep_000"].name == "ep_000_20200701_2d_wind.npz" and cubes["ep_001"].name == "ep_001_20200701_30h_wind.npz"
    c = ep.load_wind_cube(cubes["ep_000"])
    assert c["wind_speed_10m"].shape[0] == 48 and c["wind_speed_10m"].mean() == pytest.approx(18.0, rel=1e-4)
    assert np.allclose(c["upwind_direction"], 270.0)
    ep.episode_wind_cubes(frames, layers, tmp_path / "cubes", verbose=False)        # both exist: no second fetch
    assert calls == [48, 30]
    with np.load(cubes["ep_001"]) as z:                                             # a cube from before the rotation fix
        old = {**{k: z[k] for k in z.files}, "source": np.asarray("hrrr_10m_nearest")}
    np.savez_compressed(cubes["ep_001"], **old)
    with pytest.raises(ValueError, match="unrotated"):
        ep.load_wind_cube(cubes["ep_001"])
    ep.episode_wind_cubes(frames, layers, tmp_path / "cubes", verbose=False)        # rebuilt in place, the other reused
    assert calls == [48, 30, 30] and ep.load_wind_cube(cubes["ep_001"])["source"] == ep.WIND_CUBE_SOURCE


def test_perimeter_split_half_and_variance_shares(tmp_path):
    dirs = []
    for k, ign in enumerate("wxyz"):
        toa = np.full((4, 4), np.nan, dtype="float32")
        toa[k, : k + 1] = 60.0                                          # site k burns k+1 cells of row k
        for e in ("e0", "e1"):
            d = tmp_path / f"{ign}_{e}"
            _write_run(d, toa, {"arm": "a", "ignition_id": ign, "episode_id": e, "condition_id": "c"})
            dirs.append(d)
    geom, crs = po.burned_perimeter(dirs)
    assert geom.area == pytest.approx(10 * 100.0) and str(crs) == "EPSG:32613"   # 1+2+3+4 cells of 10 m
    sh = po.split_half_burnprob(dirs, seed=0)
    assert sh["n_sites"] == (2, 2) and sh["abs_diff"].size == 10
    # two sites per half, disjoint fires: each burned cell is 0.5 in one half and 0 in the other
    assert set(np.unique(sh["bp_a"])) <= {0.0, 0.5} and sh["p90_abs_diff"] == 0.5 and sh["median_bp"] == 0.25
    with pytest.raises(ValueError, match="two ignition sites"):
        po.split_half_burnprob(dirs[:2])
    table = pd.DataFrame({"ignition_id": list("wwxxyyzz"), "episode_id": ["e0", "e1"] * 4,
                          "burned_ha": [1, 1, 2, 2, 3, 3, 0, 4]})
    v = po.size_variance_shares(table)
    assert v["n_used"] == 7 and v["ignition_id"] == pytest.approx(1.0) and v["episode_id"] < 0.2


def test_hauling_class_bins_like_lee_profile():
    from fb_tools.spread import transmission as tr
    assert tr.hauling_class(349.9) == "hand" and tr.hauling_class(350.0) == "equipment"   # an edge goes up
    assert tr.hauling_class(1700.0) == "indirect" and tr.hauling_class(9000.0) == "none"
    assert tr.hauling_class(np.nan) == "unreached"
    assert tr.hauling_class([100.0, np.nan, 3500.0]).tolist() == ["hand", "unreached", "none"]


def test_show_raster_and_zoom(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fb_tools.utils.plot import show_raster, zoom_to_data
    toa = np.full((40, 40), np.nan, dtype="float32")
    toa[10:20, 5:15] = 1440.0
    _write_run(tmp_path / "r", toa, {"arm": "a"})
    fig, ax = plt.subplots()
    im = show_raster(ax, tmp_path / "r" / "time_of_arrival.tif", "days", scale=1 / 1440.0, vmin=0, vmax=2)
    assert np.nanmax(im.get_array()) == pytest.approx(1.0)
    zoom_to_data(ax, tmp_path / "r" / "time_of_arrival.tif", margin_cells=2)
    assert ax.get_xlim() == pytest.approx((35.0, 165.0)) and ax.get_ylim() == pytest.approx((-115.0, 15.0))
    plt.close(fig)
