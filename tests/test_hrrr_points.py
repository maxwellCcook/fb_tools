"""HRRR point sampling and window summaries: synthetic grids, no network."""

import numpy as np
import pandas as pd
import pytest

from fb_tools.weather import hrrr

IDX = """1:0:d=2016070120:REFC:entire atmosphere:anl:
2:1000:d=2016070120:GUST:surface:anl:
3:2500:d=2016070120:UGRD:10 m above ground:anl:
4:4000:d=2016070120:VGRD:10 m above ground:anl:
5:5500:d=2016070120:WIND:10 m above ground:0-0 day max fcst:
"""


def test_field_byte_ranges():
    assert hrrr._field_byte_ranges(IDX, hrrr.HRRR_FIELDS["gust"]) == [(1000, 2499)]
    assert hrrr._field_byte_ranges(IDX, hrrr.HRRR_FIELDS["uv10"]) == hrrr._uv10_byte_ranges(IDX) == [(2500, 3999), (4000, 5499)]
    with pytest.raises(ValueError, match="found 0"):
        hrrr._field_byte_ranges(IDX.replace("GUST:surface", "GUST:10 m above ground"), hrrr.HRRR_FIELDS["gust"])


def test_field_file_names_share_the_uv10_cache_and_use_the_run_hour(tmp_path):
    legacy = tmp_path / "hrrr.20200818.t20z.uv10.grib2"; legacy.write_bytes(b"x")
    f01 = tmp_path / "hrrr.20200818.t23z.f01.gust.grib2"; f01.write_bytes(b"x")
    assert hrrr.hrrr_field_file("2020-08-18 20:00", "uv10", 0, tmp_path) == legacy
    assert hrrr.hrrr_field_file(pd.Timestamp("2020-08-19 00:00", tz="UTC"), "gust", 1, tmp_path) == f01   # run = valid - 1 h


LAT, LON = np.meshgrid(38.4 + 0.03 * np.arange(12), -106.2 + 0.03 * np.arange(12), indexing="ij")


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Fields are functions of the valid hour and the cell: u = hour, v = cell row, gust = 100 + hour (f01: +0.5)."""
    st = {"missing_f00": set(), "missing_all": set(), "calls": []}

    def field_file(vt, field="uv10", fxx=0, cache_dir=None, **kw):
        vt = pd.Timestamp(vt).tz_localize(None)          # the real function takes aware or naive UTC
        st["calls"].append((vt, field, fxx))
        if vt in st["missing_all"] or (fxx == 0 and vt in st["missing_f00"]):
            raise FileNotFoundError(vt)
        return tmp_path / f"{vt:%Y%m%d%H}.{fxx}.{field}"

    def parse(fp):
        stamp, fxx, _ = fp.name.split(".")
        return pd.Timestamp(stamp[:8] + " " + stamp[8:] + ":00").hour, int(fxx)

    def read_uv(fp):
        h, fxx = parse(fp)
        return {"u": np.full(LAT.shape, h + 0.5 * fxx, "float32"), "v": np.repeat(np.arange(12.0), 12).reshape(12, 12).astype("float32"),
                "lat": LAT, "lon": (LON + 360) % 360}

    def read_scalar(fp):
        h, fxx = parse(fp)
        return {"values": np.full(LAT.shape, 100 + h + 0.5 * fxx, "float32"), "lat": LAT, "lon": (LON + 360) % 360}

    monkeypatch.setattr(hrrr, "hrrr_field_file", field_file)
    monkeypatch.setattr(hrrr, "_read_uv10_grib", read_uv)
    monkeypatch.setattr(hrrr, "_read_scalar_grib", read_scalar)
    return st


PTS = pd.DataFrame({"id": ["a", "b"], "lon": [-106.2 + 0.03 * 2 + 0.004, -106.2 + 0.03 * 9], "lat": [38.4 + 0.03 * 3 - 0.004, 38.4 + 0.03 * 7]})


def test_sample_every_point_every_hour(fake):
    t = pd.date_range("2020-08-18 18:00", periods=3, freq="h")
    r = hrrr.sample_hrrr_at_points(PTS, t, verbose=False)
    assert len(r) == 6 and str(r.valid_time_utc.dt.tz) == "UTC"
    a = r[r.id == "a"]
    assert a.u10_ms.tolist() == [18.0, 19.0, 20.0] and (a.v10_ms == 3.0).all()          # nearest cell: row 3
    assert (r[r.id == "b"].v10_ms == 7.0).all() and a.gust_ms.tolist() == [118.0, 119.0, 120.0]
    assert (r.fxx == 0).all() and r.grid_km.max() < 0.7 and r.grid_km[r.id == "b"].max() < 1e-6
    assert np.allclose(a.wind10m_ms, np.hypot(a.u10_ms, 3.0))
    assert np.allclose(a.wind_dir_deg, (np.degrees(np.arctan2(-a.u10_ms, -3.0)) + 360) % 360)


def test_sample_own_hours_gap_fill_and_empty_hours(fake):
    h = pd.to_datetime(["2020-08-18 18:00", "2020-08-18 19:00", "2020-08-18 20:00", "2014-03-16 20:00"], utc=True)
    req = pd.DataFrame({"id": ["a", "a", "b", "b"], "valid_time_utc": h})
    fake["missing_f00"].add(pd.Timestamp("2020-08-18 19:00")); fake["missing_all"].add(pd.Timestamp("2020-08-18 20:00"))
    r = hrrr.sample_hrrr_at_points(PTS, req, fill_fxx=1, verbose=False).set_index(["id", "valid_time_utc"])
    assert len(r) == 4
    assert r.loc[("a", h[0]), "fxx"] == 0 and r.loc[("a", h[1]), "fxx"] == 1 and r.loc[("a", h[1]), "u10_ms"] == 19.5
    assert pd.isna(r.loc[("b", h[2]), "fxx"]) and np.isnan(r.loc[("b", h[2]), "gust_ms"])      # in neither file
    assert pd.isna(r.loc[("b", h[3]), "fxx"])                                                 # before the archive
    assert not [c for c in fake["calls"] if c[0].year == 2014]                                # and never requested
    r0 = hrrr.sample_hrrr_at_points(PTS, req, verbose=False)                                  # no fill: 19:00 stays empty
    assert r0.fxx.isna().sum() == 3


def test_sample_refuses_off_hour_and_unknown_point(fake):
    with pytest.raises(ValueError, match="on the hour"):
        hrrr.sample_hrrr_at_points(PTS, pd.DatetimeIndex(["2020-08-18 18:30"]), verbose=False)
    with pytest.raises(ValueError, match="not in `points`"):
        hrrr.sample_hrrr_at_points(PTS, pd.DataFrame({"id": ["zz"], "valid_time_utc": [pd.Timestamp("2020-08-18 18:00")]}), verbose=False)


def test_sample_checkpoint_resumes_without_fetching(fake, tmp_path):
    t = pd.date_range("2020-08-31 22:00", periods=4, freq="h")          # spans two UTC months
    r1 = hrrr.sample_hrrr_at_points(PTS, t, checkpoint_dir=tmp_path / "ck", verbose=False)
    assert sorted(p.name for p in (tmp_path / "ck").iterdir()) == ["hrrr_points_202008.parquet", "hrrr_points_202009.parquet"]
    fake["calls"].clear()
    r2 = hrrr.sample_hrrr_at_points(PTS, t, checkpoint_dir=tmp_path / "ck", verbose=False)
    assert not fake["calls"]
    pd.testing.assert_frame_equal(r1, r2)
    r3 = hrrr.sample_hrrr_at_points(PTS.iloc[:1], t[:1], checkpoint_dir=tmp_path / "ck", verbose=False)   # a subset is served too
    assert not fake["calls"] and len(r3) == 1 and r3.u10_ms.iloc[0] == 22.0
    more = pd.date_range("2020-08-31 20:00", periods=6, freq="h")       # August file lacks 20:00 and 21:00: fetched again
    r4 = hrrr.sample_hrrr_at_points(PTS, more, checkpoint_dir=tmp_path / "ck", verbose=False)
    assert {c[0].month for c in fake["calls"]} == {8} and len(r4) == 12 and r4.fxx.notna().all()


def test_nearest_cell_is_by_distance_not_degrees():
    # at 60 N a degree of longitude is half a degree of latitude: the cell 0.3 deg east is nearer than 0.2 deg north
    from scipy.spatial import cKDTree
    d, i = cKDTree(hrrr._unit_xyz([60.2, 60.0], [10.0, 10.3])).query(hrrr._unit_xyz([60.0], [10.0]))
    assert i[0] == 1


def test_summarise_wind_windows():
    t = pd.date_range("2020-10-21 19:00", periods=5, freq="h", tz="UTC")
    hourly = pd.DataFrame({"id": "a", "valid_time_utc": t, "wind10m_ms": [2.0, 10.0, np.nan, 4.0, 6.0],
                           "wind_dir_deg": [90.0, 270.0, 0.0, 270.0, 180.0], "gust_ms": [5.0, 20.0, 30.0, np.nan, 9.0]})
    w = pd.DataFrame({"id": ["a", "a", "a", "zz"], "start_utc": [t[0], t[1], t[0] - pd.Timedelta(days=2), t[0]],
                      "end_utc": [t[3], t[1], t[0] - pd.Timedelta(days=1), t[4]]}, index=[10, 11, 12, 13])
    s = hrrr.summarise_wind_windows(hourly, w, prefix="x_")
    assert list(s.index) == [10, 11, 12, 13] and s.x_hours.tolist() == [3, 1, 0, 0]
    assert s.loc[10, "x_wind_max"] == 10.0 and s.loc[10, "x_wind_mean"] == pytest.approx(16 / 3)
    assert s.loc[10, "x_gust_max"] == 20.0                       # the hour with no wind value is skipped whole
    assert s.loc[10, "x_wind_dir_deg"] == pytest.approx(270.0)   # 2 from the east against 14 from the west
    assert s.loc[11, "x_wind_dir_deg"] == pytest.approx(270.0) and np.isnan(s.loc[12, "x_wind_max"])
    calm = hrrr.summarise_wind_windows(hourly.assign(wind10m_ms=[3.0, 3.0, 0, 0, 0]).iloc[:2], w.iloc[:1], gust_col=None)
    assert np.isnan(calm.wind_dir_deg.iloc[0]) and "gust_max" not in calm      # equal and opposite: no direction
