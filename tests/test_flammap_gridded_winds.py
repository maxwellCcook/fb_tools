"""FlamMap input-file gridded-wind (WindNinja) block: parity without diurnal keys, and the diurnal format."""
from datetime import datetime

import pandas as pd
import pytest

from fb_tools.models import flammap
from fb_tools.models.base import gridded_winds_block

BASE = {"FM_1hr": 2, "FM_10hr": 3, "FM_100hr": 7, "FM_herb": 30, "FM_woody": 60, "CROWN_FIRE_METHOD": "ScottReinhardt",
        "WIND_SPEED": 14, "WIND_DIRECTION": 270, "Outputs": "FLAMELENGTH, CROWNSTATE", "LCPType": "t"}
DIURNAL = {"GRIDDED_WINDS_GENERATE": "Yes", "GRIDDED_WINDS_RESOLUTION": 180, "GRIDDED_WINDS_DIURNAL": "Yes",
           "GRIDDED_WINDS_DIURNAL_DATETIME": datetime(2020, 7, 15, 14, 0), "GRIDDED_WINDS_DIURNAL_UTC_OFFSET": -7,
           "GRIDDED_WINDS_DIURNAL_AIRTEMP": 85, "GRIDDED_WINDS_DIURNAL_CLOUDCOVER": 10,
           "GRIDDED_WINDS_DIURNAL_LONGITUDE": -105.31}


@pytest.mark.parametrize("params", [{}, {"GRIDDED_WINDS_GENERATE": "No", "GRIDDED_WINDS_RESOLUTION": 30},
                                    {"GRIDDED_WINDS_GENERATE": None}, {"GRIDDED_WINDS_GENERATE": float("nan")}])
def test_off_writes_nothing(params):
    assert gridded_winds_block(params) == ""


def test_gridded_only_is_the_legacy_two_lines():
    assert gridded_winds_block({"GRIDDED_WINDS_GENERATE": "Yes", "GRIDDED_WINDS_RESOLUTION": 180}) == \
        "GRIDDED_WINDS_GENERATE: Yes\nGRIDDED_WINDS_RESOLUTION: 180\n"


def test_gridded_with_diurnal_off_or_nan_is_unchanged():
    for off in ("No", None, float("nan")):
        p = {"GRIDDED_WINDS_GENERATE": "Yes", "GRIDDED_WINDS_RESOLUTION": 180, "GRIDDED_WINDS_DIURNAL": off}
        assert gridded_winds_block(p) == "GRIDDED_WINDS_GENERATE: Yes\nGRIDDED_WINDS_RESOLUTION: 180\n"


def test_diurnal_block_time_is_second_minute_hour_offset():
    lines = gridded_winds_block(DIURNAL).splitlines()
    assert lines == ["GRIDDED_WINDS_GENERATE: Yes", "GRIDDED_WINDS_RESOLUTION: 180", "GRIDDED_WINDS_DIURNAL: Yes",
                     "GRIDDED_WINDS_DIURNAL_DATE: 7 15 2020", "GRIDDED_WINDS_DIURNAL_TIME: 0 0 14 -7",
                     "GRIDDED_WINDS_DIURNAL_AIRTEMP: 85", "GRIDDED_WINDS_DIURNAL_CLOUDCOVER: 10",
                     "GRIDDED_WINDS_DIURNAL_LONGITUDE: -105.3100"]


def test_diurnal_accepts_iso_string_timestamp_and_series():
    want = gridded_winds_block(DIURNAL)
    assert gridded_winds_block({**DIURNAL, "GRIDDED_WINDS_DIURNAL_DATETIME": "2020-07-15 14:00"}) == want
    assert gridded_winds_block(pd.Series({**DIURNAL, "GRIDDED_WINDS_DIURNAL_DATETIME": pd.Timestamp("2020-07-15 14:00")})) == want


def test_diurnal_missing_key_raises():
    p = {k: v for k, v in DIURNAL.items() if k != "GRIDDED_WINDS_DIURNAL_AIRTEMP"}
    with pytest.raises(ValueError, match="GRIDDED_WINDS_DIURNAL_AIRTEMP"):
        gridded_winds_block(p)


def test_diurnal_without_gridded_raises():
    with pytest.raises(ValueError, match="GRIDDED_WINDS_GENERATE"):
        gridded_winds_block({**DIURNAL, "GRIDDED_WINDS_GENERATE": "No"})


def test_diurnal_bad_cloud_or_longitude_raises():
    with pytest.raises(ValueError, match="CLOUDCOVER"):
        gridded_winds_block({**DIURNAL, "GRIDDED_WINDS_DIURNAL_CLOUDCOVER": 140})
    with pytest.raises(ValueError, match="LONGITUDE"):
        gridded_winds_block({**DIURNAL, "GRIDDED_WINDS_DIURNAL_LONGITUDE": 455000})


def _run(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(flammap, "run_cli", lambda **kw: None)
    lcp = tmp_path / "a.tif"; lcp.write_bytes(b"")
    out = tmp_path / "out"
    flammap.run_flammap_scenarios("TestFlamMap.exe", lcp, {**BASE, **extra}, out, n_process=4)
    return (out / "FlamMap.input").read_text()


def test_scenario_input_file_without_gridded_keys_is_unchanged(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, {}) == (
        "ShortTerm-Inputs-File-Version-1\n\nFUEL_MOISTURES_DATA: 1\n0 2 3 7 30 60\nFOLIAR_MOISTURE_CONTENT: 100\n"
        "CROWN_FIRE_METHOD: ScottReinhardt\nNUMBER_PROCESSORS: 4\nWIND_SPEED: 14\nWIND_DIRECTION: 270\n"
        "FLAMELENGTH: 1\nCROWNSTATE: 1\n")


def test_scenario_input_file_places_diurnal_block_before_outputs(tmp_path, monkeypatch):
    text = _run(tmp_path, monkeypatch, DIURNAL)
    assert "WIND_DIRECTION: 270\nGRIDDED_WINDS_GENERATE: Yes\nGRIDDED_WINDS_RESOLUTION: 180\nGRIDDED_WINDS_DIURNAL: Yes\n" in text
    assert text.index("GRIDDED_WINDS_DIURNAL_LONGITUDE") < text.index("FLAMELENGTH: 1")
