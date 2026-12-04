"""
Shared CLI runner for fire behavior models.

All fire behavior models (FlamMap, FSPro, FSim, MTT, FARSITE) follow the
same pattern:
  1. Write a model-specific input file.
  2. Write a command file that points the executable at the input file.
  3. Invoke the executable as a subprocess.
  4. Capture stdout/stderr to a log file.

This module provides the shared subprocess helper used by every model
wrapper.  Model-specific logic lives in the individual model modules.
"""

import subprocess
from datetime import datetime
from pathlib import Path


# Keys that must accompany GRIDDED_WINDS_DIURNAL = "Yes".
_DIURNAL_KEYS = (
    "GRIDDED_WINDS_DIURNAL_DATETIME",
    "GRIDDED_WINDS_DIURNAL_UTC_OFFSET",
    "GRIDDED_WINDS_DIURNAL_AIRTEMP",
    "GRIDDED_WINDS_DIURNAL_CLOUDCOVER",
    "GRIDDED_WINDS_DIURNAL_LONGITUDE",
)


def _is_yes(value) -> bool:
    """True only for the string ``"Yes"`` (case-insensitive); None/NaN/"No" are off."""
    return isinstance(value, str) and value.strip().lower() == "yes"


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and value != value) or value == ""


def gridded_winds_block(params) -> str:
    """
    FlamMap input-file lines for the built-in WindNinja gridded winds.

    Returns ``""`` unless ``params["GRIDDED_WINDS_GENERATE"] == "Yes"``.  With
    gridded winds on it writes ``GRIDDED_WINDS_GENERATE`` and
    ``GRIDDED_WINDS_RESOLUTION`` exactly as before; with
    ``GRIDDED_WINDS_DIURNAL == "Yes"`` it adds the diurnal slope-wind block.

    Diurnal keys (all required when diurnal is on):

    - ``GRIDDED_WINDS_DIURNAL_DATETIME`` — local standard date and time of the
      scenario (``datetime``, ``pandas.Timestamp`` or an ISO string such as
      ``"2020-07-15 14:00"``).  The sun angle, and so upslope vs downslope
      flow, comes from this.
    - ``GRIDDED_WINDS_DIURNAL_UTC_OFFSET`` — hours from UTC (``-7`` for MST).
    - ``GRIDDED_WINDS_DIURNAL_AIRTEMP`` — air temperature (deg F).
    - ``GRIDDED_WINDS_DIURNAL_CLOUDCOVER`` — cloud cover (percent).
    - ``GRIDDED_WINDS_DIURNAL_LONGITUDE`` — longitude of the landscape
      (decimal degrees, west negative).

    Notes
    -----
    ``GRIDDED_WINDS_DIURNAL_TIME`` is written as **second minute hour offset**
    and ``GRIDDED_WINDS_DIURNAL_DATE`` as **month day year**.  The time order
    was established by test on TestFlamMap.exe (2026-12-01, "FlamMap-Inputs-
    File-Version-1" header): ``0 0 14 -7`` gives afternoon upslope flow, while
    ``14 0 0 -7`` is read as midnight and drains downslope.  The value formats
    are not documented in the binary, so the keys here take a datetime rather
    than raw tokens.

    Gridded winds change the wind every cell receives: in the same test a
    14 mph input gave a field averaging 11 mph.  Choose the input speed for
    WindNinja; do not reuse a fixed-wind scenario speed unchanged.
    """
    if not _is_yes(params.get("GRIDDED_WINDS_GENERATE")):
        if _is_yes(params.get("GRIDDED_WINDS_DIURNAL")):
            raise ValueError("GRIDDED_WINDS_DIURNAL is 'Yes' but GRIDDED_WINDS_GENERATE is not: "
                             "diurnal slope winds are part of the gridded-wind run.")
        return ""
    lines = ["GRIDDED_WINDS_GENERATE: Yes",
             f"GRIDDED_WINDS_RESOLUTION: {params['GRIDDED_WINDS_RESOLUTION']}"]
    if _is_yes(params.get("GRIDDED_WINDS_DIURNAL")):
        missing = [k for k in _DIURNAL_KEYS if _is_missing(params.get(k))]
        if missing:
            raise ValueError(f"GRIDDED_WINDS_DIURNAL is 'Yes' but these keys are missing: {missing}")
        when = params["GRIDDED_WINDS_DIURNAL_DATETIME"]
        if isinstance(when, str):
            when = datetime.fromisoformat(when)
        offset = float(params["GRIDDED_WINDS_DIURNAL_UTC_OFFSET"])
        offset = int(offset) if offset == int(offset) else offset
        cloud = float(params["GRIDDED_WINDS_DIURNAL_CLOUDCOVER"])
        if not 0 <= cloud <= 100:
            raise ValueError(f"GRIDDED_WINDS_DIURNAL_CLOUDCOVER must be 0-100 percent, got {cloud}")
        lon = float(params["GRIDDED_WINDS_DIURNAL_LONGITUDE"])
        if not -180 <= lon <= 180:
            raise ValueError(f"GRIDDED_WINDS_DIURNAL_LONGITUDE must be decimal degrees, got {lon}")
        lines += [
            "GRIDDED_WINDS_DIURNAL: Yes",
            f"GRIDDED_WINDS_DIURNAL_DATE: {when.month} {when.day} {when.year}",
            f"GRIDDED_WINDS_DIURNAL_TIME: {when.second} {when.minute} {when.hour} {offset}",
            f"GRIDDED_WINDS_DIURNAL_AIRTEMP: {params['GRIDDED_WINDS_DIURNAL_AIRTEMP']}",
            f"GRIDDED_WINDS_DIURNAL_CLOUDCOVER: {params['GRIDDED_WINDS_DIURNAL_CLOUDCOVER']}",
            f"GRIDDED_WINDS_DIURNAL_LONGITUDE: {lon:.4f}",
        ]
    return "\n".join(lines) + "\n"


def run_cli(exe_path, command_file, output_dir, extra_args=None):
    """
    Run a fire behavior model executable and capture output to a log file.

    The process is launched with *output_dir* as its working directory, which
    is required by FlamMap and similar tools that resolve relative paths in the
    command file against CWD.

    Parameters
    ----------
    exe_path : str or Path
        Absolute path to the model executable (e.g. ``TestFlamMap.exe``).
    command_file : str or Path
        Path to the command file (may be relative to *output_dir*).
    output_dir : str or Path
        Working directory for the subprocess; log file is written here.
    extra_args : list of str, optional
        Additional positional arguments appended after the command file name.
        Used by FSPro, which takes ``lcp_path`` and ``output_basename`` as
        extra CLI arguments.  FlamMap callers leave this as ``None``.

    Returns
    -------
    subprocess.CompletedProcess

    Raises
    ------
    FileNotFoundError
        If *exe_path* does not exist.
    """
    exe_path = Path(exe_path)
    output_dir = Path(output_dir)
    command_file = Path(command_file)

    if not exe_path.exists():
        raise FileNotFoundError(f"Model executable not found: {exe_path}")

    cmd = [str(exe_path), str(command_file.name)]
    if extra_args:
        cmd.extend([str(a) for a in extra_args])

    log_path = output_dir / f"{exe_path.stem}_run.log"
    with open(log_path, "w") as log:
        result = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(output_dir),
        )

    return result


def _write_shortterm_inputs(f, params, n_process=1, extra_keys=None):
    """
    Write the shared ``ShortTerm-Inputs-File-Version-1`` header block.

    Used by MTT and FSPro wrappers to avoid duplicating the fuel-moisture /
    wind / crown-fire block that is already written inline in
    :func:`~fb_tools.models.flammap.run_flammap_scenarios`.

    Parameters
    ----------
    f : file object
        Opened for writing (text mode).
    params : dict or pandas.Series
        Scenario parameters.  Required keys: ``FM_1hr``, ``FM_10hr``,
        ``FM_100hr``, ``FM_herb``, ``FM_woody``, ``CROWN_FIRE_METHOD``,
        ``WIND_SPEED``, ``WIND_DIRECTION``.
        Optional: ``GRIDDED_WINDS_GENERATE``, ``GRIDDED_WINDS_RESOLUTION``, and the
        diurnal keys of :func:`gridded_winds_block`.
    n_process : int
        Number of processor threads (default ``1``).
    extra_keys : dict, optional
        Additional ``KEY: value`` lines written after the shared block, in
        insertion order.  Pass ``None`` for no additional keys.
    """
    f.write("ShortTerm-Inputs-File-Version-1\n\n")
    f.write("FUEL_MOISTURES_DATA: 1\n")
    f.write(
        f"0 {params['FM_1hr']} {params['FM_10hr']} "
        f"{params['FM_100hr']} {params['FM_herb']} {params['FM_woody']}\n"
    )
    f.write("FOLIAR_MOISTURE_CONTENT: 100\n")
    f.write(f"CROWN_FIRE_METHOD: {params['CROWN_FIRE_METHOD']}\n")
    f.write(f"NUMBER_PROCESSORS: {n_process}\n")
    f.write(f"WIND_SPEED: {params['WIND_SPEED']}\n")
    f.write(f"WIND_DIRECTION: {params['WIND_DIRECTION']}\n")

    f.write(gridded_winds_block(params))

    if extra_keys:
        for key, value in extra_keys.items():
            f.write(f"{key}: {value}\n")
