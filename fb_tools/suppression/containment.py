"""
Containment rules for stepped ``pyretechnics`` runs.

A rule has ``step(...)``, ``manifest_fields()`` and ``log``. Once per step it is given
what burned during the step, the engine's frontier (``{"burned_cells": (ys, xs),
"unburned_cells": (ys, xs)}``, cell pairs along the perimeter) and a
suppression-difficulty surface, and returns the frontier cells to hold. The runner
sets those to fuel model 91 (non-burnable).

- ``"pyre_firelines"`` (:class:`PyreFirelines`, the default) — the engine's own
  ``pyretechnics.suppression``: the frontier is ordered into contiguous perimeters,
  each cell pair is scored by priority (``max SDI + 1 − SDI`` of the unburned cell, or
  the shipped flame-length priority) and by construction time (side length / rate),
  and the one contiguous segment with the highest total score that fits the step is
  held. Supplied here, not by the engine: the constant construction rate, the step
  length, the SDI surface with its scale (``sdi_scale``) and the fill of unknown SDI.
- ``"elmfire0"`` (:class:`SectorContainment`, rule S1) — **experimental, not
  extended.** A re-implementation of ELMFIRE's containment model 0
  (``elmfire_suppression.f90``, main, 2026-09-13), shipped by neither engine. A target
  containment fraction grows at

      dC/dt = 0.01 · diurnal · MAX_CONTAINMENT_PER_DAY · (1 − (dA/dt) / AREA_NO_CONTAINMENT_CHANGE) · exp(−B_SDI · SDĪ)

  per day (dA/dt in acres/day, SDĪ the mean SDI of the acres burned in the step); the
  perimeter is split into ``n_sectors`` around the ignition and the slowest sectors are
  held first until the held share reaches the target. Parameters are ELMFIRE's
  defaults, uncalibrated. ``diurnal`` is indexed by hours since ignition, not clock hour.

Both rules are blind to the arm: a treatment acts only through the fire it produces.
Decisions and history: ``docs/pyre_decisions.md``.
"""

import numpy as np

ACRE_M2 = 4046.8564224

#: ELMFIRE model-0 defaults (``elmfire_suppression.f90``), plus how this package's SDI rasters are scaled.
ELMFIRE_MODEL0 = {
    "max_containment_per_day": 100.0,     # % of the perimeter per day at zero growth and zero SDI
    "area_no_containment_change": 10_000.0,  # acres/day of growth at which containment stalls
    "b_sdi": 1.0,                          # exp(-b_sdi * SDI_bar)
    "sdi_max": 3.0,                        # SDI_bar is clipped here (ELMFIRE clips 0-3)
    "sdi_scale": 100.0,                    # fb_tools SDI rasters are raw SDI x 100 (int16)
    "n_sectors": 36,                       # 10-degree sectors around the ignition
    "start_h": 0.0,                        # hours after ignition before any line is held
    "diurnal": None,                       # 24 hourly multipliers on dC/dt (None = 1.0 all day)
}

RULES = ("elmfire0", "pyre_firelines")

#: Defaults of the package rule. Rate = ELMFIRE's fireline capacity.
PYRE_FIRELINES = {
    "construction_rate_m_h": 2000.0,   # ELMFIRE MAX_FIRELINE_CONSTRUCTION_RATE-style capacity, all crews together
    "priority": "sdi",                 # "sdi" (package make_sdi_suppression_priority_fn) | "flame_length" (package fn on the burned cells)
    "sdi_scale": 100.0,                # fb_tools SDI rasters are raw SDI x 100
    "start_h": 0.0,                    # hours after ignition before any line is built
}


def sector_index(rows, cols, centroid_rc, n_sectors):
    """Sector (0..n-1, counter-clockwise from east) of cells ``(rows, cols)`` around ``centroid_rc``."""
    cy, cx = centroid_rc
    ang = np.arctan2(-(np.asarray(rows, float) - cy), np.asarray(cols, float) - cx)  # row axis points down
    return (np.floor(ang % (2 * np.pi) / (2 * np.pi) * n_sectors).astype(int)) % n_sectors


class SectorContainment:
    """
    Rule S1 for one realization (experimental). Call :meth:`step` once per engine step, in order.

    Parameters
    ----------
    sdi : 2-D array
        Suppression difficulty on the run grid, ``NaN`` where unknown (filled with
        ``sdi_fill``, default the median of the known cells) — in the raster's units;
        divided by ``params["sdi_scale"]`` here.
    res_m : float
    centroid_rc : (float, float)
        Row/col of the ignition, the origin of the sectors.
    params : dict, optional
        Overrides of :data:`ELMFIRE_MODEL0`.
    """

    def __init__(self, sdi, res_m, centroid_rc, params=None, sdi_fill=None):
        p = {**ELMFIRE_MODEL0, **(params or {})}
        bad = set(p) - set(ELMFIRE_MODEL0)
        if bad:
            raise TypeError(f"unknown containment parameter(s) {sorted(bad)}; allowed: {sorted(ELMFIRE_MODEL0)}")
        if p["diurnal"] is not None and len(p["diurnal"]) != 24:
            raise ValueError("diurnal must hold 24 hourly multipliers")
        self.p = p
        sdi = np.asarray(sdi, dtype="float32") / float(p["sdi_scale"])
        known = np.isfinite(sdi)
        self.sdi_fill = float(np.nanmedian(sdi)) if sdi_fill is None and known.any() else float(sdi_fill or 0.0)
        self.sdi = np.where(known, sdi, self.sdi_fill).astype("float32")
        self.sdi_known_share = float(known.mean())
        self.res = float(res_m)
        self.centroid = tuple(float(v) for v in centroid_rc)
        self.target = 0.0
        self.frozen = np.zeros(int(p["n_sectors"]), dtype=bool)
        self.held_per_sector = np.zeros(int(p["n_sectors"]), dtype=np.int64)   # line already held: still perimeter
        self._held = set()
        self.log = []

    def manifest_fields(self):
        """What this rule adds to the run manifest."""
        return {"containment_target": self.target, "frozen_sectors": int(self.frozen.sum()),
                "sdi_fill": self.sdi_fill, "sdi_known_share": round(self.sdi_known_share, 4)}

    def step(self, hour, dt_h, new_burned, frontier, fuel=None, flame_length=None):
        """
        Advance the target and pick the frontier cells to hold.

        Parameters
        ----------
        hour : float
            Simulation hour at the end of the step.
        dt_h : float
            Length of the step in hours.
        new_burned : 2-D bool array
            Cells that burned during this step.
        frontier : dict or (rows, cols)
            The engine's ``frontier_cells`` (its ``"unburned_cells"`` are used), or the
            unburned index arrays directly.
        fuel, flame_length : unused here (the runner writes fuel 91 for the returned cells).

        Returns
        -------
        (rows, cols)
            Frontier cells to hold (a subset of the unburned frontier).
        """
        frontier_unburned = frontier["unburned_cells"] if isinstance(frontier, dict) else frontier
        p, n = self.p, int(self.p["n_sectors"])
        rr_b, cc_b = np.nonzero(new_burned)
        area_ac = rr_b.size * self.res ** 2 / ACRE_M2
        rate_ac_day = area_ac / dt_h * 24.0 if dt_h > 0 else 0.0
        sdi_bar = float(np.clip(self.sdi[rr_b, cc_b].mean(), 0.0, p["sdi_max"])) if rr_b.size else 0.0
        diurnal = 1.0 if p["diurnal"] is None else float(p["diurnal"][int(hour) % 24])
        d_target = 0.0
        if hour >= p["start_h"]:
            d_target = (0.01 * diurnal * p["max_containment_per_day"]
                        * (1.0 - rate_ac_day / p["area_no_containment_change"])
                        * np.exp(-p["b_sdi"] * sdi_bar) * dt_h / 24.0)
            self.target = float(np.clip(self.target + d_target, 0.0, 1.0))

        rr_f, cc_f = (np.asarray(a, dtype=np.intp) for a in frontier_unburned)
        sec_b = sector_index(rr_b, cc_b, self.centroid, n)
        sec_f = sector_index(rr_f, cc_f, self.centroid, n)
        growth = np.bincount(sec_b, minlength=n)          # cells burned this step, per sector
        perim = np.bincount(sec_f, minlength=n)           # free (burnable) frontier cells, per sector
        # Held cells leave the engine's frontier (they are non-burnable), but they are still perimeter:
        # the containment share is held line over free frontier plus held line.
        total = int(perim.sum() + self.held_per_sector.sum())
        if total:
            held_share = (perim[self.frozen].sum() + self.held_per_sector.sum()) / total
            for s in np.lexsort((perim, growth)):         # slowest sectors first
                if held_share >= self.target:
                    break
                if self.frozen[s] or perim[s] == 0:
                    continue
                self.frozen[s] = True
                held_share += perim[s] / total
        else:
            held_share = 0.0
        hold = self.frozen[sec_f]
        for r_, c_, s_ in zip(rr_f[hold].tolist(), cc_f[hold].tolist(), sec_f[hold].tolist()):
            if (r_, c_) not in self._held:
                self._held.add((r_, c_)); self.held_per_sector[s_] += 1
        self.log.append({"hour": round(float(hour), 3), "burned_ac_step": round(area_ac, 2),
                         "rate_ac_day": round(rate_ac_day, 1), "sdi_bar": round(sdi_bar, 3),
                         "d_target": round(float(d_target), 5), "target": round(self.target, 4),
                         "frontier_cells": total, "held_share": round(float(held_share), 4),
                         "held_cells": int(hold.sum()), "frozen_sectors": int(self.frozen.sum())})
        return rr_f[hold], cc_f[hold]


class PyreFirelines:
    """
    The engine's rule: ``pyretechnics.suppression.build_firelines`` once per step.

    Per step the crews get ``dt_h`` hours at ``construction_rate_m_h`` and build the
    single highest-priority contiguous segment that fits. The unburned frontier cells of
    that segment are returned; the runner sets them to fuel 91.

    Parameters
    ----------
    sdi : 2-D array
        As for :class:`SectorContainment` (raster units; divided by ``sdi_scale``).
    res_m : float
    centroid_rc : unused (kept for the common signature).
    params : dict, optional
        Overrides of :data:`PYRE_FIRELINES`.
    """

    def __init__(self, sdi, res_m, centroid_rc=None, params=None, sdi_fill=None):
        from pyretechnics import suppression as ps
        p = {**PYRE_FIRELINES, **(params or {})}
        bad = set(p) - set(PYRE_FIRELINES)
        if bad:
            raise TypeError(f"unknown fireline parameter(s) {sorted(bad)}; allowed: {sorted(PYRE_FIRELINES)}")
        if p["priority"] not in ("sdi", "flame_length"):
            raise ValueError("priority must be 'sdi' or 'flame_length'")
        self.p, self._ps = p, ps
        sdi = np.asarray(sdi, dtype="float32") / float(p["sdi_scale"])
        known = np.isfinite(sdi)
        self.sdi_fill = float(np.nanmedian(sdi)) if sdi_fill is None and known.any() else float(sdi_fill or 0.0)
        self.sdi = np.where(known, sdi, self.sdi_fill).astype("float32")
        self.sdi_known_share = float(known.mean())
        self.res = float(res_m)
        self.rate_m_min = float(p["construction_rate_m_h"]) / 60.0
        self.log = []
        self._priority_sdi = ps.make_sdi_suppression_priority_fn(self.sdi)
        self._rate = ps.make_constant_value_fn(self.rate_m_min)
        self._held = set()

    def manifest_fields(self):
        """What this rule adds to the run manifest."""
        return {"sdi_fill": self.sdi_fill, "sdi_known_share": round(self.sdi_known_share, 4)}

    def step(self, hour, dt_h, new_burned, frontier, fuel=None, flame_length=None):
        """Select this step's segment; return its cells not already held in ``fuel`` (the live 2-D fuel-model array)."""
        if fuel is None:
            raise ValueError("pyre_firelines needs the live fuel-model array")
        ys, xs = (np.asarray(a, dtype=np.intp) for a in frontier["unburned_cells"])
        n_front = ys.size
        held = (np.zeros(0, np.intp), np.zeros(0, np.intp))
        if n_front and hour >= self.p["start_h"]:
            if self.p["priority"] == "flame_length":
                if flame_length is None:
                    raise ValueError("priority='flame_length' needs the flame-length matrix")
                priority = self._ps.make_flame_length_suppression_priority_fn(np.nan_to_num(flame_length, nan=0.0))
            else:
                priority = self._priority_sdi
            # build_firelines' own three steps, so an empty selection (nothing buildable within the
            # step) can be skipped instead of indexing the fuel matrix with an empty tuple.
            ordered = self._ps.order_frontier_cells(frontier)
            scores = self._ps.score_frontier_cells(ordered, self.res, self.res, priority, self._rate)
            sel = self._ps.select_frontier_cells_for_suppression(ordered, scores, dt_h * 60.0)
            if len(sel["unburned_cells"]) and len(sel["unburned_cells"][0]):
                sy, sx = (np.asarray(a, dtype=np.intp) for a in sel["unburned_cells"])
                new = fuel[sy, sx] != 91
                held = (sy[new], sx[new])
                self._held.update(zip(held[0].tolist(), held[1].tolist()))
        self.log.append({"hour": round(float(hour), 3), "burned_ac_step": round(float(new_burned.sum()) * self.res ** 2 / ACRE_M2, 2),
                         "frontier_cells": int(n_front), "held_cells": int(held[0].size), "held_total": len(self._held),
                         "line_m": round(float(len(self._held)) * self.res, 0)})
        return held


def make_rule(spec, sdi, res_m, centroid_rc):
    """Build a rule from ``{"rule": name, **params}``."""
    spec = dict(spec)
    name = spec.pop("rule", "pyre_firelines")
    if name == "elmfire0":
        return SectorContainment(sdi, res_m, centroid_rc, params=spec)
    if name == "pyre_firelines":
        return PyreFirelines(sdi, res_m, centroid_rc, params=spec)
    raise ValueError(f"unknown containment rule {name!r}; known: {RULES}")
