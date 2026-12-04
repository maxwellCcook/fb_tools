"""
fb_tools — Python wrapper for CLI fire behavior models.

Top-level imports expose the most commonly used functions so notebooks
can do a single import::

    from fb_tools import lfps_request, run_flammap_scenarios, list_files

Sub-packages
------------
fb_tools.fuelscape
    LANDFIRE data access (LFPS API), LCP/raster utilities, and fuel
    adjustments.

fb_tools.models
    CLI wrappers for FlamMap, MTT, and FSPro.

fb_tools.spread
    Probabilistic fire spread analysis — delta burn probability and
    treatment effect summaries (downwind sector analysis).

fb_tools.utils
    Shared geospatial and file-I/O helpers.

fb_tools.suppression
    Suppression Difficulty Index (SDI) calculation and OSM road/trail
    extraction.

fb_tools.analysis
    Treatment-level fire behavior change analysis (flame length bins,
    crown state, SDI delta summaries).

fb_tools.plotting
    Visualization for treatment fire behavior change outputs (FL stacked
    bars, delta bars, crown state panels, SDI boxplots).

fb_tools.weather
    Weather input generation — GridMET, RAWS (coming soon).

fb_tools.active_fire
    Active-fire detections — FIRMS access, QA, event association, footprints,
    gridded FRP and first-detection grids.
"""

from .fuelscape import (
    lfps_request,
    lfps_mosaic,
    stack_rasters,
    create_ignition_ascii,
    create_container_ignition,
    create_random_ignitions,
    create_directional_ignitions,
    create_fod_ignitions,
    get_band_by_longname,
    DEFAULT_FOOTPRINT_ACRES,
    footprint_radius_m,
    build_ignition_footprints,
    write_ignition_shapefiles,
    ignition_density_surface,
    sample_density_at_points,
    write_density_raster,
    FOD_CAUSES,
    load_fod,
    ignition_density_grid,
    convert_density_units,
    write_density_grids,
    check_ignition_clustering,
    wind_cone_half_angle,
    downwind_cone,
    select_design_ignitions,
    adjust_lcp,
    fuel_break,
    apply_treatment,
    build_surface_lut,
    mask_lcp,
    create_synthetic_lcp,
    create_combination_lcp,
    expand_combinations,
    combination_spread,
)
from .models import (
    run_flammap_scenarios,
    load_scenarios,
    build_scenarios,
    scenario_cache_to_conditions,
    build_wind_sweep_conditions,
    run_batch,
    stacked_output_path,
    build_mtt_scenarios,
    run_mtt,
    run_mtt_batch,
    run_fspro,
    run_fspro_batch,
    build_fspro_inputs,
    build_treatment_pair,
    prepare_container_fspro,
    postprocess_fspro_outputs,
    prepare_counterfactual_fspro,
    prepare_counterfactual_ignition_set,
    prepare_fspro_experiment,
    patch_fspro_input_paths,
)
from .spread import (
    destack_lcp,
    delta_burn_probability,
    aggregate_ignition_bp,
    summarize_bp_treatments,
    downwind_treatment_effect,
    load_fspro_perimeters,
    summarize_early_growth,
    compare_growth,
)
from .utils import (
    is_valid_geom,
    mask_raster,
    geom_to_raster_crs,
    rasterize,
    clip_raster_inplace,
    lookup_pyrome,
    get_pyrome_id,
    pyrome_centroids,
    pyrome_tz_offsets,
    list_files,
    plot_bands,
)
from .suppression import (calculate_sdi, calculate_delta_sdi, sdi_static_layers,
                          SDI_NODATA, fetch_osm_roads, fetch_counties)
from .weather import (
    fetch_hrrr_winds_at_fires,
    build_wind_cells,
    build_pyrome_wind_cells,
    load_pyrome_wind_cells,
    dominant_wind_direction,
    build_hrrr_wind_percentiles,
    wind_percentiles_from_cell_cache,
    load_gridmet_csv,
    build_historic_erc_arrays,
    build_erc_stats,
    build_erc_classes,
    build_current_erc_values,
    load_gridmet_pyrome_cache,
    save_erc_classes_to_cache,
    build_flammap_scenario_cache,
    load_flammap_scenario_cache,
    build_gridmet_wind_percentiles,
    calc_emc,
    calc_1hr_fm,
    calc_10hr_fm,
)
from .active_fire import (
    fetch_firms,
    firms_sources,
    standardize_firms,
    map_events,
    apply_qa,
    drop_low_confidence,
    drop_static_sources,
    remove_interscan_duplicates,
    assign_overpass,
    burn_day,
    to_local,
    associate_detections,
    fetch_wfigs_perimeters,
    fired_events,
    footprint_boxes,
    afd_grid,
    gridded_frp,
    first_detection_grid,
    cell_detections,
    group_events,
    merge_events_by_perimeter,
    daily_growth,
    summarize_events,
    treatment_detections,
    plot_grid,
    plot_detections,
    plot_detection_series,
    plot_footprint_workflow,
)
from .plotting import (
    plot_fl_stackedbar,
    plot_fl_delta_bar,
    plot_cs_stackedbar_multipct,
    plot_sdi_boxplot,
)

__all__ = [
    # fuelscape
    "lfps_request",
    "lfps_mosaic",
    "stack_rasters",
    "create_ignition_ascii",
    "create_container_ignition",
    "create_random_ignitions",
    "create_directional_ignitions",
    "create_fod_ignitions",
    "DEFAULT_FOOTPRINT_ACRES",
    "footprint_radius_m",
    "build_ignition_footprints",
    "write_ignition_shapefiles",
    "ignition_density_surface",
    "sample_density_at_points",
    "write_density_raster",
    "FOD_CAUSES",
    "load_fod",
    "ignition_density_grid",
    "convert_density_units",
    "write_density_grids",
    "check_ignition_clustering",
    "wind_cone_half_angle",
    "downwind_cone",
    "select_design_ignitions",
    "get_band_by_longname",
    "adjust_lcp",
    "fuel_break",
    "apply_treatment",
    "build_surface_lut",
    "mask_lcp",
    "create_synthetic_lcp",
    "create_combination_lcp",
    "expand_combinations",
    "combination_spread",
    # models
    "run_flammap_scenarios",
    "load_scenarios",
    "build_scenarios",
    "scenario_cache_to_conditions",
    "build_wind_sweep_conditions",
    "run_batch",
    "stacked_output_path",
    "build_mtt_scenarios",
    "run_mtt",
    "run_mtt_batch",
    "run_fspro",
    "run_fspro_batch",
    "build_fspro_inputs",
    "build_treatment_pair",
    "prepare_container_fspro",
    "postprocess_fspro_outputs",
    "prepare_counterfactual_fspro",
    "prepare_counterfactual_ignition_set",
    "prepare_fspro_experiment",
    "patch_fspro_input_paths",
    # spread
    "destack_lcp",
    "delta_burn_probability",
    "aggregate_ignition_bp",
    "summarize_bp_treatments",
    "downwind_treatment_effect",
    "load_fspro_perimeters",
    "summarize_early_growth",
    "compare_growth",
    # utils
    "is_valid_geom",
    "mask_raster",
    "geom_to_raster_crs",
    "rasterize",
    "clip_raster_inplace",
    "lookup_pyrome",
    "get_pyrome_id",
    "pyrome_centroids",
    "pyrome_tz_offsets",
    "list_files",
    "plot_bands",
    # weather — hrrr
    "fetch_hrrr_winds_at_fires",
    "build_wind_cells",
    "build_pyrome_wind_cells",
    "load_pyrome_wind_cells",
    "dominant_wind_direction",
    "build_hrrr_wind_percentiles",
    "wind_percentiles_from_cell_cache",
    # weather — gridmet
    "load_gridmet_csv",
    "build_historic_erc_arrays",
    "build_erc_stats",
    "build_erc_classes",
    "build_current_erc_values",
    "load_gridmet_pyrome_cache",
    "save_erc_classes_to_cache",
    "build_flammap_scenario_cache",
    "load_flammap_scenario_cache",
    "build_gridmet_wind_percentiles",
    # weather — nfdrs
    "calc_emc",
    "calc_1hr_fm",
    "calc_10hr_fm",
    # suppression
    "calculate_sdi",
    "calculate_delta_sdi",
    "sdi_static_layers",
    "SDI_NODATA",
    "fetch_osm_roads",
    "fetch_counties",
    # plotting
    "plot_fl_stackedbar",
    "plot_fl_delta_bar",
    "plot_cs_stackedbar_multipct",
    "plot_sdi_boxplot",
    # active_fire
    "fetch_firms",
    "firms_sources",
    "standardize_firms",
    "map_events",
    "apply_qa",
    "drop_low_confidence",
    "drop_static_sources",
    "remove_interscan_duplicates",
    "assign_overpass",
    "burn_day",
    "to_local",
    "associate_detections",
    "fetch_wfigs_perimeters",
    "fired_events",
    "footprint_boxes",
    "afd_grid",
    "gridded_frp",
    "first_detection_grid",
    "cell_detections",
    "group_events",
    "merge_events_by_perimeter",
    "daily_growth",
    "summarize_events",
    "treatment_detections",
    "plot_grid",
    "plot_detections",
    "plot_detection_series",
    "plot_footprint_workflow",
]


# ---------------------------------------------------------------------------
# Deprecation shim: treatment-evaluation API moved to ``tealom``.
#
# ``summarize_treatments`` / ``run_treatment_pipeline`` now live in
# ``tealom.analyses.treatments`` (treatment *evaluation* belongs in TEALOM;
# fb_tools provides the fire-modeling primitives).  They are re-exported here
# lazily so existing ``from fb_tools import summarize_treatments`` code keeps
# working with a warning.  The import is deferred to call time to avoid an
# import-time cycle (tealom imports fb_tools).
# ---------------------------------------------------------------------------
_MOVED_TO_TEALOM = {"summarize_treatments", "run_treatment_pipeline"}


def __getattr__(name):
    if name in _MOVED_TO_TEALOM:
        import warnings
        warnings.warn(
            f"fb_tools.{name} has moved to tealom.analyses.{name}. "
            f"Import it as `from tealom.analyses import {name}`; the fb_tools "
            f"alias is deprecated and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        from tealom.analyses import treatments
        return getattr(treatments, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
