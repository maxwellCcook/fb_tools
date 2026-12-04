"""
fb_tools.spread — probabilistic fire spread analysis.

Provides delta burn probability computation, per-ignition ensemble
aggregation, treatment effect summaries, and FSPro per-fire perimeter
(early / extreme growth) analysis across MTT, FSPro, and Cell2Fire outputs.
"""

from .bp import (
    delta_burn_probability,
    aggregate_ignition_bp,
    summarize_bp_treatments,
    downwind_treatment_effect,
    DELTA_NODATA,
)
from .noise import (
    bp_noise_floor,
    area_noise_floor,
    required_num_fires,
    annotate_noise_floor,
    describe_noise_floor,
    P01_REFERENCE,
)
from .perimeters import (
    load_fspro_perimeters,
    summarize_early_growth,
    compare_growth,
)
from .fspro_outputs import (
    read_daily_acres,
    check_domain_adequacy,
)
from .convert import destack_lcp, raster_to_layers, PYRE_LAYERS
from .episodes import (select_episodes, dates_from_fod, fod_discovery_dates, dates_from_fast_fires, build_fast_fires_table,
                       FAST_FIRE_GROWTH_HA, FAST_FIRES_CSV, load_rtma_hourly, episode_hourly_frame,
                       layer_bounds_lonlat, block_factors, episode_wind_cube, write_wind_cube,
                       load_wind_cube, wind_cube_summary, episode_wind_cubes,
                       weather_arrays, write_episode_frames, weather_from_scenario, episode_weather_report)
from .pyre_outputs import (read_realization, ignition_cells, run_slope, summarize_realization, summarize_runs, paired_deltas,
                           suppression_summary, suppression_batch,
                           aggregate_realizations, aggregate_paired_deltas, firebrand_production,
                           burned_perimeter, split_half_burnprob, size_variance_shares, REALIZATION_LAYERS, edge_contact,
                           prune_realizations)
from .transmission import (structure_blocks, zone_id_raster, treatment_shadow, ember_descent, realization_transmission,
                           transmission_batch, summarize_blocks, shadow_probability,
                           changed_cells, distance_bands, near_field_zones, lee_profile, lee_profile_batch, shadow_agreement,
                           summarize_lee_profile, near_field_headlines, INTENSITY_EDGES_KW_M, INTENSITY_LABELS, hauling_class)

__all__ = [
    "destack_lcp", "raster_to_layers",
    "PYRE_LAYERS",
    "select_episodes", "load_rtma_hourly", "episode_hourly_frame", "weather_arrays", "weather_from_scenario",
    "layer_bounds_lonlat", "block_factors", "episode_wind_cube", "write_wind_cube", "load_wind_cube",
    "wind_cube_summary",
    "write_episode_frames", "read_realization", "summarize_realization", "summarize_runs",
    "paired_deltas", "ignition_cells", "run_slope", "suppression_summary", "suppression_batch", "aggregate_realizations", "aggregate_paired_deltas", "burned_perimeter", "split_half_burnprob",
    "size_variance_shares", "hauling_class", "episode_wind_cubes", "prune_realizations", "firebrand_production", "REALIZATION_LAYERS",
    "read_daily_acres",
    "check_domain_adequacy",
    "delta_burn_probability",
    "aggregate_ignition_bp",
    "summarize_bp_treatments",
    "downwind_treatment_effect",
    "DELTA_NODATA",
    "bp_noise_floor",
    "area_noise_floor",
    "required_num_fires",
    "annotate_noise_floor",
    "describe_noise_floor",
    "P01_REFERENCE",
    "load_fspro_perimeters",
    "summarize_early_growth",
    "compare_growth",
    "dates_from_fod",
    "fod_discovery_dates",
    "dates_from_fast_fires",
    "build_fast_fires_table",
    "FAST_FIRE_GROWTH_HA",
    "FAST_FIRES_CSV",
    "episode_weather_report",
    "edge_contact",
    "structure_blocks",
    "zone_id_raster",
    "treatment_shadow",
    "ember_descent",
    "realization_transmission",
    "transmission_batch",
    "summarize_blocks",
    "shadow_probability",
    "changed_cells",
    "distance_bands",
    "near_field_zones",
    "lee_profile",
    "lee_profile_batch",
    "shadow_agreement",
    "summarize_lee_profile",
    "near_field_headlines",
    "INTENSITY_EDGES_KW_M",
    "INTENSITY_LABELS",
]
