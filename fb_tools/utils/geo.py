"""
Geospatial utility functions for fb_tools.
"""

import numpy as np
import rasterio as rio
import rioxarray as rxr

from geocube.api.core import make_geocube
from rasterio.mask import mask as rio_mask


def is_valid_geom(g):
    """
    Return True if *g* is a non-None, non-empty geometry.

    Parameters
    ----------
    g : shapely geometry
    """
    return g is not None and not g.is_empty


def rasterize_mask(geoms, transform, shape, *, all_touched=True):
    """Boolean mask of the cells touched by ``geoms`` (an iterable of shapely geometries)."""
    from rasterio.features import rasterize as _burn
    return _burn(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                 all_touched=all_touched, dtype="uint8").astype(bool)


def mask_raster(raster_path, geom, nodata_val=None):
    """
    Clip a raster to a geometry and return the first band as a numpy array.

    Parameters
    ----------
    raster_path : str or Path
        Path to the source raster.
    geom : shapely geometry
        Mask geometry (must be in the same CRS as the raster).
    nodata_val : scalar, optional
        Value to replace with NaN.

    Returns
    -------
    numpy.ndarray
    """
    with rio.open(raster_path) as src:
        out_image, _ = rio_mask(src, [geom], crop=True)
        arr = out_image[0]
        if nodata_val is not None:
            arr = np.ma.masked_equal(arr, nodata_val)
            arr = arr.filled(np.nan)
        return arr


def geom_to_raster_crs(zones_gdf, raster_fp):
    """
    Reproject a GeoDataFrame to match the CRS of a raster file.

    Parameters
    ----------
    zones_gdf : GeoDataFrame
    raster_fp : str or Path

    Returns
    -------
    GeoDataFrame
        Reprojected (or unchanged) GeoDataFrame.
    """
    if isinstance(raster_fp, str):
        with rxr.open_rasterio(raster_fp, masked=True) as da:
            r_crs = da.rio.crs
    else:
        r_crs = raster_fp.rio.crs
    if zones_gdf.crs != r_crs:
        return zones_gdf.to_crs(r_crs)
    return zones_gdf


def clip_raster_inplace(path, mask_gdf):
    """
    Clip a GeoTIFF to the union of *mask_gdf* geometries, overwriting the
    file in place.

    The source profile is preserved, including its compression.  Internal
    tiling is added if absent, since ``rasterio``'s profile does not carry it.
    No predictor is applied, for integer or float dtypes: these grids are
    dominated by long nodata runs that RLE well, and horizontal differencing
    destroys them (measured ~35% larger on a Pyrome 46 LCP).

    Parameters
    ----------
    path : str or Path
        GeoTIFF to clip.  Must be writable.
    mask_gdf : GeoDataFrame
        Clip geometry.  Reprojected to the raster CRS automatically.

    Returns
    -------
    Path
        Same path that was passed in.
    """
    from pathlib import Path as _Path
    path = _Path(path)
    with rio.open(path) as src:
        shapes = list(mask_gdf.to_crs(src.crs).geometry)
        clipped, clipped_transform = rio_mask(src, shapes, crop=True)
        profile = src.profile.copy()
        descriptions = src.descriptions

    profile.update(
        width=clipped.shape[2],
        height=clipped.shape[1],
        transform=clipped_transform,
    )

    # Strengthen compression metadata that the profile copy does not carry.
    if profile.get("compress") and not profile.get("tiled"):
        profile.update(tiled=True, blockxsize=512, blockysize=512)

    with rio.open(path, "w", **profile) as dst:
        dst.write(clipped)
        dst.descriptions = descriptions

    return path


def lookup_pyrome(container_geom, pyromes_gdf, pyrome_col="Pyrome_ID"):
    """
    Return the pyrome ID with the greatest overlap area with *container_geom*.

    Parameters
    ----------
    container_geom : shapely geometry
        The spatial container (e.g. HUC12, fireshed, POD boundary).
        Must be in the same CRS as *pyromes_gdf*.
    pyromes_gdf : GeoDataFrame
        Pyrome polygons with a pyrome ID column.
    pyrome_col : str
        Column in *pyromes_gdf* holding the pyrome identifier
        (default ``"Pyrome_ID"``).

    Returns
    -------
    scalar
        The pyrome ID (type matches *pyrome_col* dtype) of the dominant pyrome.

    Raises
    ------
    ValueError
        If *container_geom* does not intersect any pyrome.
    """
    import geopandas as gpd

    container = gpd.GeoDataFrame(geometry=[container_geom], crs=pyromes_gdf.crs)
    clipped = gpd.overlay(
        container,
        pyromes_gdf[[pyrome_col, "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    if clipped.empty:
        raise ValueError("Container does not intersect any features in pyromes_gdf.")

    clipped["_area"] = clipped.geometry.area
    return clipped.loc[clipped["_area"].idxmax(), pyrome_col]


def pyrome_centroids(
    pyromes,
    ids=None,
    id_col: str = "Pyrome_ID",
    proj_crs: str = "EPSG:5070",
):
    """
    Return per-AOI centroid latitude/longitude for weather parameterization.

    Centroids are computed in a projected CRS (default CONUS Albers,
    ``EPSG:5070``) to avoid the geometric distortion of centroids taken in a
    geographic CRS, then converted back to WGS84 lon/lat.  The result feeds the
    per-AOI ``lat_deg`` (daylength/GSI) and ``tz_offset_hours`` arguments of the
    RTMA fuel-moisture builders — the timezone offset is estimated as
    ``round(lon / 15)`` (nominal 15°-per-hour solar time; verify against the
    civil time zone for AOIs near a boundary).

    Parameters
    ----------
    pyromes : geopandas.GeoDataFrame or str or Path
        Pyrome (or other AOI) polygons, or a path readable by
        ``geopandas.read_file``.
    ids : iterable, optional
        Subset of ``id_col`` values to return.  If omitted, all features are
        returned.  Matched as strings so ``42`` and ``"42"`` are equivalent.
    id_col : str
        Column holding the AOI identifier (default ``"Pyrome_ID"``).
    proj_crs : str
        Projected CRS used for the centroid computation (default ``"EPSG:5070"``).

    Returns
    -------
    dict
        ``{aoi_id_str: (lat_deg, lon_deg)}`` for each requested feature.

    Raises
    ------
    KeyError
        If any requested id in *ids* is not present in *pyromes*.
    """
    import geopandas as gpd

    gdf = pyromes if hasattr(pyromes, "geometry") else gpd.read_file(pyromes)
    if id_col not in gdf.columns:
        raise KeyError(f"id_col {id_col!r} not in pyromes columns: {list(gdf.columns)}")

    sub = gdf[[id_col, "geometry"]].copy()
    if ids is not None:
        wanted = {str(i) for i in ids}
        sub = sub[sub[id_col].astype(str).isin(wanted)]
        missing = sorted(wanted - set(sub[id_col].astype(str)))
        if missing:
            raise KeyError(f"ids not found in pyromes: {missing}")

    cent_ll = sub.to_crs(proj_crs).geometry.centroid.to_crs("EPSG:4326")
    return {
        str(aoi_id): (float(pt.y), float(pt.x))
        for aoi_id, pt in zip(sub[id_col].values, cent_ll)
    }


def pyrome_tz_offsets(centroids: dict) -> dict:
    """
    Estimate UTC offsets (hours) from a ``{aoi_id: (lat, lon)}`` centroid dict.

    Uses nominal solar time (``round(lon / 15)``).  This is a convenience for
    the ``tz_offset_hours`` mapping accepted by the RTMA builders; confirm the
    civil time zone for any AOI whose longitude sits near a 7.5° boundary.

    Parameters
    ----------
    centroids : dict
        Output of :func:`pyrome_centroids` (``{aoi_id: (lat, lon)}``).

    Returns
    -------
    dict
        ``{aoi_id: utc_offset_hours}``.
    """
    return {aoi_id: int(round(lon / 15.0)) for aoi_id, (lat, lon) in centroids.items()}


def get_pyrome_id(
    location,
    pyromes,
    pyrome_col: str = "Pyrome_ID",
) -> "str | int":
    """
    Return the pyrome ID for a given point location or spatial container.

    Convenience wrapper around :func:`lookup_pyrome` that accepts flexible
    input types for both the location and the pyromes layer — no pre-loading
    or CRS wrangling required.

    Parameters
    ----------
    location : tuple, str, Path, GeoDataFrame, or shapely geometry
        The location to look up.  Accepted forms:

        ``(lat, lon)``
            A ``(latitude, longitude)`` tuple in **WGS84** decimal degrees.
            The function queries which pyrome the point falls within.  If the
            point lies on a shared boundary, the first intersecting pyrome is
            returned.  If it falls in a gap, the nearest pyrome is used.

        ``str`` or ``pathlib.Path``
            Path to a vector file (shapefile, GeoPackage, etc.) to read as
            the area of interest.  The file is dissolved to a single polygon
            and the dominant pyrome (greatest overlap area) is returned.

        ``GeoDataFrame``
            An already-loaded polygon GeoDataFrame.  Dissolved to a single
            polygon before the overlap query.  Any CRS; reprojected
            automatically.

        ``shapely Point`` or polygon geometry
            A raw Shapely geometry.  Assumed to be in **WGS84** unless the
            pyromes layer is also in WGS84 (which it typically is).  For a
            Point, the containment query is used; for a polygon, the greatest-
            overlap query is used.

    pyromes : str, Path, or GeoDataFrame
        NIFC pyrome polygons.  Accepted forms:

        ``str`` or ``pathlib.Path``
            Path to a vector file (shapefile, GeoPackage, etc.) that will be
            read with ``geopandas.read_file()``.

        ``GeoDataFrame``
            An already-loaded pyrome layer.

    pyrome_col : str
        Column in the pyromes layer holding the pyrome identifier.
        Default ``"Pyrome_ID"``.

    Returns
    -------
    str or int
        Pyrome ID (type matches the ``pyrome_col`` column dtype).

    Raises
    ------
    ValueError
        If the location does not intersect or fall within any pyrome, and no
        nearest fallback can be found.
    TypeError
        If ``location`` is not one of the recognised input types.

    Examples
    --------
    Point lookup by lat/lon:

    >>> get_pyrome_id((39.7, -105.2), "data/pyromes/pyromes.shp")
    42

    AOI lookup from a shapefile:

    >>> get_pyrome_id("data/aoi/huc12_030601.shp", pyromes_gdf)
    42

    AOI from a GeoDataFrame:

    >>> get_pyrome_id(my_huc_gdf, "data/pyromes/pyromes.shp")
    42
    """
    import geopandas as gpd
    from pathlib import Path as _Path
    from shapely.geometry import Point

    # ── Load pyromes ──────────────────────────────────────────────────────────
    if isinstance(pyromes, (str, _Path)):
        pyromes_gdf = gpd.read_file(pyromes)
    elif hasattr(pyromes, "geometry"):          # GeoDataFrame duck-type check
        pyromes_gdf = pyromes
    else:
        raise TypeError(
            f"'pyromes' must be a file path or GeoDataFrame, got {type(pyromes).__name__}"
        )

    # ── Normalise location → (geom, is_point, crs_or_None) ───────────────────
    is_point  = False
    input_crs = None

    if isinstance(location, (list, tuple)) and len(location) == 2:
        # (lat, lon) → WGS84 Point
        lat, lon = float(location[0]), float(location[1])
        geom      = Point(lon, lat)
        is_point  = True
        input_crs = "EPSG:4326"

    elif isinstance(location, (str, _Path)):
        aoi = gpd.read_file(location)
        try:
            geom = aoi.dissolve().geometry.iloc[0]
        except AttributeError:
            geom = aoi.geometry.unary_union
        input_crs = aoi.crs
        is_point  = False

    elif hasattr(location, "geometry"):         # GeoDataFrame
        try:
            geom = location.dissolve().geometry.iloc[0]
        except AttributeError:
            geom = location.geometry.unary_union
        input_crs = location.crs
        is_point  = geom.geom_type == "Point"

    elif hasattr(location, "geom_type"):        # raw Shapely geometry
        geom      = location
        input_crs = "EPSG:4326"                 # assume WGS84 for bare geometries
        is_point  = geom.geom_type == "Point"

    else:
        raise TypeError(
            f"Unrecognised 'location' type: {type(location).__name__}. "
            "Pass a (lat, lon) tuple, file path, GeoDataFrame, or Shapely geometry."
        )

    # ── Reproject to pyromes CRS ──────────────────────────────────────────────
    if input_crs is not None and pyromes_gdf.crs is not None:
        temp_gdf = gpd.GeoDataFrame(geometry=[geom], crs=input_crs)
        geom = temp_gdf.to_crs(pyromes_gdf.crs).geometry.iloc[0]

    # ── Query ─────────────────────────────────────────────────────────────────
    if is_point:
        # Direct containment check — fast, no area calculation needed
        hits = pyromes_gdf[pyromes_gdf.geometry.contains(geom)]

        if hits.empty:
            # Point on boundary or in a gap → try intersects
            hits = pyromes_gdf[pyromes_gdf.geometry.intersects(geom)]

        if hits.empty:
            # Last resort: nearest pyrome (handles gaps / coastal points)
            import warnings
            warnings.warn(
                "Point does not fall within any pyrome — returning nearest pyrome.",
                stacklevel=2,
            )
            pyromes_gdf = pyromes_gdf.copy()
            pyromes_gdf["_dist"] = pyromes_gdf.geometry.distance(geom)
            return pyromes_gdf.loc[pyromes_gdf["_dist"].idxmin(), pyrome_col]

        return hits.iloc[0][pyrome_col]

    else:
        # Polygon / AOI — greatest overlap area
        return lookup_pyrome(geom, pyromes_gdf, pyrome_col=pyrome_col)


def rasterize(zones, to_img, attr="id", fill_val=-9999):
    """
    Rasterize polygon features onto the grid of a reference raster.

    Parameters
    ----------
    zones : GeoDataFrame
        Input polygon features to rasterize.
    to_img : xarray.DataArray
        Reference raster that defines the output grid and CRS.
    attr : str
        Column in *zones* to burn as pixel values (default ``"id"``).
    fill_val : int or float
        Fill value for pixels outside any polygon (default ``-9999``).

    Returns
    -------
    xarray.DataArray
    """
    zones = zones.to_crs(to_img.rio.crs)

    rasterized = make_geocube(
        vector_data=zones,
        measurements=[attr],
        like=to_img,
        fill=fill_val,
    )

    da = rasterized[attr]
    da = da.rio.write_crs(to_img.rio.crs)
    da = da.rio.write_transform(to_img.rio.transform())
    da.rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=True)
    return da


# ── Snapped grids ──────────────────────────────────────────────────────────────

# LANDFIRE CONUS pixel edges in EPSG:5070 fall on 15 m mod 30.
LANDFIRE_GRID_ORIGIN = (15.0, 15.0)


def snapped_grid(aoi, crs, res_m, origin=(0.0, 0.0)):
    """
    North-up grid covering ``aoi`` with edges on ``origin + k * res_m``.

    Parameters
    ----------
    aoi : GeoDataFrame or GeoSeries
    crs : any
        Projected CRS of the grid.
    res_m : float
    origin : tuple of float
        Any (x, y) point the cell edges must pass through.

    Returns
    -------
    transform : affine.Affine
    shape : tuple of int
        ``(nrows, ncols)``.
    """
    from rasterio.transform import from_origin

    x0, y0 = origin
    left, bottom, right, top = aoi.to_crs(crs).total_bounds
    left = x0 + np.floor((left - x0) / res_m) * res_m
    bottom = y0 + np.floor((bottom - y0) / res_m) * res_m
    right = x0 + np.ceil((right - x0) / res_m) * res_m
    top = y0 + np.ceil((top - y0) / res_m) * res_m
    ncols = int(round((right - left) / res_m))
    nrows = int(round((top - bottom) / res_m))
    return from_origin(left, top, res_m, res_m), (nrows, ncols)


def snap_origin(snap, crs, res_m):
    """
    Resolve a snap target to the ``(crs, origin)`` that :func:`snapped_grid` takes.

    Parameters
    ----------
    snap : None, "landfire", or path-like
        None snaps edges to multiples of ``res_m``. ``"landfire"`` snaps to LANDFIRE
        pixel edges (EPSG:5070 only). A raster path snaps to that raster's pixel edges
        and takes its CRS; ``res_m`` must be a whole multiple of its pixel size.
    crs : any
    res_m : float

    Returns
    -------
    crs : rasterio.crs.CRS
    origin : tuple of float
    """
    from rasterio.crs import CRS

    crs = CRS.from_user_input(crs)
    if snap is None:
        return crs, (0.0, 0.0)
    if isinstance(snap, str) and snap.lower() == "landfire":
        if crs.to_epsg() != 5070:
            raise ValueError("snap='landfire' needs crs EPSG:5070.")
        px, origin = (30.0, 30.0), LANDFIRE_GRID_ORIGIN
    else:
        with rio.open(snap) as src:
            crs, px, origin = src.crs, src.res, (src.transform.c, src.transform.f)
    n = np.array([res_m / px[0], res_m / px[1]])
    if not np.allclose(n, np.round(n)):
        raise ValueError(f"res_m ({res_m}) is not a whole multiple of the snap pixel size {px}.")
    return crs, origin
