"""eccodes-based point extraction with cached bilinear weights and terrain heights.

How station values are extracted from CONUS 3-km Lambert Conformal GRIB2 grids (1799x1059):
  - Continuous fields (TMP, DPT, wind, RH, clouds, VIS, QPF): inverse-distance-squared (IDW)
    interpolation over the 2x2 grid quad enclosing each station (handles curvilinear grids cleanly).
  - Categorical p-types (CRAIN/CSNOW/CFRZR/CICEP): nearest grid point + 5x5 neighborhood fraction.
  - Precip/convection (APCP/CAPE/LTNG/REFC/PRATE): IDW point value + 5x5 neighborhood max/mean.
  - Ceiling (`HGT:cloud ceiling`): nearest grid point; GRIB missing/bitmap means clear/unlimited.

Troubleshooting:
  - Grid indices and terrain elevations are cached in `data/cache/rrfs_station_grid.json`.
    If RRFS ever changes grid dimensions (`Ni`, `Nj`), cache rebuilds automatically; if you
    edit a station's lat/lon, delete `rrfs_station_grid.json` so weights recompute cleanly.
  - On Windows, always run with Python 3.14 (`eccodes 2.50.0` works there; Python 3.15 may
    raise `ModuleNotFoundError: No module named 'eccodes._eccodes'`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import eccodes
import numpy as np

from .config import Station

logger = logging.getLogger(__name__)

# Variables treated categorically (nearest-neighbor + 5x5 neighborhood fraction for spatial context).
CATEGORICAL_VARS = {"csnow", "cicep", "cfrzr", "crain"}
# Variables where a 5x5 neighborhood summary (max/frac) helps Phase 1 DMO PoP / T06 proxies.
NEIGHBORHOOD_MAX_VARS = {"apcp_cum", "cape", "ltng_1h", "refc", "prate"}
# Ceiling/visibility fields where missing value means clear/unlimited sky rather than invalid data.
MISSING_MEANS_CLEAR = {"ceiling"}


def _decode_grib_message(raw: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode one in-memory GRIB2 message into a 2D (Nj, Ni) float64 array (NaN for bitmapped gaps)."""
    gid = eccodes.codes_new_from_message(raw)
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        units = str(eccodes.codes_get(gid, "units"))
        short_name = str(eccodes.codes_get(gid, "shortName"))
        has_bitmap = int(eccodes.codes_get(gid, "bitmapPresent")) == 1
        missing_val = float(eccodes.codes_get(gid, "missingValue")) if has_bitmap else None
        values = eccodes.codes_get_values(gid).astype(np.float64, copy=False)
        if missing_val is not None:
            values = np.where(np.isclose(values, missing_val), np.nan, values)
        grid = values.reshape((nj, ni))
        meta = {
            "ni": ni,
            "nj": nj,
            "units": units,
            "short_name": short_name,
            "has_bitmap": has_bitmap,
        }
        return grid, meta
    finally:
        eccodes.codes_release(gid)


def _decode_latlon(raw: bytes) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Decode 2D latitude/longitude arrays from a GRIB2 message; convert [0, 360] lons to [-180, 180]."""
    gid = eccodes.codes_new_from_message(raw)
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lats = eccodes.codes_get_array(gid, "latitudes").reshape((nj, ni))
        lons = eccodes.codes_get_array(gid, "longitudes").reshape((nj, ni))
        # Normalize longitudes to [-180, 180] to match station config.
        lons = np.where(lons > 180.0, lons - 360.0, lons)
        return lats, lons, ni, nj
    finally:
        eccodes.codes_release(gid)


def _compute_station_weights(
    lats: np.ndarray,
    lons: np.ndarray,
    stations: list[Station],
    ni: int,
    nj: int,
) -> dict[str, dict[str, Any]]:
    """Find nearest grid cell and bilinear corner weights for each station."""
    weights: dict[str, dict[str, Any]] = {}
    for st in stations:
        cos_lat = np.cos(np.radians(st.lat))
        dlat = lats - st.lat
        dlon = (lons - st.lon) * cos_lat
        dist2 = dlat * dlat + dlon * dlon
        flat_idx = int(np.argmin(dist2))
        j_near, i_near = divmod(flat_idx, ni)

        # Estimate approximate nearest distance in km.
        dist_km = float(np.sqrt(dist2[j_near, i_near]) * 111.195)

        # Build a tiny local bilinear stencil using inverse-distance^2 over the best 2x2 quad
        # that encloses or borders the station (robust on curvilinear Lambert Conformal grids).
        best_quad = None
        for dj in (-1, 0):
            for di in (-1, 0):
                j0 = j_near + dj
                i0 = i_near + di
                if 0 <= j0 < nj - 1 and 0 <= i0 < ni - 1:
                    qlat = lats[j0 : j0 + 2, i0 : i0 + 2]
                    qlon = lons[j0 : j0 + 2, i0 : i0 + 2]
                    if (qlat.min() <= st.lat <= qlat.max()) and (qlon.min() <= st.lon <= qlon.max()):
                        best_quad = (j0, i0)
                        break
            if best_quad is not None:
                break
        if best_quad is None:
            j0 = min(max(j_near, 0), nj - 2)
            i0 = min(max(i_near, 0), ni - 2)
            best_quad = (j0, i0)

        j0, i0 = best_quad
        corners: list[dict[str, Any]] = []
        raw_w = []
        for jj in (j0, j0 + 1):
            for ii in (i0, i0 + 1):
                dy = float(lats[jj, ii] - st.lat)
                dx = float((lons[jj, ii] - st.lon) * cos_lat)
                d = float(np.hypot(dx, dy))
                raw_w.append(1e12 if d < 1e-8 else 1.0 / (d * d))
                corners.append({"j": int(jj), "i": int(ii), "lat": float(lats[jj, ii]), "lon": float(lons[jj, ii])})
        w_sum = sum(raw_w)
        for c, w in zip(corners, raw_w):
            c["w"] = float(w / w_sum)

        weights[st.icao] = {
            "j_near": int(j_near),
            "i_near": int(i_near),
            "lat_near": float(lats[j_near, i_near]),
            "lon_near": float(lons[j_near, i_near]),
            "dist_km": round(dist_km, 3),
            "corners": corners,
            "grid_elev_m": None,
        }
    return weights


def load_or_build_station_grid_cache(
    cache_dir: Path,
    stations: list[Station],
    reference_msg: bytes,
    terrain_msg: bytes | None = None,
) -> dict[str, dict[str, Any]]:
    """Load cached grid indices/terrain heights if valid for current grid & stations, else build."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "rrfs_station_grid.json"

    ref_grid, ref_meta = _decode_grib_message(reference_msg)
    del ref_grid
    ni, nj = ref_meta["ni"], ref_meta["nj"]

    cached: dict[str, Any] = {}
    if cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
        except Exception:
            cached = {}

    grid_match = cached.get("ni") == ni and cached.get("nj") == nj
    cached_stations: dict[str, dict[str, Any]] = cached.get("stations", {}) if grid_match else {}

    need_rebuild = any(
        (st.icao not in cached_stations)
        or (cached_stations[st.icao].get("grid_elev_m") is None and terrain_msg is not None)
        for st in stations
    )

    if need_rebuild:
        lats, lons, ni2, nj2 = _decode_latlon(reference_msg)
        assert ni2 == ni and nj2 == nj
        computed = _compute_station_weights(lats, lons, stations, ni, nj)

        if terrain_msg is not None:
            elev_grid, _ = _decode_grib_message(terrain_msg)
            for st in stations:
                st_info = computed[st.icao]
                st_info["grid_elev_m"] = round(float(elev_grid[st_info["j_near"], st_info["i_near"]]), 1)

        cached_stations.update(computed)
        out = {"ni": ni, "nj": nj, "stations": cached_stations}
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        logger.info("Saved RRFS station grid cache to %s", cache_path)

    return {st.icao: cached_stations[st.icao] for st in stations}


def _interp_idw(grid: np.ndarray, st_info: dict[str, Any]) -> float | None:
    vals = []
    weights = []
    for c in st_info["corners"]:
        v = grid[c["j"], c["i"]]
        if np.isfinite(v):
            vals.append(float(v))
            weights.append(float(c["w"]))
    if not vals:
        return None
    w_sum = sum(weights)
    return float(sum(v * w for v, w in zip(vals, weights)) / w_sum)


def _neighborhood_slice(grid: np.ndarray, j: int, i: int, radius: int = 2) -> np.ndarray:
    nj, ni = grid.shape
    j0 = max(0, j - radius)
    j1 = min(nj, j + radius + 1)
    i0 = max(0, i - radius)
    i1 = min(ni, i + radius + 1)
    return grid[j0:j1, i0:i1]


def extract_cycle_points(
    cycle_messages: dict[int, dict[str, bytes]],
    stations: list[Station],
    cache_dir: Path,
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[str, Any]], dict[str, str]]:
    """Extract station point values for every forecast hour.

    Returns (data_by_icao_by_fxx, grid_meta_by_icao, units_by_var).
    """
    first_fxx = min(cycle_messages.keys())
    first_msgs = cycle_messages[first_fxx]
    terrain_msg = first_msgs.get("hgt_sfc")

    grid_info = load_or_build_station_grid_cache(
        cache_dir=cache_dir,
        stations=stations,
        reference_msg=first_msgs["tmp_2m"],
        terrain_msg=terrain_msg,
    )

    data: dict[str, dict[int, dict[str, Any]]] = {st.icao: {} for st in stations}
    units_by_var: dict[str, str] = {}

    for fxx in sorted(cycle_messages.keys()):
        msgs = cycle_messages[fxx]
        for st in stations:
            data[st.icao][fxx] = {}

        for var_key, raw in msgs.items():
            if var_key == "hgt_sfc":
                continue
            grid, meta = _decode_grib_message(raw)
            units_by_var[var_key] = meta["units"]

            for st in stations:
                st_info = grid_info[st.icao]
                jn, in_ = st_info["j_near"], st_info["i_near"]
                rec = data[st.icao][fxx]

                if var_key in CATEGORICAL_VARS:
                    near_v = grid[jn, in_]
                    patch = _neighborhood_slice(grid, jn, in_, radius=2)
                    valid = patch[np.isfinite(patch)]
                    rec[var_key] = float(near_v) if np.isfinite(near_v) else 0.0
                    rec[f"{var_key}_nbhd_frac"] = float(np.mean(valid > 0.5)) if valid.size else 0.0
                elif var_key in MISSING_MEANS_CLEAR:
                    near_v = grid[jn, in_]
                    rec[var_key] = float(near_v) if np.isfinite(near_v) else None
                    # Also track lowest ceiling inside 3x3 box for debugging/archive.
                    patch = _neighborhood_slice(grid, jn, in_, radius=1)
                    valid = patch[np.isfinite(patch)]
                    rec[f"{var_key}_nbhd_min"] = float(np.min(valid)) if valid.size else None
                else:
                    val = _interp_idw(grid, st_info)
                    rec[var_key] = val
                    if var_key in NEIGHBORHOOD_MAX_VARS:
                        patch = _neighborhood_slice(grid, jn, in_, radius=2)
                        valid = patch[np.isfinite(patch)]
                        rec[f"{var_key}_nbhd_max"] = float(np.max(valid)) if valid.size else None
                        if var_key == "apcp_cum":
                            rec["apcp_cum_nbhd_mean"] = float(np.mean(valid)) if valid.size else None
                            rec["apcp_cum_near"] = float(grid[jn, in_]) if np.isfinite(grid[jn, in_]) else None

    logger.info("Decoded units: %s", units_by_var)
    return data, grid_info, units_by_var
