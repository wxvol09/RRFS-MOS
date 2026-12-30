"""Direct AWS S3 .idx byte-range fetcher and extractor for operational REFS ensprod GRIB2 files.

REFS shares `s3://noaa-rrfs-ops-pds/` with deterministic RRFS and runs 4x/day (00/06/12/18Z)
out to `f60` (`REFS_MAX_LEAD`). Products fetched: `mean`, `sprd`, `eas`, and `prob`.

Troubleshooting:
  - If REFS files lag on S3 for a brand-new cycle, `run_pipeline.py` logs a warning and degrades
    gracefully to the `rrfs_only` MOS tier (never breaks the forecast run).
  - All REFS `prob` and `eas` GRIB2 messages are encoded as percent (0..100); normalization to
    [0, 1] happens unconditionally inside `pipeline/features.py` (do not divide twice here!).
  - `_GRID_WEIGHT_CACHE` caches interpolation weights in memory across cycles for fast backfills.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from .config import Station
from .extract_points import _decode_grib_message, _decode_latlon, _compute_station_weights, _interp_idw
from .fetch_rrfs import _http_get_with_retry, _merge_adjacent_ranges, parse_idx, IdxEntry

logger = logging.getLogger(__name__)

# REFS ensprod lead hours available at 6-hr / 3-hr spacing out to f60.
REFS_MAX_LEAD = 60

# Variable matchers per ensprod product file (placeholder {f} = fxx, {fm6} = max(0, fxx-6)).
REFS_PATTERNS: dict[str, dict[str, str]] = {
    "mean": {
        "refs_mean_tmp": r":TMP:2 m above ground:{f} hour fcst:wt ens mean",
        "refs_mean_dpt": r":DPT:2 m above ground:{f} hour fcst:wt ens mean",
        "refs_mean_ugrd": r":UGRD:10 m above ground:{f} hour fcst:wt ens mean",
        "refs_mean_vgrd": r":VGRD:10 m above ground:{f} hour fcst:wt ens mean",
        "refs_mean_wind": r":WIND:10 m above ground:{f} hour fcst:wt ens mean",
        "refs_mean_tcdc": r":TCDC:entire atmosphere \(considered as a single layer\):{f} hour fcst:wt ens mean",
        "refs_mean_vis": r":VIS:surface:{f} hour fcst:wt ens mean",
        "refs_mean_ceil": r":HGT:cloud ceiling:{f} hour fcst:wt ens mean",
        "refs_mean_apcp6": r":APCP:surface:{fm6}-{f} hour acc fcst:wt ens mean",
        "refs_mean_cape": r":CAPE:surface:{f} hour fcst:wt ens mean",
        "refs_mean_crain": r":CRAIN:surface:{f} hour fcst:wt ens mean",
        "refs_mean_csnow": r":CSNOW:surface:{f} hour fcst:wt ens mean",
        "refs_mean_cfrzr": r":CFRZR:surface:{f} hour fcst:wt ens mean",
        "refs_mean_cicep": r":CICEP:surface:{f} hour fcst:wt ens mean",
    },
    "sprd": {
        "refs_sprd_tmp": r":TMP:2 m above ground:{f} hour fcst:ens spread",
        "refs_sprd_dpt": r":DPT:2 m above ground:{f} hour fcst:ens spread",
        "refs_sprd_wind": r":WIND:10 m above ground:{f} hour fcst:ens spread",
        "refs_sprd_tcdc": r":TCDC:entire atmosphere \(considered as a single layer\):{f} hour fcst:ens spread",
        "refs_sprd_vis": r":VIS:surface:{f} hour fcst:ens spread",
        "refs_sprd_apcp6": r":APCP:surface:{fm6}-{f} hour acc fcst:ens spread",
    },
    "eas": {
        "refs_eas_pop6_01": r":APCP:surface:{fm6}-{f} hour acc fcst:prob >0\.254:",
        "refs_eas_pop6_25": r":APCP:surface:{fm6}-{f} hour acc fcst:prob >6\.35:",
        "refs_eas_pop6_50": r":APCP:surface:{fm6}-{f} hour acc fcst:prob >12\.7:",
        "refs_eas_snow6_01": r":ASNOW:surface:{fm6}-{f} hour acc fcst:prob >0\.025:",
    },
    "prob": {
        "refs_prob_tmp_lt0c": r":TMP:2 m above ground:{f} hour fcst:prob <273\.15:",
        "refs_prob_crain": r":CRAIN:surface:{f} hour fcst:prob >=1",
        "refs_prob_csnow": r":CSNOW:surface:{f} hour fcst:prob >=1",
        "refs_prob_cfrzr": r":CFRZR:surface:{f} hour fcst:prob >=1",
        "refs_prob_cicep": r":CICEP:surface:{f} hour fcst:prob >=1",
        "refs_prob_vis_1sm": r":VIS:surface:{f} hour fcst:prob <1600:",
        "refs_prob_vis_3sm": r":VIS:surface:{f} hour fcst:prob <4829:",
        "refs_prob_vis_5sm": r":VIS:surface:{f} hour fcst:prob <8049:",
        "refs_prob_cig_1000": r":HGT:cloud ceiling:{f} hour fcst:prob <305:",
        "refs_prob_cig_3000": r":HGT:cloud ceiling:{f} hour fcst:prob <915:",
        "refs_prob_ltng": r":LTNG:entire atmosphere:{f} hour fcst:prob >0\.08:",
        "refs_prob_refc30": r":REFC:entire atmosphere \(considered as a single layer\):{f} hour fcst:prob >30:",
        "refs_prob_refc40": r":REFC:entire atmosphere \(considered as a single layer\):{f} hour fcst:prob >40:",
    },
}

# Cache grid weights in memory (keyed by (ni, nj, tuple_of_icaos)) for fast bulk backfill.
_GRID_WEIGHT_CACHE: dict[tuple[int, int, tuple[str, ...]], dict[str, dict[str, Any]]] = {}


def _select_refs_entries(entries: list[IdxEntry], prod: str, fxx: int) -> dict[str, IdxEntry]:
    selected: dict[str, IdxEntry] = {}
    fm6 = max(0, fxx - 6)
    for key, pat in REFS_PATTERNS[prod].items():
        # Match exact fxx-{fxx} or 0-6 at f=6 (eas uses 0-6 at f=6, 6-12 at f=12, etc.).
        if "{fm6}" in pat and fxx < 6:
            continue
        regex = re.compile(pat.format(f=fxx, fm6=fm6))
        for e in entries:
            if regex.search(e.line):
                selected[key] = e
                break
        # Fallback: for f06 APCP 0-6 is already matched by fm6=0; if eas uses 3-6 only, skip safely.
    return selected


def fetch_refs_hour_messages(
    cycle_dt: datetime,
    fxx: int,
    settings: dict[str, Any],
    products: tuple[str, ...] = ("mean", "sprd", "eas", "prob"),
) -> dict[str, bytes]:
    """Download REFS ensprod byte-range messages for one forecast hour (f01..f60)."""
    if fxx < 1 or fxx > REFS_MAX_LEAD:
        return {}
    rrfs_cfg = settings["rrfs"]
    base_url = rrfs_cfg["s3_base_url"].rstrip("/")
    domain = rrfs_cfg.get("domain", "conus")
    timeout = int(rrfs_cfg.get("request_timeout_s", 30))
    date_str = cycle_dt.strftime("%Y%m%d")

    session = requests.Session()
    messages: dict[str, bytes] = {}

    for prod in products:
        fn = f"refs.t{cycle_dt.hour:02d}z.{prod}.f{fxx:02d}.{domain}.grib2"
        grib_url = f"{base_url}/refs.{date_str}/{cycle_dt.hour:02d}/ensprod/{fn}"
        idx_url = grib_url + ".idx"
        try:
            idx_resp = _http_get_with_retry(session, idx_url, timeout=timeout, retries=2)
        except Exception:
            continue
        if idx_resp.status_code != 200:
            continue

        entries = parse_idx(idx_resp.text)
        selected = _select_refs_entries(entries, prod=prod, fxx=fxx)
        if not selected:
            continue

        groups = _merge_adjacent_ranges(selected)
        for start_b, end_b, items in groups:
            hdr = {"Range": f"bytes={start_b}-" if end_b is None else f"bytes={start_b}-{end_b}"}
            try:
                resp = _http_get_with_retry(session, grib_url, headers=hdr, timeout=timeout, retries=2)
            except Exception as exc:
                logger.warning("REFS range fetch failed %s %s: %s", fn, hdr, exc)
                continue
            if resp.status_code not in (200, 206):
                continue
            blob = resp.content
            for key, item_start, item_end in items:
                rel_start = item_start - start_b
                if item_end == -1:
                    messages[key] = blob[rel_start:]
                else:
                    messages[key] = blob[rel_start : item_end - start_b + 1]
    return messages


def extract_refs_points(
    refs_messages_by_fxx: dict[int, dict[str, bytes]],
    stations: list[Station],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Decode REFS messages into station values (cached weights in RAM by grid shape)."""
    out: dict[str, dict[int, dict[str, Any]]] = {st.icao: {} for st in stations}
    icao_key = tuple(st.icao for st in stations)

    for fxx in sorted(refs_messages_by_fxx.keys()):
        msgs = refs_messages_by_fxx[fxx]
        for st in stations:
            out[st.icao][fxx] = {}
        for var_key, raw in msgs.items():
            try:
                grid, meta = _decode_grib_message(raw)
            except Exception as exc:
                logger.warning("REFS decode error f%02d %s: %s", fxx, var_key, exc)
                continue
            gkey = (meta["ni"], meta["nj"], icao_key)
            st_weights = _GRID_WEIGHT_CACHE.get(gkey)
            if st_weights is None:
                lats, lons, ni, nj = _decode_latlon(raw)
                st_weights = _compute_station_weights(lats, lons, stations, ni, nj)
                _GRID_WEIGHT_CACHE[gkey] = st_weights

            for st in stations:
                sw = st_weights[st.icao]
                if "ceil" in var_key and "mean" in var_key:
                    v = grid[sw["j_near"], sw["i_near"]]
                    out[st.icao][fxx][var_key] = float(v) if (v == v and v < 19500.0) else None
                else:
                    out[st.icao][fxx][var_key] = _interp_idw(grid, sw)
    return out


def fetch_refs_cycle_points(
    cycle_dt: datetime,
    lead_hours: list[int],
    stations: list[Station],
    settings: dict[str, Any],
    max_workers: int | None = None,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Fetch & decode REFS ensprod predictors for one cycle across requested lead hours (<=60)."""
    valid_leads = [h for h in lead_hours if 1 <= h <= REFS_MAX_LEAD]
    if not valid_leads:
        return {st.icao: {} for st in stations}

    workers = max_workers or int(settings["rrfs"].get("max_workers", 6))
    msgs_by_fxx: dict[int, dict[str, bytes]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fetch_refs_hour_messages, cycle_dt, fxx, settings): fxx for fxx in valid_leads}
        for fut in as_completed(futs):
            fxx = futs[fut]
            try:
                msgs_by_fxx[fxx] = fut.result()
            except Exception as exc:
                logger.warning("REFS f%02d failed for %s: %s", fxx, cycle_dt.strftime("%Y%m%d %HZ"), exc)
    return extract_refs_points(msgs_by_fxx, stations)
