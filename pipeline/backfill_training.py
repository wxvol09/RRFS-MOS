"""Resumable historical backfill for true RRFS + REFS + Retro MOS training dataset.

Populates data/archive/mos_training.sqlite with:
  1. Historical routine METAR observations from IEM ASOS (2023-07-01 .. today)
  2. Operational RRFS + REFS ensprod pairs from s3://noaa-rrfs-ops-pds/ (2026-08-12 .. today)
  3. Seasonal RRFSv1 retro runs from s3://noaa-rrfs-pds/retro_output_final/
     (July 2023 summer, Jan-Feb 2024 winter, May 2024 spring)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import socket
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
import urllib3.util.connection as urllib3_cn

from .config import Station, load_settings, load_stations
from .extract_points import _compute_station_weights, _decode_grib_message, _decode_latlon, _interp_idw
from .fetch_refs import fetch_refs_cycle_points
from .fetch_rrfs import IdxEntry, _http_get_with_retry, _merge_adjacent_ranges, parse_idx

logger = logging.getLogger("backfill_training")

TRAIN_LEAD_HOURS_OPS = list(range(6, 61, 6)) + [72]
TRAIN_LEAD_HOURS_RETRO = list(range(6, 61, 6)) + [72]

# Compact RRFS predictor set for training (covers all MAV elements + diagnostics).
RRFS_CORE_INSTANT: dict[str, str] = {
    "tmp_2m": r":TMP:2 m above ground:{f} hour fcst:",
    "dpt_2m": r":DPT:2 m above ground:{f} hour fcst:",
    "rh_2m": r":RH:2 m above ground:{f} hour fcst:",
    "ugrd_10m": r":UGRD:10 m above ground:{f} hour fcst:",
    "vgrd_10m": r":VGRD:10 m above ground:{f} hour fcst:",
    "gust": r":GUST:surface:{f} hour fcst:",
    "tcdc": r":TCDC:entire atmosphere \(considered as a single layer\):{f} hour fcst:",
    "ceiling": r":HGT:cloud ceiling:{f} hour fcst:",
    "vis": r":VIS:surface:{f} hour fcst:",
    "refc": r":REFC:entire atmosphere \(considered as a single layer\):{f} hour fcst:",
    "cape": r":CAPE:surface:{f} hour fcst:",
    "crain": r":CRAIN:surface:{f} hour fcst:",
    "csnow": r":CSNOW:surface:{f} hour fcst:",
    "cfrzr": r":CFRZR:surface:{f} hour fcst:",
    "cicep": r":CICEP:surface:{f} hour fcst:",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS iem_metar (
    icao         TEXT NOT NULL,
    valid_utc    TEXT NOT NULL,
    tmpf         REAL,
    dwpf         REAL,
    relh         REAL,
    drct         REAL,
    sknt         REAL,
    gust         REAL,
    p01i         REAL,
    vsby         REAL,
    skyc1        TEXT,
    skyc2        TEXT,
    skyc3        TEXT,
    skyc4        TEXT,
    skyl1        REAL,
    skyl2        REAL,
    skyl3        REAL,
    skyl4        REAL,
    wxcodes      TEXT,
    cover_max    TEXT,
    ceiling_ft   REAL,
    PRIMARY KEY (icao, valid_utc)
);

CREATE TABLE IF NOT EXISTS training_cycles (
    dataset      TEXT NOT NULL,
    cycle_utc    TEXT NOT NULL,
    has_rrfs     INTEGER NOT NULL DEFAULT 0,
    has_refs     INTEGER NOT NULL DEFAULT 0,
    completed_at TEXT NOT NULL,
    PRIMARY KEY (dataset, cycle_utc)
);

CREATE TABLE IF NOT EXISTS training_samples (
    dataset      TEXT NOT NULL,
    cycle_utc    TEXT NOT NULL,
    icao         TEXT NOT NULL,
    lead_hr      INTEGER NOT NULL,
    valid_utc    TEXT NOT NULL,
    features_json TEXT NOT NULL,
    PRIMARY KEY (dataset, cycle_utc, icao, lead_hr)
);

CREATE INDEX IF NOT EXISTS idx_ts_icao_valid ON training_samples (icao, valid_utc);
CREATE INDEX IF NOT EXISTS idx_iem_icao_valid ON iem_metar (icao, valid_utc);
"""

_GRID_CACHE: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}
_ELEV_CACHE: dict[str, dict[str, float]] = {}

COVER_RANK = {"CLR": 0, "SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 4}


def _open_db(archive_dir: Path) -> sqlite3.Connection:
    archive_dir.mkdir(parents=True, exist_ok=True)
    db_path = archive_dir / "mos_training.sqlite"
    conn = sqlite3.connect(db_path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.executescript(SCHEMA_SQL)
    return conn


def _parse_float(val: str) -> float | None:
    s = (val or "").strip()
    if not s or s.upper() in ("M", "NA", "NONE", "NAN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _derive_cover_and_ceiling(row: dict[str, str]) -> tuple[str | None, float | None]:
    max_rank = -1
    best_cov: str | None = None
    ceil_ft: float | None = None
    for idx in (1, 2, 3, 4):
        cov = (row.get(f"skyc{idx}") or "").strip().upper()
        lvl = _parse_float(row.get(f"skyl{idx}", ""))
        if not cov or cov == "M":
            continue
        rank = COVER_RANK.get(cov, -1)
        if rank > max_rank:
            max_rank = rank
            best_cov = cov
        if cov in ("BKN", "OVC", "VV") and lvl is not None:
            ceil_ft = lvl if ceil_ft is None else min(ceil_ft, lvl)
    return best_cov, ceil_ft


def backfill_iem_metars(conn: sqlite3.Connection, stations: list[Station], start_date: str, end_date: str) -> int:
    """Fetch historical and incremental routine ASOS/METAR observations from IEM (IPv4-safe).

    Window logic:
      1. Closed retro window (`2023-07-01` -> `2024-06-05`): skipped once each station has >= 3000 rows.
      2. Open ops window (`2026-08-10` -> `end_date`): if a station is missing (< 2800 rows), fetches
         from `2026-08-10`; otherwise incrementally resumes from 2 days before the oldest station's
         latest stored `valid_utc` up through `end_date + 1 day` (exclusive) so monthly retrains
         ALWAYS pull newly observed METARs!
    """
    del start_date
    id_to_icao = {s.icao[1:]: s.icao for s in stations}

    target_windows = [("2023-07-01", "2024-06-05"), ("2026-08-10", end_date)]
    # Force IPv4 for IEM to avoid Windows WinError 10051 on unreachable IPv6 DNS records.
    orig_gai = urllib3_cn.allowed_gai_family
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
    try:
        total_written = 0
        for w_start, w_end in target_windows:
            missing_ids = []
            fetch_start = w_start
            if w_start == "2023-07-01":
                for st in stations:
                    sid = st.icao[1:] if len(st.icao) == 4 and st.icao.startswith("K") else st.icao
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM iem_metar WHERE icao = ? AND valid_utc >= ? AND valid_utc <= ?",
                        (st.icao, f"{w_start}T00:00:00Z", f"{w_end}T23:59:59Z"),
                    ).fetchone()[0]
                    if cnt < 3000:
                        missing_ids.append(sid)
            else:
                # Open ops window: check both completeness and freshness (MAX(valid_utc)) per station.
                full_needed = False
                oldest_max_dt: datetime | None = None
                for st in stations:
                    sid = st.icao[1:] if len(st.icao) == 4 and st.icao.startswith("K") else st.icao
                    cnt, max_v = conn.execute(
                        "SELECT COUNT(*), MAX(valid_utc) FROM iem_metar WHERE icao = ? AND valid_utc >= ?",
                        (st.icao, f"{w_start}T00:00:00Z"),
                    ).fetchone()
                    if cnt < 2800 or not max_v:
                        full_needed = True
                        missing_ids.append(sid)
                    elif max_v[:10] < w_end:
                        missing_ids.append(sid)
                        m_dt = datetime.strptime(max_v[:10], "%Y-%m-%d")
                        oldest_max_dt = m_dt if oldest_max_dt is None else min(oldest_max_dt, m_dt)
                if not full_needed and oldest_max_dt is not None:
                    # Overlap by 2 days so no boundary observations or late ASOS updates are missed.
                    resume_dt = oldest_max_dt - timedelta(days=2)
                    floor_dt = datetime.strptime(w_start, "%Y-%m-%d")
                    fetch_start = max(resume_dt, floor_dt).strftime("%Y-%m-%d")
                    logger.info("Incremental IEM ops METAR update: %s -> %s for %s", fetch_start, w_end, missing_ids)
            if not missing_ids:
                logger.info("IEM window %s -> %s already up to date for all requested stations.", w_start, w_end)
                continue
            cur = datetime.strptime(fetch_start, "%Y-%m-%d")
            e_dt = datetime.strptime(w_end, "%Y-%m-%d") + timedelta(days=1)
            params: list[tuple[str, str]] = [("station", sid) for sid in missing_ids]
            params.extend(
                [
                    ("data", "tmpf,dwpf,relh,drct,sknt,gust,p01i,vsby,skyc1,skyc2,skyc3,skyc4,skyl1,skyl2,skyl3,skyl4,wxcodes"),
                    ("year1", str(cur.year)),
                    ("month1", str(cur.month)),
                    ("day1", str(cur.day)),
                    ("year2", str(e_dt.year)),
                    ("month2", str(e_dt.month)),
                    ("day2", str(e_dt.day)),
                    ("tz", "UTC"),
                    ("format", "onlycomma"),
                    ("latlon", "no"),
                    ("elev", "no"),
                    ("missing", "M"),
                    ("trace", "0.0001"),
                    ("direct", "no"),
                    ("report_type", "3"),  # Routine hourly ASOS/METAR (:53)
                ]
            )
            logger.info("Fetching IEM ASOS %s -> %s for %s", w_start, w_end, missing_ids)
            r = None
            for attempt in range(1, 5):
                try:
                    r = requests.get("http://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=params, timeout=90)
                    if r.status_code == 200:
                        break
                    logger.warning("IEM HTTP %d (attempt %d), sleeping...", r.status_code, attempt)
                except Exception as exc:
                    logger.warning("IEM error (attempt %d): %s", attempt, exc)
                time.sleep(3.0 * attempt)
            if r is None or r.status_code != 200:
                raise RuntimeError(f"Failed fetching IEM ASOS window {w_start} -> {w_end}")

            reader = csv.DictReader(io.StringIO(r.text))
            batch = []
            for row in reader:
                raw_st = (row.get("station") or "").strip().upper()
                icao = id_to_icao.get(raw_st, f"K{raw_st}" if len(raw_st) == 3 else raw_st)
                valid_raw = (row.get("valid") or "").strip()
                if not valid_raw:
                    continue
                valid_utc = valid_raw.replace(" ", "T") + ":00Z" if len(valid_raw) == 16 else valid_raw
                cov_max, ceil_ft = _derive_cover_and_ceiling(row)
                wxc = (row.get("wxcodes") or "").strip()
                batch.append(
                    (
                        icao,
                        valid_utc,
                        _parse_float(row.get("tmpf", "")),
                        _parse_float(row.get("dwpf", "")),
                        _parse_float(row.get("relh", "")),
                        _parse_float(row.get("drct", "")),
                        _parse_float(row.get("sknt", "")),
                        _parse_float(row.get("gust", "")),
                        _parse_float(row.get("p01i", "")),
                        _parse_float(row.get("vsby", "")),
                        (row.get("skyc1") or "").strip() or None,
                        (row.get("skyc2") or "").strip() or None,
                        (row.get("skyc3") or "").strip() or None,
                        (row.get("skyc4") or "").strip() or None,
                        _parse_float(row.get("skyl1", "")),
                        _parse_float(row.get("skyl2", "")),
                        _parse_float(row.get("skyl3", "")),
                        _parse_float(row.get("skyl4", "")),
                        None if wxc in ("", "M") else wxc,
                        cov_max,
                        ceil_ft,
                    )
                )
            conn.executemany("INSERT OR REPLACE INTO iem_metar VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
            conn.commit()
            total_written += len(batch)
            logger.info("Stored %d METAR rows for %s -> %s", len(batch), w_start, w_end)
            time.sleep(2.0)
        return total_written
    finally:
        urllib3_cn.allowed_gai_family = orig_gai


def _cum_regex(var_level: str, fxx: int) -> str:
    if fxx % 24 == 0:
        return rf":{re.escape(var_level)}:0-{fxx // 24} day acc fcst:"
    return rf":{re.escape(var_level)}:0-{fxx} hour acc fcst:"


def _fetch_rrfs_core_hour(
    grib_url: str,
    fxx: int,
    include_elev: bool,
    timeout: int = 30,
) -> dict[str, bytes]:
    session = requests.Session()
    idx_resp = _http_get_with_retry(session, grib_url + ".idx", timeout=timeout, retries=2)
    if idx_resp.status_code != 200:
        return {}
    entries = parse_idx(idx_resp.text)
    selected: dict[str, IdxEntry] = {}
    for key, pat in RRFS_CORE_INSTANT.items():
        rx = re.compile(pat.format(f=fxx))
        for e in entries:
            if rx.search(e.line):
                selected[key] = e
                break
    for key, vl in (("apcp_cum", "APCP:surface"), ("asnow_cum", "ASNOW:surface")):
        rx = re.compile(_cum_regex(vl, fxx))
        for e in entries:
            if rx.search(e.line):
                selected[key] = e
                break
    if include_elev:
        rx = re.compile(rf":HGT:surface:{fxx} hour fcst:")
        for e in entries:
            if rx.search(e.line):
                selected["hgt_sfc"] = e
                break
    if "tmp_2m" not in selected:
        return {}

    groups = _merge_adjacent_ranges(selected)
    out: dict[str, bytes] = {}
    for start_b, end_b, items in groups:
        hdr = {"Range": f"bytes={start_b}-" if end_b is None else f"bytes={start_b}-{end_b}"}
        resp = _http_get_with_retry(session, grib_url, headers=hdr, timeout=timeout, retries=2)
        if resp.status_code not in (200, 206):
            continue
        blob = resp.content
        for key, item_start, item_end in items:
            rel_start = item_start - start_b
            out[key] = blob[rel_start:] if item_end == -1 else blob[rel_start : item_end - start_b + 1]
    return out


def _extract_rrfs_core_points(
    msgs_by_fxx: dict[int, dict[str, bytes]],
    stations: list[Station],
    cache_tag: str,
) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {st.icao: {} for st in stations}
    for fxx in sorted(msgs_by_fxx.keys()):
        msgs = msgs_by_fxx[fxx]
        if not msgs:
            continue
        for st in stations:
            out[st.icao][fxx] = {}
        for var_key, raw in msgs.items():
            try:
                grid, meta = _decode_grib_message(raw)
            except Exception:
                continue
            ckey = (cache_tag, meta["ni"], meta["nj"])
            sw_map = _GRID_CACHE.get(ckey)
            if sw_map is None:
                lats, lons, ni, nj = _decode_latlon(raw)
                sw_map = _compute_station_weights(lats, lons, stations, ni, nj)
                _GRID_CACHE[ckey] = sw_map

            if var_key == "hgt_sfc":
                elevs = _ELEV_CACHE.setdefault(cache_tag, {})
                for st in stations:
                    sw = sw_map[st.icao]
                    elevs[st.icao] = float(grid[sw["j_near"], sw["i_near"]])
                continue

            for st in stations:
                sw = sw_map[st.icao]
                jn, in_ = sw["j_near"], sw["i_near"]
                rec = out[st.icao][fxx]
                if var_key in ("crain", "csnow", "cfrzr", "cicep"):
                    patch = grid[max(0, jn - 2) : jn + 3, max(0, in_ - 2) : in_ + 3]
                    valid = patch[np.isfinite(patch)]
                    rec[var_key] = float(grid[jn, in_]) if np.isfinite(grid[jn, in_]) else 0.0
                    rec[f"{var_key}_nbhd"] = float(np.mean(valid > 0.5)) if valid.size else 0.0
                elif var_key == "ceiling":
                    v = grid[jn, in_]
                    rec[var_key] = float(v) if (np.isfinite(v) and v < 19500.0) else None
                else:
                    rec[var_key] = _interp_idw(grid, sw)
                    if var_key == "apcp_cum":
                        patch = grid[max(0, jn - 2) : jn + 3, max(0, in_ - 2) : in_ + 3]
                        valid = patch[np.isfinite(patch)]
                        rec["apcp_cum_nbhd_max"] = float(np.max(valid)) if valid.size else None
                        rec["apcp_cum_nbhd_mean"] = float(np.mean(valid)) if valid.size else None

    elevs = _ELEV_CACHE.get(cache_tag, {})
    for st in stations:
        ge = elevs.get(st.icao)
        for fxx in out[st.icao]:
            out[st.icao][fxx]["grid_elev_m"] = ge
            out[st.icao][fxx]["station_elev_m"] = st.elev_m
    return out


def _compute_period_apcp(rrfs_by_fxx: dict[int, dict[str, Any]], fxx: int) -> None:
    """Attach 6-hr and 12-hr incremental APCP/ASNOW directly to each lead record."""
    rec = rrfs_by_fxx.get(fxx)
    if not rec:
        return
    for src, dst6, dst12 in (
        ("apcp_cum", "apcp6_mm", "apcp12_mm"),
        ("apcp_cum_nbhd_mean", "apcp6_nbhd_mean_mm", None),
        ("apcp_cum_nbhd_max", "apcp6_nbhd_max_mm", None),
        ("asnow_cum", "asnow6_m", None),
    ):
        cur = rec.get(src)
        if cur is None:
            continue
        if fxx == 6:
            rec[dst6] = max(0.0, float(cur))
        else:
            prev = rrfs_by_fxx.get(fxx - 6, {}).get(src)
            if prev is not None:
                rec[dst6] = max(0.0, float(cur) - float(prev))
        if dst12 is not None and fxx >= 12:
            if fxx == 12:
                rec[dst12] = max(0.0, float(cur))
            else:
                prev12 = rrfs_by_fxx.get(fxx - 12, {}).get(src)
                if prev12 is not None:
                    rec[dst12] = max(0.0, float(cur) - float(prev12))


def _list_s3_prefixes(base_url: str, prefix: str) -> list[str]:
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: list[str] = []
    tok = None
    while True:
        params: dict[str, Any] = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": 1000}
        if tok:
            params["continuation-token"] = tok
        r = requests.get(base_url, params=params, timeout=20)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        out.extend([e.text for e in root.findall(".//s:CommonPrefixes/s:Prefix", ns) if e.text])
        t = root.find(".//s:NextContinuationToken", ns)
        if t is None:
            break
        tok = t.text
    return out


def _process_ops_cycle(
    cycle_dt: datetime,
    stations: list[Station],
    settings: dict[str, Any],
    include_refs: bool,
    max_workers: int,
) -> tuple[bool, bool, list[tuple[str, str, str, int, str, str]]]:
    base_url = settings["rrfs"]["s3_base_url"].rstrip("/")
    date_str = cycle_dt.strftime("%Y%m%d")
    cy = cycle_dt.hour
    need_elev = "ops_rrfs" not in _ELEV_CACHE

    msgs_by_fxx: dict[int, dict[str, bytes]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for i, fxx in enumerate(TRAIN_LEAD_HOURS_OPS):
            url = f"{base_url}/rrfs.{date_str}/{cy:02d}/rrfs.t{cy:02d}z.2dfld.3km.f{fxx:03d}.conus.grib2"
            futs[pool.submit(_fetch_rrfs_core_hour, url, fxx, need_elev and i == 0)] = fxx
        for fut in as_completed(futs):
            fxx = futs[fut]
            try:
                res = fut.result()
                if res:
                    msgs_by_fxx[fxx] = res
            except Exception as exc:
                logger.warning("ops RRFS %s f%03d error: %s", cycle_dt.strftime("%Y%m%d %HZ"), fxx, exc)

    has_rrfs = len(msgs_by_fxx) >= 6
    if not has_rrfs:
        return False, False, []

    rrfs_pts = _extract_rrfs_core_points(msgs_by_fxx, stations, cache_tag="ops_rrfs")
    refs_pts: dict[str, dict[int, dict[str, Any]]] = {s.icao: {} for s in stations}
    has_refs = False
    if include_refs:
        refs_leads = [h for h in TRAIN_LEAD_HOURS_OPS if h <= 60]
        refs_pts = fetch_refs_cycle_points(cycle_dt, refs_leads, stations, settings, max_workers=max_workers)
        has_refs = any(bool(refs_pts[s.icao].get(h)) for s in stations for h in refs_leads)

    cycle_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[tuple[str, str, str, int, str, str]] = []
    for st in stations:
        for fxx in sorted(rrfs_pts[st.icao].keys()):
            _compute_period_apcp(rrfs_pts[st.icao], fxx)
        for fxx, rec in sorted(rrfs_pts[st.icao].items()):
            if "tmp_2m" not in rec or rec["tmp_2m"] is None:
                continue
            r_rec = refs_pts.get(st.icao, {}).get(fxx, {})
            merged = dict(rec)
            merged.update(r_rec)
            valid_iso = (cycle_dt + timedelta(hours=fxx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append(("ops", cycle_iso, st.icao, fxx, valid_iso, json.dumps(merged)))
    return has_rrfs, has_refs, rows


def _process_retro_cycle(
    season: str,
    date_str: str,
    cy: int,
    stations: list[Station],
    max_workers: int,
) -> tuple[bool, list[tuple[str, str, str, int, str, str]]]:
    base_url = "https://noaa-rrfs-pds.s3.amazonaws.com"
    cycle_dt = datetime.strptime(f"{date_str} {cy:02d}", "%Y%m%d %H").replace(tzinfo=timezone.utc)
    need_elev = f"retro_{season}" not in _ELEV_CACHE

    msgs_by_fxx: dict[int, dict[str, bytes]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for i, fxx in enumerate(TRAIN_LEAD_HOURS_RETRO):
            url = f"{base_url}/retro_output_final/{season}/rrfs.{date_str}/{cy:02d}/rrfs.t{cy:02d}z.prslev.f{fxx:03d}.conus.grib2"
            futs[pool.submit(_fetch_rrfs_core_hour, url, fxx, need_elev and i == 0)] = fxx
        for fut in as_completed(futs):
            fxx = futs[fut]
            try:
                res = fut.result()
                if res:
                    msgs_by_fxx[fxx] = res
            except Exception as exc:
                logger.warning("retro %s %s %02dZ f%03d error: %s", season, date_str, cy, fxx, exc)

    if len(msgs_by_fxx) < 6:
        return False, []

    rrfs_pts = _extract_rrfs_core_points(msgs_by_fxx, stations, cache_tag=f"retro_{season}")
    cycle_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[tuple[str, str, str, int, str, str]] = []
    for st in stations:
        for fxx in sorted(rrfs_pts[st.icao].keys()):
            _compute_period_apcp(rrfs_pts[st.icao], fxx)
        for fxx, rec in sorted(rrfs_pts[st.icao].items()):
            if "tmp_2m" not in rec or rec["tmp_2m"] is None:
                continue
            valid_iso = (cycle_dt + timedelta(hours=fxx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append((f"retro_{season}", cycle_iso, st.icao, fxx, valid_iso, json.dumps(rec)))
    return True, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill RRFS, REFS, Retro, and METAR training dataset.")
    parser.add_argument("--ops-cycles", default="12", help="Comma-separated UTC cycles for ops (e.g. '12' or '0,12').")
    parser.add_argument("--ops-stride", type=int, default=1, help="Take every Nth ops day (default 1 = all 134 days).")
    parser.add_argument("--ops-max-days", type=int, default=0, help="Optional cap on ops days for benchmarking (0=all).")
    parser.add_argument("--retro-stride", type=int, default=1, help="Take every Nth retro day (default 1 = all 93 days).")
    parser.add_argument("--skip-ops", action="store_true")
    parser.add_argument("--skip-retro", action="store_true")
    parser.add_argument("--skip-refs", action="store_true")
    parser.add_argument("--skip-metar", action="store_true")
    parser.add_argument("--stations", help="Comma-separated ICAO subset (default: all configured stations).")
    parser.add_argument("--workers", type=int, default=10, help="Parallel range requests per cycle.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    settings = load_settings()
    only = [s.strip() for s in args.stations.split(",")] if args.stations else None
    stations = load_stations(only=only)
    archive_dir = Path(settings["paths"]["archive_dir"])
    conn = _open_db(archive_dir)

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_metar:
        backfill_iem_metars(conn, stations, start_date="2023-07-01", end_date=today_str)

    # Track cycles already completed FOR ALL requested stations (so adding a new station backfills cleanly!).
    if only and len(stations) == 1:
        st_icao = stations[0].icao
        done_cycles = {
            (r[0], r[1])
            for r in conn.execute("SELECT DISTINCT dataset, cycle_utc FROM training_samples WHERE icao = ?", (st_icao,)).fetchall()
        }
        # Also skip cycles already confirmed unavailable (has_rrfs=0).
        done_cycles.update(
            (r[0], r[1])
            for r in conn.execute("SELECT dataset, cycle_utc FROM training_cycles WHERE has_rrfs = 0").fetchall()
        )
    else:
        done_cycles = {
            (r[0], r[1])
            for r in conn.execute("SELECT dataset, cycle_utc FROM training_cycles").fetchall()
        }

    if not args.skip_ops:
        ops_base = settings["rrfs"]["s3_base_url"].rstrip("/")
        ops_prefs = _list_s3_prefixes(ops_base, "rrfs.")
        ops_dates = sorted(p.replace("rrfs.", "").strip("/") for p in ops_prefs if re.match(r"rrfs\.\d{8}/$", p))
        ops_dates = ops_dates[:: max(1, args.ops_stride)]
        if args.ops_max_days > 0:
            ops_dates = ops_dates[: args.ops_max_days]
        cycles = [int(c.strip()) for c in args.ops_cycles.split(",") if c.strip()]

        todo = []
        for ds in ops_dates:
            for cy in cycles:
                cdt = datetime.strptime(f"{ds} {cy:02d}", "%Y%m%d %H").replace(tzinfo=timezone.utc)
                if ("ops", cdt.strftime("%Y-%m-%dT%H:%M:%SZ")) not in done_cycles:
                    todo.append(cdt)

        logger.info("Ops backfill queue: %d cycle(s) remaining (include_refs=%s)", len(todo), not args.skip_refs)
        t_start = time.perf_counter()
        for idx, cdt in enumerate(todo, 1):
            t0 = time.perf_counter()
            has_rrfs, has_refs, rows = _process_ops_cycle(cdt, stations, settings, include_refs=not args.skip_refs, max_workers=args.workers)
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if rows:
                conn.executemany("INSERT OR REPLACE INTO training_samples VALUES (?,?,?,?,?,?)", rows)
            conn.execute(
                "INSERT OR REPLACE INTO training_cycles VALUES (?,?,?,?,?)",
                ("ops", cdt.strftime("%Y-%m-%dT%H:%M:%SZ"), int(has_rrfs), int(has_refs), now_iso),
            )
            conn.commit()
            elapsed = time.perf_counter() - t_start
            avg = elapsed / idx
            eta_min = (avg * (len(todo) - idx)) / 60.0
            logger.info(
                "[OPS %d/%d] %s rrfs=%d refs=%d rows=%d (%.1fs, ETA %.1f min)",
                idx, len(todo), cdt.strftime("%Y-%m-%d %HZ"), int(has_rrfs), int(has_refs), len(rows),
                time.perf_counter() - t0, eta_min,
            )

    if not args.skip_retro:
        retro_base = "https://noaa-rrfs-pds.s3.amazonaws.com"
        season_cycles = {"winter": 12, "spring": 12, "summer": 18}
        retro_todo = []
        for season, cy in season_cycles.items():
            prefs = _list_s3_prefixes(retro_base, f"retro_output_final/{season}/")
            dates = sorted(p.split("/")[-2].replace("rrfs.", "") for p in prefs if "rrfs." in p)
            dates = dates[:: max(1, args.retro_stride)]
            for ds in dates:
                cdt = datetime.strptime(f"{ds} {cy:02d}", "%Y%m%d %H").replace(tzinfo=timezone.utc)
                if (f"retro_{season}", cdt.strftime("%Y-%m-%dT%H:%M:%SZ")) not in done_cycles:
                    retro_todo.append((season, ds, cy, cdt))

        logger.info("Retro backfill queue: %d cycle(s) remaining", len(retro_todo))
        t_start = time.perf_counter()
        for idx, (season, ds, cy, cdt) in enumerate(retro_todo, 1):
            t0 = time.perf_counter()
            ok, rows = _process_retro_cycle(season, ds, cy, stations, max_workers=args.workers)
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if rows:
                conn.executemany("INSERT OR REPLACE INTO training_samples VALUES (?,?,?,?,?,?)", rows)
            conn.execute(
                "INSERT OR REPLACE INTO training_cycles VALUES (?,?,?,?,?)",
                (f"retro_{season}", cdt.strftime("%Y-%m-%dT%H:%M:%SZ"), int(ok), 0, now_iso),
            )
            conn.commit()
            elapsed = time.perf_counter() - t_start
            avg = elapsed / idx
            eta_min = (avg * (len(retro_todo) - idx)) / 60.0
            logger.info(
                "[RETRO %d/%d] %s %s %02dZ ok=%d rows=%d (%.1fs, ETA %.1f min)",
                idx, len(retro_todo), season, ds, cy, int(ok), len(rows),
                time.perf_counter() - t0, eta_min,
            )

    summary = conn.execute(
        "SELECT dataset, COUNT(DISTINCT cycle_utc), COUNT(*) FROM training_samples GROUP BY dataset"
    ).fetchall()
    obs_cnt = conn.execute("SELECT COUNT(*) FROM iem_metar").fetchone()[0]
    logger.info("Backfill complete | METAR rows=%d | samples=%s", obs_cnt, summary)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
