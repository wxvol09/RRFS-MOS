"""Direct AWS S3 / NOMADS .idx byte-range fetcher for operational RRFSv1 GRIB2 files.

How it avoids downloading full multi-hundred-MB GRIB2 files:
  1. Fetches each hour's small `.idx` inventory file.
  2. Regex-matches only the fields needed for MAV (`INSTANT_PATTERNS`, `CUMULATIVE_VARS`).
  3. Merges contiguous/nearby byte ranges (gap <= 64 KB) into batched HTTP `Range` requests.

Troubleshooting:
  - NOMADS throttles concurrent bursts with `HTTP 302`/`429`/`503`; `fetch_cycle_messages`
    caps NOMADS workers at 2 (vs. 6 on S3), backs off exponentially (4 attempts up to 20s),
    and falls back per-hour to the alternate source (`nomads` <-> `s3`) via `_fetch_hour_with_fallback`.
  - Exact 24-hr multiples (`f024`, `f048`, `f072`) are labeled `0-1 day`, `0-2 day`, `0-3 day
    acc fcst` rather than `0-24 hour` — see `_cumulative_label_regex`.
"""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)

# Standard GFS MOS (MAV) lead hours: 3-hourly from f006..f060, then 6-hourly f066, f072 (21 columns).
MAV_LEAD_HOURS: list[int] = list(range(6, 61, 3)) + [66, 72]

# Regex patterns to match exact messages in rrfs.tCCz.2dfld.3km.fFFF.conus.grib2.idx.
# Instantaneous fields use placeholder `{f}` for forecast hour.
INSTANT_PATTERNS: dict[str, str] = {
    "tmp_2m": r":TMP:2 m above ground:{f} hour fcst:",
    "dpt_2m": r":DPT:2 m above ground:{f} hour fcst:",
    "rh_2m": r":RH:2 m above ground:{f} hour fcst:",
    "ugrd_10m": r":UGRD:10 m above ground:{f} hour fcst:",
    "vgrd_10m": r":VGRD:10 m above ground:{f} hour fcst:",
    "gust": r":GUST:surface:{f} hour fcst:",
    "tcdc": r":TCDC:entire atmosphere \(considered as a single layer\):{f} hour fcst:",
    "lcdc": r":LCDC:low cloud layer:{f} hour fcst:",
    "mcdc": r":MCDC:middle cloud layer:{f} hour fcst:",
    "hcdc": r":HCDC:high cloud layer:{f} hour fcst:",
    "ceiling": r":HGT:cloud ceiling:{f} hour fcst:",
    "vis": r":VIS:surface:{f} hour fcst:",
    "prate": r":PRATE:surface:{f} hour fcst:",
    "refc": r":REFC:entire atmosphere \(considered as a single layer\):{f} hour fcst:",
    "cape": r":CAPE:surface:{f} hour fcst:",
    "csnow": r":CSNOW:surface:{f} hour fcst:",
    "cicep": r":CICEP:surface:{f} hour fcst:",
    "cfrzr": r":CFRZR:surface:{f} hour fcst:",
    "crain": r":CRAIN:surface:{f} hour fcst:",
    "tmax_1h": r":TMAX:2 m above ground:{fm1}-{f} hour max fcst:",
    "tmin_1h": r":TMIN:2 m above ground:{fm1}-{f} hour min fcst:",
    "ltng_1h": r":LTNG:entire atmosphere:{fm1}-{f} hour max fcst:",
}

# Cumulative fields from f000; RRFS formats exact multiples of 24h as "0-1 day", "0-2 day", "0-3 day".
CUMULATIVE_VARS: dict[str, str] = {
    "apcp_cum": "APCP:surface",
    "asnow_cum": "ASNOW:surface",
}

TERRAIN_PATTERN = r":HGT:surface:{f} hour fcst:"


@dataclass(frozen=True)
class IdxEntry:
    msg_num: int
    start_byte: int
    end_byte: int | None
    line: str

    @property
    def range_header(self) -> str:
        if self.end_byte is None:
            return f"bytes={self.start_byte}-"
        return f"bytes={self.start_byte}-{self.end_byte}"


def _build_filename(cycle_hour: int, fxx: int, product: str, res: str, domain: str) -> str:
    return f"rrfs.t{cycle_hour:02d}z.{product}.{res}.f{fxx:03d}.{domain}.grib2"


def _cumulative_label_regex(var_level: str, fxx: int) -> str:
    if fxx % 24 == 0:
        days = fxx // 24
        return rf":{re.escape(var_level)}:0-{days} day acc fcst:"
    return rf":{re.escape(var_level)}:0-{fxx} hour acc fcst:"


def parse_idx(idx_text: str) -> list[IdxEntry]:
    raw_lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    parsed: list[tuple[int, int, str]] = []
    for ln in raw_lines:
        parts = ln.split(":")
        if len(parts) < 3:
            continue
        try:
            msg_num = int(parts[0])
            start_byte = int(parts[1])
        except ValueError:
            continue
        parsed.append((msg_num, start_byte, ln))

    entries: list[IdxEntry] = []
    for i, (msg_num, start_byte, ln) in enumerate(parsed):
        end_byte = parsed[i + 1][1] - 1 if i + 1 < len(parsed) else None
        entries.append(IdxEntry(msg_num=msg_num, start_byte=start_byte, end_byte=end_byte, line=ln))
    return entries


def _http_get_with_retry(
    session: requests.Session,
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    retries: int = 4,
) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (200, 206):
                return resp
            if resp.status_code == 404:
                return resp
            loc = resp.headers.get("Location")
            extra = f" -> {loc}" if loc else ""
            last_err = RuntimeError(f"HTTP {resp.status_code}{extra} for {url}")
            if attempt < retries:
                # NOMADS throttles bursts with HTTP 302/429/503; use longer exponential backoff.
                delay = min(20.0, 2.5 * (2 ** (attempt - 1))) if resp.status_code in (302, 429, 500, 502, 503, 504) else 1.5 * attempt
                logger.warning("Retrying %s in %.1fs after %s (%d/%d)", url, delay, last_err, attempt, retries)
                time.sleep(delay)
                continue
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            if attempt < retries:
                delay = 1.5 * attempt
                time.sleep(delay)
                continue
    raise RuntimeError(f"Failed GET {url} after {retries} attempts: {last_err}")


def discover_latest_cycle(settings: dict[str, Any], max_lookback_hours: int = 48) -> tuple[datetime, str]:
    """Find the most recent complete main RRFS cycle (00/06/12/18 UTC) whose f072.idx exists.

    Returns (cycle_dt_utc, source_name) where source_name is 's3' or 'nomads'.
    """
    rrfs_cfg = settings["rrfs"]
    s3_base = rrfs_cfg["s3_base_url"].rstrip("/")
    nomads_base = rrfs_cfg["nomads_base_url"].rstrip("/")
    main_cycles = set(rrfs_cfg.get("main_cycles_utc", [0, 6, 12, 18]))
    product = rrfs_cfg.get("product", "2dfld")
    res = rrfs_cfg.get("resolution", "3km")
    domain = rrfs_cfg.get("domain", "conus")
    timeout = int(rrfs_cfg.get("request_timeout_s", 30))

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    session = requests.Session()

    for hours_ago in range(0, max_lookback_hours + 1):
        cand = now - timedelta(hours=hours_ago)
        if cand.hour not in main_cycles:
            continue
        date_str = cand.strftime("%Y%m%d")
        fn = _build_filename(cand.hour, 72, product, res, domain) + ".idx"
        for src_name, base_url in (("s3", s3_base), ("nomads", nomads_base)):
            url = f"{base_url}/rrfs.{date_str}/{cand.hour:02d}/{fn}"
            try:
                resp = session.head(url, timeout=min(timeout, 10))
                if resp.status_code == 200:
                    logger.info("Discovered latest complete RRFS cycle: %s (%s)", cand.strftime("%Y-%m-%d %HZ"), src_name)
                    return cand, src_name
            except requests.RequestException:
                continue

    raise RuntimeError(f"No complete RRFS main cycle (f072.idx) found within last {max_lookback_hours} hours.")


def list_available_s3_dates(s3_base_url: str, max_keys: int = 20) -> list[str]:
    """Utility for diagnostics/testing: list sample rrfs.YYYYMMDD prefixes on S3."""
    r = requests.get(
        s3_base_url,
        params={"list-type": "2", "prefix": "rrfs.", "delimiter": "/", "max-keys": max_keys},
        timeout=15,
    )
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [el.text for el in root.findall(".//s:CommonPrefixes/s:Prefix", ns) if el.text]


def _select_entries(entries: list[IdxEntry], fxx: int, include_terrain: bool) -> dict[str, IdxEntry]:
    selected: dict[str, IdxEntry] = {}
    fm1 = max(fxx - 1, 0)

    for key, pat_tmpl in INSTANT_PATTERNS.items():
        regex = re.compile(pat_tmpl.format(f=fxx, fm1=fm1))
        for entry in entries:
            if regex.search(entry.line):
                selected[key] = entry
                break

    for key, var_level in CUMULATIVE_VARS.items():
        regex = re.compile(_cumulative_label_regex(var_level, fxx))
        for entry in entries:
            if regex.search(entry.line):
                selected[key] = entry
                break

    if include_terrain:
        regex = re.compile(TERRAIN_PATTERN.format(f=fxx))
        for entry in entries:
            if regex.search(entry.line):
                selected["hgt_sfc"] = entry
                break

    return selected


def _merge_adjacent_ranges(selected: dict[str, IdxEntry]) -> list[tuple[int, int | None, list[tuple[str, int, int]]]]:
    """Group nearby byte ranges to cut HTTP request count while preserving exact message boundaries."""
    ordered = sorted(selected.items(), key=lambda kv: kv[1].start_byte)
    groups: list[tuple[int, int | None, list[tuple[str, int, int]]]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_items: list[tuple[str, int, int]] = []

    for key, entry in ordered:
        if entry.end_byte is None:
            if cur_start is not None:
                groups.append((cur_start, cur_end, cur_items))
                cur_start = None
                cur_end = None
                cur_items = []
            groups.append((entry.start_byte, None, [(key, entry.start_byte, -1)]))
            continue

        # Merge if directly contiguous or within 64 KB gap (reduces round-trips dramatically).
        if cur_start is not None and cur_end is not None and entry.start_byte <= cur_end + 65536:
            cur_items.append((key, entry.start_byte, entry.end_byte))
            cur_end = max(cur_end, entry.end_byte)
        else:
            if cur_start is not None:
                groups.append((cur_start, cur_end, cur_items))
            cur_start = entry.start_byte
            cur_end = entry.end_byte
            cur_items = [(key, entry.start_byte, entry.end_byte)]

    if cur_start is not None:
        groups.append((cur_start, cur_end, cur_items))
    return groups


def fetch_forecast_hour_messages(
    cycle_dt: datetime,
    fxx: int,
    settings: dict[str, Any],
    source: str = "s3",
    include_terrain: bool = False,
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Download selected GRIB2 messages for one forecast hour via byte-range requests.

    Returns (messages_by_key, idx_lines_by_key).
    """
    rrfs_cfg = settings["rrfs"]
    base_url = (rrfs_cfg["s3_base_url"] if source == "s3" else rrfs_cfg["nomads_base_url"]).rstrip("/")
    product = rrfs_cfg.get("product", "2dfld")
    res = rrfs_cfg.get("resolution", "3km")
    domain = rrfs_cfg.get("domain", "conus")
    timeout = int(rrfs_cfg.get("request_timeout_s", 30))

    date_str = cycle_dt.strftime("%Y%m%d")
    grib_name = _build_filename(cycle_dt.hour, fxx, product, res, domain)
    grib_url = f"{base_url}/rrfs.{date_str}/{cycle_dt.hour:02d}/{grib_name}"
    idx_url = grib_url + ".idx"

    session = requests.Session()
    idx_resp = _http_get_with_retry(session, idx_url, timeout=timeout)
    if idx_resp.status_code != 200:
        raise FileNotFoundError(f"Index file not found: {idx_url} (HTTP {idx_resp.status_code})")

    entries = parse_idx(idx_resp.text)
    selected = _select_entries(entries, fxx=fxx, include_terrain=include_terrain)
    if "tmp_2m" not in selected:
        raise RuntimeError(f"Expected tmp_2m message missing in {idx_url}")

    groups = _merge_adjacent_ranges(selected)
    messages: dict[str, bytes] = {}
    idx_lines = {k: v.line for k, v in selected.items()}

    for start_b, end_b, items in groups:
        hdr = {"Range": f"bytes={start_b}-" if end_b is None else f"bytes={start_b}-{end_b}"}
        resp = _http_get_with_retry(session, grib_url, headers=hdr, timeout=timeout)
        blob = resp.content
        for key, item_start, item_end in items:
            rel_start = item_start - start_b
            if item_end == -1:
                messages[key] = blob[rel_start:]
            else:
                rel_end = item_end - start_b + 1
                messages[key] = blob[rel_start:rel_end]

    return messages, idx_lines


def _fetch_hour_with_fallback(
    cycle_dt: datetime,
    fxx: int,
    settings: dict[str, Any],
    source: str,
    include_terrain: bool,
) -> tuple[dict[str, bytes], dict[str, str]]:
    try:
        return fetch_forecast_hour_messages(
            cycle_dt=cycle_dt,
            fxx=fxx,
            settings=settings,
            source=source,
            include_terrain=include_terrain,
        )
    except Exception as primary_exc:
        alt_source = "s3" if source == "nomads" else "nomads"
        logger.warning(
            "f%03d fetch failed from %s (%s); trying fallback source %s",
            fxx,
            source,
            primary_exc,
            alt_source,
        )
        return fetch_forecast_hour_messages(
            cycle_dt=cycle_dt,
            fxx=fxx,
            settings=settings,
            source=alt_source,
            include_terrain=include_terrain,
        )


def fetch_cycle_messages(
    cycle_dt: datetime,
    lead_hours: list[int],
    settings: dict[str, Any],
    source: str = "s3",
    need_terrain: bool = True,
    progress_cb: Any | None = None,
) -> dict[int, dict[str, bytes]]:
    """Fetch selected GRIB2 messages concurrently across all requested forecast hours."""
    configured_workers = int(settings["rrfs"].get("max_workers", 6))
    # Throttle concurrency against NOMADS to avoid HTTP 302 rate-limiting.
    max_workers = min(configured_workers, 2) if source == "nomads" else configured_workers
    results: dict[int, dict[str, bytes]] = {}
    first_fxx = min(lead_hours)

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _fetch_hour_with_fallback,
                cycle_dt,
                fxx,
                settings,
                source,
                need_terrain and (fxx == first_fxx),
            ): fxx
            for fxx in lead_hours
        }
        done_count = 0
        for fut in as_completed(future_map):
            fxx = future_map[fut]
            msgs, _ = fut.result()
            results[fxx] = msgs
            hour_bytes = sum(len(b) for b in msgs.values())
            total_bytes += hour_bytes
            done_count += 1
            if progress_cb:
                progress_cb(done_count, len(lead_hours), fxx, hour_bytes)
            logger.info("Fetched f%03d (%d msgs, %.2f MB) [%d/%d]", fxx, len(msgs), hour_bytes / 1e6, done_count, len(lead_hours))

    logger.info("Total downloaded for %s: %.2f MB across %d hours", cycle_dt.strftime("%Y-%m-%d %HZ"), total_bytes / 1e6, len(lead_hours))
    return results
