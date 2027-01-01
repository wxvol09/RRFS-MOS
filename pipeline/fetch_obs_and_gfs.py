"""Fetch live METAR observations (AWC) and official GFS MOS (MAV) bulletins (NOMADS).

Two separate upstream feeds are handled here:
  1. `fetch_latest_metars`: JSON METAR/SPECI feed from `aviationweather.gov` (no browser CORS,
     so used server-side by `run_pipeline.py` and `update_metar.py`). Note that AWC returns
     `visib: "10+"` as a string rather than a float, and omits `precip` unless parsed from `rawOb`.
  2. `fetch_gfs_mav`: Official NCEP MDL `mdl_gfsmav.tCCz` text bulletins from NOMADS, parsed
     strictly for side-by-side comparison and `verify_forecasts.py` (never used as a predictor).

Troubleshooting:
  - If `GFS MOS (MAV)` disappears from the dashboard, NOMADS may be delayed or throttling;
    check warnings for `No official GFS MAV file found`. The RRFS MOS bulletin still builds.
  - Station headers match `" {ICAO}   GFS MOS GUIDANCE"` (or left-aligned without leading space).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from .config import Station

logger = logging.getLogger(__name__)


def fetch_latest_metars(stations: list[Station], settings: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Fetch recent METAR/SPECI observations from aviationweather.gov JSON API."""
    cfg = settings.get("metar", {})
    if not cfg.get("enabled", True):
        return {}

    ids = ",".join(s.icao for s in stations)
    url = cfg.get("awc_api_url", "https://aviationweather.gov/api/data/metar")
    hours = int(cfg.get("hours_back", 6))
    timeout = int(cfg.get("request_timeout_s", 15))

    resp = requests.get(url, params={"ids": ids, "format": "json", "hours": hours}, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()

    by_station: dict[str, list[dict[str, Any]]] = {s.icao: [] for s in stations}
    for r in rows:
        icao = str(r.get("icaoId", "")).upper()
        if icao not in by_station:
            continue
        temp_c = r.get("temp")
        dewp_c = r.get("dewp")
        obs_epoch = r.get("obsTime")
        obs_iso = (
            datetime.fromtimestamp(obs_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if obs_epoch is not None
            else r.get("reportTime")
        )
        # Convert ceiling from clouds list (lowest BKN/OVC/VV).
        ceil_ft = None
        for cld in r.get("clouds") or []:
            if cld.get("cover") in ("BKN", "OVC", "VV") and cld.get("base") is not None:
                ceil_ft = cld["base"] if ceil_ft is None else min(ceil_ft, cld["base"])

        by_station[icao].append(
            {
                "icao": icao,
                "obs_time_utc": obs_iso,
                "report_type": r.get("metarType", "METAR"),
                "raw": r.get("rawOb", ""),
                "temp_c": temp_c,
                "temp_f": round(temp_c * 9.0 / 5.0 + 32.0, 1) if temp_c is not None else None,
                "dewp_c": dewp_c,
                "dewp_f": round(dewp_c * 9.0 / 5.0 + 32.0, 1) if dewp_c is not None else None,
                "wdir": r.get("wdir"),
                "wspd_kt": r.get("wspd"),
                "wgst_kt": r.get("wgst"),
                "visib_sm": r.get("visib"),
                "cover": r.get("cover"),
                "ceiling_ft": ceil_ft,
                "flt_cat": r.get("fltCat"),
                "altim_hpa": r.get("altim"),
                "wx_string": r.get("wxString"),
            }
        )

    for icao in by_station:
        by_station[icao].sort(key=lambda x: x.get("obs_time_utc") or "", reverse=True)
    return by_station


def _parse_mav_slice(line: str, col_idx: int) -> str:
    """Slice one 3-char MAV column starting at character offset `5 + col_idx * 3`."""
    start = 5 + col_idx * 3
    end = start + 3
    return line[start:end].strip() if len(line) >= start else ""


def _parse_int_or_none(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def parse_gfs_mav_block(raw_text: str) -> dict[str, Any]:
    """Parse one station's 69-char GFS MOS (MAV) text block into structured columns."""
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return {}

    header = lines[0]
    # NCEP space-pads single-digit months/days (e.g., " 1/01/2027", Jan–Sep), so use \d{1,2}.
    m = re.search(r"([A-Z0-9]{4})\s+GFS MOS GUIDANCE\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{4})\s+UTC", header)
    if not m:
        logger.warning("Could not parse GFS MAV header: %r", header)
        return {"raw_text": raw_text}

    icao = m.group(1)
    cycle_dt = datetime.strptime(f"{m.group(2)} {m.group(3)}", "%m/%d/%Y %H%M").replace(tzinfo=timezone.utc)

    rows_by_label: dict[str, str] = {}
    for ln in lines[1:]:
        label = ln[1:4].strip() if len(ln) >= 4 else ""
        if label:
            rows_by_label[label] = ln

    hr_line = rows_by_label.get("HR", "")
    # Compute exact valid timestamps sequentially from cycle_dt + lead steps.
    # Standard MAV has 21 cols: first col is cycle+6h, 3-hr steps through +60h, then +66h and +72h.
    hrs_raw = [_parse_int_or_none(_parse_mav_slice(hr_line, i)) for i in range(21)]
    valid_dts: list[datetime] = []
    lead_hours: list[int] = []
    prev_dt = cycle_dt
    for i, hr in enumerate(hrs_raw):
        if hr is None:
            continue
        if i == 0:
            cand = prev_dt + timedelta(hours=6)
            while cand.hour != hr:
                cand += timedelta(hours=1)
        else:
            step = 6 if i >= 19 else 3
            cand = prev_dt + timedelta(hours=step)
            while cand.hour != hr:
                cand += timedelta(hours=1)
        prev_dt = cand
        valid_dts.append(cand)
        lead_hours.append(int((cand - cycle_dt).total_seconds() // 3600))

    nx_label = "N/X" if "N/X" in rows_by_label else ("X/N" if "X/N" in rows_by_label else "N/X")
    columns: list[dict[str, Any]] = []
    for i, (vdt, fxx) in enumerate(zip(valid_dts, lead_hours)):
        t06_raw = rows_by_label.get("T06", "")
        t12_raw = rows_by_label.get("T12", "")
        # T06/T12 are 5-char tokens 'pp/qq' ending at the right edge of column i (col 5 + i*3 + 3).
        col_end = 5 + i * 3 + 3
        t06_seg = t06_raw[max(5, col_end - 5) : col_end].strip() if len(t06_raw) >= col_end else ""
        t12_seg = t12_raw[max(5, col_end - 5) : col_end].strip() if len(t12_raw) >= col_end else ""
        if "/" not in t06_seg:
            t06_seg = ""
        if "/" not in t12_seg:
            t12_seg = ""

        columns.append(
            {
                "lead_hr": fxx,
                "valid_utc": vdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_hr": vdt.hour,
                "nx": _parse_int_or_none(_parse_mav_slice(rows_by_label.get(nx_label, ""), i)),
                "tmp_f": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("TMP", ""), i)),
                "dpt_f": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("DPT", ""), i)),
                "cld": _parse_mav_slice(rows_by_label.get("CLD", ""), i) or None,
                "wdr": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("WDR", ""), i)),
                "wsp_kt": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("WSP", ""), i)),
                "p06": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("P06", ""), i)),
                "p12": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("P12", ""), i)),
                "q06": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("Q06", ""), i)),
                "q12": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("Q12", ""), i)),
                "t06": t06_seg or None,
                "t12": t12_seg or None,
                "poz": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("POZ", ""), i)),
                "pos": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("POS", ""), i)),
                "typ": _parse_mav_slice(rows_by_label.get("TYP", ""), i) or None,
                "snw": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("SNW", ""), i)),
                "cig": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("CIG", ""), i)),
                "vis": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("VIS", ""), i)),
                "obv": _parse_mav_slice(rows_by_label.get("OBV", ""), i) or None,
            }
        )

    return {
        "icao": icao,
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nx_label": nx_label,
        "raw_text": "\n".join(lines),
        "columns": columns,
    }


def fetch_gfs_mav(
    stations: list[Station],
    settings: dict[str, Any],
    preferred_cycle: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch official GFS MOS (MAV) from NOMADS, checking preferred_cycle then recent cycles."""
    cfg = settings.get("gfs_mav", {})
    if not cfg.get("enabled", True):
        return {}

    base_url = cfg.get("nomads_base_url", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs_mos/prod").rstrip("/")
    timeout = int(cfg.get("request_timeout_s", 25))

    candidates: list[datetime] = []
    if preferred_cycle is not None:
        candidates.append(preferred_cycle)
        for step in (6, 12, 18, 24):
            candidates.append(preferred_cycle - timedelta(hours=step))
    else:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        for h in range(0, 36):
            cand = now - timedelta(hours=h)
            if cand.hour in (0, 6, 12, 18):
                candidates.append(cand)

    session = requests.Session()
    text = None
    chosen_cycle = None
    for cand in candidates:
        date_str = cand.strftime("%Y%m%d")
        url = f"{base_url}/gfs_mos.{date_str}/mdl_gfsmav.t{cand.hour:02d}z"
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 10000:
                text = resp.text
                chosen_cycle = cand
                logger.info("Fetched official GFS MAV for %s (%d KB)", cand.strftime("%Y-%m-%d %HZ"), len(text) // 1024)
                break
        except requests.RequestException as exc:
            logger.warning("GFS MAV fetch failed for %s: %s", url, exc)

    if not text or chosen_cycle is None:
        logger.warning("No official GFS MAV file found.")
        return {}

    results: dict[str, dict[str, Any]] = {}
    for st in stations:
        needle = f" {st.icao}   GFS MOS GUIDANCE"
        idx = text.find(needle)
        if idx == -1:
            needle = f"{st.icao}   GFS MOS GUIDANCE"
            idx = text.find(needle)
        if idx == -1:
            logger.warning("Station %s not found in GFS MAV %s", st.icao, chosen_cycle.strftime("%Y-%m-%d %HZ"))
            continue
        # Extract block up to the next station header or blank line.
        chunk = text[idx : idx + 2200]
        block_lines: list[str] = []
        for i, ln in enumerate(chunk.splitlines()):
            if i > 0 and ("GFS MOS GUIDANCE" in ln or not ln.strip()):
                break
            block_lines.append(ln)
        raw_block = "\n".join(block_lines)
        results[st.icao] = parse_gfs_mav_block(raw_block)

    return results


# ---------------------------------------------------------------------------
# National Blend of Models (NBM NBS) text bulletin fetcher & parser
# ---------------------------------------------------------------------------

def _sky_pct_to_cld(sky_pct: int | None) -> str | None:
    """Convert NBM SKY percentage (0-100) into MAV sky-cover code."""
    if sky_pct is None:
        return None
    if sky_pct < 10:
        return "CL"
    if sky_pct < 30:
        return "FW"
    if sky_pct < 60:
        return "SC"
    if sky_pct < 90:
        return "BK"
    return "OV"


def _nbm_cig_to_mav(cig_hm: int | None) -> tuple[int | None, int | None]:
    """Convert NBM NBS ceiling (hundreds of ft AGL; -88 = unlimited) into MAV CIG 1..8 and ft."""
    if cig_hm is None:
        return None, None
    if cig_hm < 0 or cig_hm > 120:
        return 8, None
    ft = cig_hm * 100
    if ft < 200:
        cat = 1
    elif ft < 500:
        cat = 2
    elif ft < 1000:
        cat = 3
    elif ft < 2000:
        cat = 4
    elif ft < 3100:
        cat = 5
    elif ft < 6600:
        cat = 6
    elif ft <= 12000:
        cat = 7
    else:
        cat = 8
    return cat, ft


def _nbm_vis_to_mav(vis_tenths: int | None) -> tuple[int | None, float | None]:
    """Convert NBM NBS visibility (tenths of SM; e.g., 100 = 10.0 SM) into MAV VIS 1..7 and SM."""
    if vis_tenths is None:
        return None, None
    sm = round(vis_tenths / 10.0, 1)
    if sm < 0.5:
        cat = 1
    elif sm < 1.0:
        cat = 2
    elif sm < 2.0:
        cat = 3
    elif sm < 3.0:
        cat = 4
    elif sm <= 5.0:
        cat = 5
    elif sm <= 6.0:
        cat = 6
    else:
        cat = 7
    return cat, sm


def _nbm_qpf_to_mav_cat(qpf_in: float | None) -> int | None:
    """Map liquid QPF (inches) to standard MAV Q06/Q12 category (0..6)."""
    if qpf_in is None:
        return None
    if qpf_in < 0.01:
        return 0
    if qpf_in < 0.10:
        return 1
    if qpf_in < 0.25:
        return 2
    if qpf_in < 0.50:
        return 3
    if qpf_in < 1.00:
        return 4
    if qpf_in < 2.00:
        return 5
    return 6


def parse_nbm_nbs_block(raw_text: str, keep_leads: set[int] | None = None) -> dict[str, Any]:
    """Parse one station's NBM NBS short-range text block into MAV-compatible columns.

    Column geometry matches GFS MAV (`line[5 + i*3 : 5 + i*3 + 3]`, 23 cols f06..f72 3-hourly).
    Unit conversions applied here:
      - `SKY`: percent (0-100) -> MAV `CLD` code + `ext.tcdc_pct`
      - `CIG`: hundreds of ft AGL (`-88` = unlimited) -> MAV `CIG` 1..8 + `ext.ceil_ft`
      - `VIS`: tenths of SM (`100` = 10.0 SM) -> MAV `VIS` 1..7 + `ext.vis_sm`
      - `Q06`/`Q12`: hundredths of an inch -> `ext.qpf06_in`/`qpf12_in` + MAV cat 0..6
      - `GST`: knots -> `ext.gust_kt`
    """
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return {}

    # NBM NBS also space-pads single-digit months/days (e.g., " 1/01/2027", Jan–Sep), so use \d{1,2}.
    m = re.search(r"([A-Z0-9]{4})\s+NBM\s+NBS\s+GUIDANCE\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{4})\s+UTC", lines[0])
    if not m:
        logger.warning("Could not parse NBM NBS header: %r", lines[0])
        return {"raw_text": raw_text}

    icao = m.group(1)
    cycle_dt = datetime.strptime(f"{m.group(2)} {m.group(3)}", "%m/%d/%Y %H%M").replace(tzinfo=timezone.utc)

    rows_by_label: dict[str, str] = {}
    for ln in lines[1:]:
        label = ln[1:4].strip() if len(ln) >= 4 else ""
        if label:
            rows_by_label[label] = ln

    fhr_line = rows_by_label.get("FHR", "")
    columns: list[dict[str, Any]] = []
    # NBS has 23 forecast columns (f06..f72 every 3 hr). Optionally filter to MAV's 21 leads.
    for i in range(23):
        fxx = _parse_int_or_none(_parse_mav_slice(fhr_line, i))
        if fxx is None:
            continue
        if keep_leads is not None and fxx not in keep_leads:
            continue
        vdt = cycle_dt + timedelta(hours=fxx)
        sky_pct = _parse_int_or_none(_parse_mav_slice(rows_by_label.get("SKY", ""), i))
        cig_cat, ceil_ft = _nbm_cig_to_mav(_parse_int_or_none(_parse_mav_slice(rows_by_label.get("CIG", ""), i)))
        vis_cat, vis_sm = _nbm_vis_to_mav(_parse_int_or_none(_parse_mav_slice(rows_by_label.get("VIS", ""), i)))
        q06_raw = _parse_int_or_none(_parse_mav_slice(rows_by_label.get("Q06", ""), i))
        q12_raw = _parse_int_or_none(_parse_mav_slice(rows_by_label.get("Q12", ""), i))
        qpf06_in = round(q06_raw / 100.0, 2) if q06_raw is not None else None
        qpf12_in = round(q12_raw / 100.0, 2) if q12_raw is not None else None
        gst_kt = _parse_int_or_none(_parse_mav_slice(rows_by_label.get("GST", ""), i))

        columns.append(
            {
                "lead_hr": fxx,
                "valid_utc": vdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_hr": vdt.hour,
                "tmp_f": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("TMP", ""), i)),
                "dpt_f": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("DPT", ""), i)),
                "cld": _sky_pct_to_cld(sky_pct),
                "wdr": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("WDR", ""), i)),
                "wsp_kt": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("WSP", ""), i)),
                "p06": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("P06", ""), i)),
                "p12": _parse_int_or_none(_parse_mav_slice(rows_by_label.get("P12", ""), i)),
                "q06": _nbm_qpf_to_mav_cat(qpf06_in),
                "q12": _nbm_qpf_to_mav_cat(qpf12_in),
                "cig": cig_cat,
                "vis": vis_cat,
                # Note: NBM NBS does not publish a MAV-style OBV code row.
                "obv": None,
                "ext": {
                    "tcdc_pct": sky_pct,
                    "ceil_ft": ceil_ft,
                    "vis_sm": vis_sm,
                    "qpf06_in": qpf06_in,
                    "qpf12_in": qpf12_in,
                    "gust_kt": gst_kt,
                },
            }
        )

    return {
        "icao": icao,
        "model": "NBM (NBS)",
        "source_mode": "nbm_nbs",
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_text": "\n".join(lines),
        "columns": columns,
    }


def fetch_nbm_nbs(
    stations: list[Station],
    settings: dict[str, Any],
    preferred_cycle: datetime | None = None,
    keep_leads: set[int] | None = None,
    strict_cycle: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch NBM NBS short-range text bulletins from AWS S3 (`noaa-nbm-grib2-pds`).

    Downloads `blend.YYYYMMDD/CC/text/blend_nbstx.tCCz` (~29 MB) once per cycle and extracts
    only the configured stations. Used strictly as a verification benchmark (never as a predictor).
    If `strict_cycle=True`, only checks `preferred_cycle` (helpful when backfilling exact cycles).
    """
    cfg = settings.get("nbm_nbs", {})
    if not cfg.get("enabled", True):
        return {}

    base_url = cfg.get("s3_base_url", "https://noaa-nbm-grib2-pds.s3.amazonaws.com").rstrip("/")
    timeout = int(cfg.get("request_timeout_s", 35))

    candidates: list[datetime] = []
    if preferred_cycle is not None:
        candidates.append(preferred_cycle)
        if not strict_cycle:
            for step in (6, 12, 18, 24):
                candidates.append(preferred_cycle - timedelta(hours=step))
    else:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        for h in range(0, 36):
            cand = now - timedelta(hours=h)
            if cand.hour in (0, 6, 12, 18):
                candidates.append(cand)

    session = requests.Session()
    text = None
    chosen_cycle = None
    for cand in candidates:
        date_str = cand.strftime("%Y%m%d")
        url = f"{base_url}/blend.{date_str}/{cand.hour:02d}/text/blend_nbstx.t{cand.hour:02d}z"
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 100000:
                text = resp.text
                chosen_cycle = cand
                logger.info("Fetched NBM NBS for %s (%.1f MB)", cand.strftime("%Y-%m-%d %HZ"), len(text) / 1e6)
                break
        except requests.RequestException as exc:
            logger.warning("NBM NBS fetch failed for %s: %s", url, exc)

    if not text or chosen_cycle is None:
        logger.warning("No NBM NBS bulletin found.")
        return {}

    results: dict[str, dict[str, Any]] = {}
    for st in stations:
        needle = f" {st.icao}    NBM  NBS GUIDANCE"
        idx = text.find(needle)
        if idx == -1:
            # Tolerate spacing variations across NBM versions.
            m_hdr = re.search(rf"^\s*{st.icao}\s+NBM\s+NBS\s+GUIDANCE", text, flags=re.MULTILINE)
            idx = m_hdr.start() if m_hdr else -1
        if idx == -1:
            logger.warning("Station %s not found in NBM NBS %s", st.icao, chosen_cycle.strftime("%Y-%m-%d %HZ"))
            continue
        chunk = text[idx : idx + 3800]
        block_lines: list[str] = []
        for i, ln in enumerate(chunk.splitlines()):
            if i > 0 and ("NBS GUIDANCE" in ln or not ln.strip()):
                break
            block_lines.append(ln)
        results[st.icao] = parse_nbm_nbs_block("\n".join(block_lines), keep_leads=keep_leads)

    return results
