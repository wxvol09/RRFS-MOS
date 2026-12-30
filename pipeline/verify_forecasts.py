"""Independent operational forecast verification script for RRFS/REFS MOS.

Compares archived live forecasts in `data/archive/mos_archive.sqlite`:
  1. RRFS/REFS MOS   (source_mode in {'rrfs_refs_mos', 'rrfs_mos'})
  2. Raw RRFS DMO    (extracted from ext.dmo_* saved inside the same row's raw_json)
  3. Official GFS MAV (source_mode = 'gfs_mav')

against routine hourly ASOS/METAR observations (matching each forecast's `valid_utc`).

Observation sources (automatically merged, prioritizing IEM when available for precip):
  - `metar_obs` table inside `data/archive/mos_archive.sqlite` (written every 6 hr by run_pipeline.py)
  - `iem_metar` table inside `data/archive/mos_training.sqlite` (if present; includes 1-hr precip p01i)
  - Optional live IEM ASOS fetch via `--fetch-iem` (recommended for complete :53 obs + P06 Brier)

Example commands (run from c:\\Python\\mos):
  # Last 3 days using archived obs (offline):
  python -m pipeline.verify_forecasts --days 3

  # Last 14 days pulling fresh routine :53 ASOS obs + precip totals from IEM:
  python -m pipeline.verify_forecasts --days 14 --fetch-iem --by-station --by-lead

  # Seasonal look-back (DJF=Dec-Feb, MAM=Mar-May, JJA=Jun-Aug, SON=Sep-Nov):
  python -m pipeline.verify_forecasts --season MAM --year 2027 --fetch-iem --csv-out data/latest/verif_mam2027.csv

  # Custom UTC date window + export summary CSV (printed stats), raw pairs CSV, and JSON:
  python -m pipeline.verify_forecasts --start 2026-12-24 --end 2026-12-27 --by-station --by-lead --summary-csv-out verif_summary.csv --csv-out pairs.csv --json-out verif.json

Every metric formula is written explicitly in pure Python/NumPy so it can be audited directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import socket
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_settings, load_stations

# Default archive paths relative to repo root.
DEFAULT_ARCHIVE_DB = Path("data/archive/mos_archive.sqlite")
DEFAULT_TRAINING_DB = Path("data/archive/mos_training.sqlite")

# Standard meteorological seasons mapped to (start_month, start_year_offset, end_month_exclusive, end_year_offset).
# Example: DJF 2027 = 2026-12-01 00:00Z through 2027-03-01 00:00Z (exclusive).
SEASONS: dict[str, tuple[int, int, int, int]] = {
    "DJF": (12, -1, 3, 0),
    "MAM": (3, 0, 6, 0),
    "JJA": (6, 0, 9, 0),
    "SON": (9, 0, 12, 0),
}

# Lead-hour buckets shown when --by-lead is enabled (matches MAV short/mid/extended structure).
LEAD_BINS: list[tuple[str, int, int]] = [
    ("f006-f024", 6, 24),
    ("f027-f048", 27, 48),
    ("f051-f072", 51, 72),
]


# ---------------------------------------------------------------------------
# 1. Time parsing & window helpers
# ---------------------------------------------------------------------------

def _parse_utc(ts: str) -> datetime:
    """Parse an ISO-8601 UTC string (YYYY-MM-DD, YYYY-MM-DD HH:MM, or ...:SSZ) into an aware datetime."""
    clean = ts.strip().replace(" ", "T").rstrip("Z")
    if len(clean) == 10:
        clean += "T00:00:00"
    elif len(clean) == 16:
        clean += ":00"
    return datetime.strptime(clean[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def _floor_to_nearest_hour(dt: datetime) -> tuple[datetime, float]:
    """Snap a METAR timestamp to its nearest synoptic UTC hour.

    Routine ASOS observations arrive at :53 (e.g., 11:53Z -> 12:00Z, delta = 7 min).
    Returns (snapped_hour_utc, abs_minutes_from_hour).
    """
    if dt.minute >= 30:
        snapped = (dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    else:
        snapped = dt.replace(minute=0, second=0, microsecond=0)
    delta_min = abs((dt - snapped).total_seconds()) / 60.0
    return snapped, delta_min


def _resolve_window(args: argparse.Namespace) -> tuple[datetime, datetime, str]:
    """Resolve CLI flags (--days, --season/--year, or --start/--end) into [start_utc, end_utc)."""
    now = datetime.now(timezone.utc)

    if args.season:
        year = args.year or now.year
        s_mon, s_off, e_mon, e_off = SEASONS[args.season.upper()]
        start = datetime(year + s_off, s_mon, 1, tzinfo=timezone.utc)
        end = datetime(year + e_off, e_mon, 1, tzinfo=timezone.utc)
        return start, end, f"{args.season.upper()} {year} ({start:%Y-%m-%d} to {end:%Y-%m-%d} excl.)"

    if args.start or args.end:
        if not args.start:
            raise SystemExit("--start YYYY-MM-DD is required when using --end.")
        start = _parse_utc(args.start)
        if args.end:
            end_raw = _parse_utc(args.end)
            # Treat bare YYYY-MM-DD --end as inclusive of that entire UTC day.
            end = end_raw + timedelta(days=1) if len(args.end.strip()) == 10 else end_raw
        else:
            end = now
        return start, end, f"{start:%Y-%m-%d %H:%MZ} to {end:%Y-%m-%d %H:%MZ} (excl.)"

    days = args.days if args.days is not None else 3
    end = now
    start = end - timedelta(days=days)
    return start, end, f"Last {days} day(s) ({start:%Y-%m-%d %H:%MZ} to {end:%Y-%m-%d %H:%MZ})"


# ---------------------------------------------------------------------------
# 2. Statistical metric formulas (pure NumPy, documented for manual audit)
# ---------------------------------------------------------------------------

def continuous_metrics(fcst: list[float], obs: list[float]) -> dict[str, Any]:
    """Compute classic continuous forecast verification metrics.

    Convention: error = forecast - observed
      - bias > 0 means the forecast is too warm / too moist / too windy.
      - MAE  = mean(|forecast - observed|)
      - RMSE = sqrt(mean((forecast - observed)^2))
      - r    = Pearson linear correlation between forecast and observed
    """
    n = len(obs)
    if n == 0:
        return {"n": 0}
    f = np.asarray(fcst, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    err = f - o
    corr = None
    if n >= 3 and np.std(f) > 1e-9 and np.std(o) > 1e-9:
        corr = round(float(np.corrcoef(f, o)[0, 1]), 3)
    return {
        "n": n,
        "bias": round(float(np.mean(err)), 3),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "corr": corr,
    }


def wind_dir_mae_deg(fcst_deg: list[float], obs_deg: list[float]) -> dict[str, Any]:
    """Circular mean absolute wind-direction error in degrees (0 to 180).

    Note: Caller only passes rows where BOTH forecast and observed speed >= 5 kt,
    because light/variable winds produce noisy directional errors.
    """
    if not obs_deg:
        return {"n": 0}
    diffs = []
    for f, o in zip(fcst_deg, obs_deg):
        d = abs(f - o) % 360.0
        diffs.append(min(d, 360.0 - d))
    return {"n": len(diffs), "mae_deg": round(float(np.mean(diffs)), 1)}


def contingency_metrics(pred_bin: list[int], obs_bin: list[int]) -> dict[str, Any]:
    """2x2 categorical contingency table scores (hits, misses, false alarms, correct negs).

    - POD (Probability of Detection / Hit Rate) = hits / (hits + misses)
    - FAR (False Alarm Ratio)                   = false_alarms / (hits + false_alarms)
    - CSI (Critical Success Index / Threat)     = hits / (hits + misses + false_alarms)
    - Freq Bias                                 = (hits + false_alarms) / (hits + misses)
      (> 1.0 = over-forecasting the event; < 1.0 = under-forecasting)
    - Accuracy                                  = (hits + correct_neg) / n
    """
    n = len(obs_bin)
    if n == 0:
        return {"n": 0}
    hits = sum(1 for p, o in zip(pred_bin, obs_bin) if p == 1 and o == 1)
    fa = sum(1 for p, o in zip(pred_bin, obs_bin) if p == 1 and o == 0)
    miss = sum(1 for p, o in zip(pred_bin, obs_bin) if p == 0 and o == 1)
    cn = n - hits - fa - miss
    pod = hits / (hits + miss) if (hits + miss) > 0 else None
    far = fa / (hits + fa) if (hits + fa) > 0 else None
    csi = hits / (hits + miss + fa) if (hits + miss + fa) > 0 else None
    fbias = (hits + fa) / (hits + miss) if (hits + miss) > 0 else None
    return {
        "n": n,
        "n_obs": hits + miss,
        "hits": hits,
        "misses": miss,
        "false_alarms": fa,
        "accuracy": round((hits + cn) / n, 3),
        "pod": round(pod, 3) if pod is not None else None,
        "far": round(far, 3) if far is not None else None,
        "csi": round(csi, 3) if csi is not None else None,
        "freq_bias": round(fbias, 3) if fbias is not None else None,
    }


def _rank_auc(probs: np.ndarray, obs: np.ndarray) -> float | None:
    """Tie-safe Mann-Whitney U area under the ROC curve (0.5 = random, 1.0 = perfect)."""
    pos_n = int(np.sum(obs > 0.5))
    neg_n = int(len(obs) - pos_n)
    if pos_n == 0 or neg_n == 0:
        return None
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1)
    sp = probs[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    u = float(np.sum(ranks[obs > 0.5]) - pos_n * (pos_n + 1) / 2.0)
    return round(u / (pos_n * neg_n), 4)


def probability_metrics(probs: list[float], obs_bin: list[int]) -> dict[str, Any]:
    """Compute probabilistic verification metrics (expects probs in [0, 1]).

    - Brier Score (BS)     = mean((p - y)^2)              [lower is better, 0 = perfect]
    - Climo Brier (BS_c)   = mean((base_rate - y)^2)      [always-guessing sample frequency]
    - Brier Skill Score    = 1 - (BS / BS_c)              [> 0 beats sample climatology]
    - Reliability Bias     = mean(p) - mean(y)            [> 0 = probabilities too high]
    """
    n = len(obs_bin)
    if n == 0:
        return {"n": 0}
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(obs_bin, dtype=np.float64)
    bs = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    bs_climo = float(np.mean((base_rate - y) ** 2))
    bss = (1.0 - bs / bs_climo) if bs_climo > 1e-8 else None
    return {
        "n": n,
        "n_pos": int(np.sum(y > 0.5)),
        "base_rate": round(base_rate, 3),
        "brier": round(bs, 4),
        "brier_climo": round(bs_climo, 4),
        "bss": round(bss, 3) if bss is not None else None,
        "prob_bias": round(float(np.mean(p) - base_rate), 3),
        "auc": _rank_auc(p, y),
    }


# ---------------------------------------------------------------------------
# 3. Observation loading (archive DB, training DB, optional live IEM fetch)
# ---------------------------------------------------------------------------

def _sky_cover_max(tokens: list[str]) -> str | None:
    """Return dominant sky-cover layer code from raw IEM skyc1..skyc4 tokens."""
    rank = {"CLR": 0, "SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 5}
    best = None
    best_r = -1
    for t in tokens:
        u = (t or "").strip().upper()
        if u in rank and rank[u] > best_r:
            best = u
            best_r = rank[u]
    return best


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).upper() in ("M", "NONE", "NULL"):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fetch_iem_obs(
    icaos: list[str],
    start_utc: datetime,
    end_utc: datetime,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch routine hourly (:53, report_type=3) ASOS METARs + 1-hr precip from IEM.

    Tries HTTP/IPv4 first, then HTTPS/IPv4, then HTTPS default with short connect
    timeouts (12s) and backoff so transient port-80 timeouts or HTTP 429s recover cleanly.
    Includes a 6-hr buffer before start_utc so trailing 6-hr precip sums (`p06`) work at the start.
    """
    import time
    import requests
    import urllib3.util.connection as urllib3_cn

    buf_start = start_utc - timedelta(hours=6)
    # IEM treats year2/month2/day2 as exclusive midnight UTC, so advance by +1 day to capture today's obs.
    buf_end = min(end_utc, datetime.now(timezone.utc)) + timedelta(days=1)
    params: list[tuple[str, str]] = [("station", s[1:] if len(s) == 4 and s.startswith("K") else s) for s in icaos]
    params.extend(
        [
            ("data", "tmpf"),
            ("data", "dwpf"),
            ("data", "drct"),
            ("data", "sknt"),
            ("data", "vsby"),
            ("data", "p01i"),
            ("data", "skyc1"),
            ("data", "skyc2"),
            ("data", "skyc3"),
            ("data", "skyc4"),
            ("data", "skyl1"),
            ("data", "skyl2"),
            ("data", "skyl3"),
            ("data", "skyl4"),
            ("data", "wxcodes"),
            ("year1", str(buf_start.year)),
            ("month1", str(buf_start.month)),
            ("day1", str(buf_start.day)),
            ("year2", str(buf_end.year)),
            ("month2", str(buf_end.month)),
            ("day2", str(buf_end.day)),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("latlon", "no"),
            ("elev", "no"),
            ("missing", "M"),
            ("trace", "0.0001"),
            ("direct", "no"),
            ("report_type", "3"),
        ]
    )

    attempts = [
        ("http://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", True),
        ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", True),
        ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", False),
    ]
    orig_family = urllib3_cn.allowed_gai_family
    r = None
    last_err: Exception | None = None
    try:
        for i, (url, force_ipv4) in enumerate(attempts, start=1):
            urllib3_cn.allowed_gai_family = (lambda: socket.AF_INET) if force_ipv4 else orig_family
            try:
                resp = requests.get(url, params=params, timeout=(12, 45))
                if resp.status_code == 200:
                    r = resp
                    break
                last_err = RuntimeError(f"HTTP {resp.status_code} from {url} (ipv4={force_ipv4})")
                if i < len(attempts):
                    delay = 5.0 if resp.status_code == 429 else 2.5
                    print(f"[INFO] IEM returned HTTP {resp.status_code} ({url}); retrying in {delay:.0f}s...")
                    time.sleep(delay)
            except Exception as exc:
                last_err = exc
                if i < len(attempts):
                    print(f"[INFO] IEM connect error ({type(exc).__name__} on {url}, ipv4={force_ipv4}); trying fallback...")
                    time.sleep(2.0)
    finally:
        urllib3_cn.allowed_gai_family = orig_family

    if r is None:
        raise RuntimeError(f"All IEM fetch attempts failed: {last_err}")

    obs_map: dict[tuple[str, str], dict[str, Any]] = {}
    reader = csv.DictReader(ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#"))
    for row in reader:
        st_raw = (row.get("station") or "").strip().upper()
        icao = st_raw if len(st_raw) == 4 else f"K{st_raw}"
        vt = row.get("valid") or ""
        if not vt:
            continue
        dt = _parse_utc(vt)
        snapped, delta_min = _floor_to_nearest_hour(dt)
        if delta_min > 20.0:
            continue
        # Lowest BKN, OVC, or VV layer defines the official METAR ceiling (in ft AGL).
        ceil_ft = None
        for idx in (1, 2, 3, 4):
            cov = (row.get(f"skyc{idx}") or "").strip().upper()
            hgt = _to_float(row.get(f"skyl{idx}"))
            if cov in ("BKN", "OVC", "VV") and hgt is not None:
                ceil_ft = hgt
                break
        key = (icao, snapped.strftime("%Y-%m-%dT%H:%M:%SZ"))
        obs_map[key] = {
            "source": "iem_live",
            "obs_time_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "delta_min": delta_min,
            "tmp_f": _to_float(row.get("tmpf")),
            "dpt_f": _to_float(row.get("dwpf")),
            "wdir_deg": _to_float(row.get("drct")),
            "wsp_kt": _to_float(row.get("sknt")),
            "vis_sm": _to_float(row.get("vsby")),
            "cover": _sky_cover_max([row.get("skyc1", ""), row.get("skyc2", ""), row.get("skyc3", ""), row.get("skyc4", "")]),
            "ceiling_ft": ceil_ft,
            "p01i": _to_float(row.get("p01i")),
            "wx_string": (row.get("wxcodes") or "").strip().upper(),
        }
    return obs_map


def _parse_awc_vis_and_precip(visib_raw: Any, raw_ob: str | None) -> tuple[float | None, float | None]:
    """Parse visibility (handling AWC's '10+' string) and 1-hr ASOS precip (`Pxxxx` in RMK).

    ASOS AO2 stations report hourly liquid precip as `P0012` (0.12 in) or `P0000` (trace),
    and omit the P-group during dry routine hours.
    """
    vis_sm = None
    if isinstance(visib_raw, (int, float)):
        vis_sm = float(visib_raw)
    elif isinstance(visib_raw, str):
        s = visib_raw.strip().replace("+", "")
        vis_sm = _to_float(s)

    raw = (raw_ob or "").upper()
    if vis_sm is None and " 10SM " in f" {raw} ":
        vis_sm = 10.0

    p01i = None
    m = re.search(r"\bP(\d{4})\b", raw)
    if m:
        p01i = int(m.group(1)) / 100.0
    elif " RMK " in f" {raw} " and "AO2" in raw and not raw.rstrip().endswith("$"):
        # Routine dry AO2 hour with no P-group and no sensor-maintenance flag.
        p01i = 0.0
    return vis_sm, p01i


def _fetch_awc_obs(
    icaos: list[str],
    start_utc: datetime,
    end_utc: datetime,
    include_speci: bool,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch recent routine METARs (up to ~15 days) from NOAA Aviation Weather Center API.

    Used with --fetch-awc or automatically as a reliable NOAA HTTPS fallback when IEM is unreachable.
    """
    import requests

    now = datetime.now(timezone.utc)
    hours = int(math.ceil((now - (start_utc - timedelta(hours=7))).total_seconds() / 3600.0))
    hours = max(6, min(360, hours))

    r = requests.get(
        "https://aviationweather.gov/api/data/metar",
        params={"ids": ",".join(icaos), "format": "json", "hours": str(hours)},
        timeout=(12, 30),
    )
    r.raise_for_status()
    payload = r.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected AWC response type: {type(payload).__name__}")

    obs_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in payload:
        icao = (row.get("icaoId") or "").strip().upper()
        rtype = (row.get("metarType") or "METAR").strip().upper()
        if not include_speci and rtype == "SPECI":
            continue
        rt = row.get("reportTime") or ""
        if not rt or not icao:
            continue
        dt = _parse_utc(rt)
        snapped, delta_min = _floor_to_nearest_hour(dt)
        if delta_min > 20.0:
            continue
        key = (icao, snapped.strftime("%Y-%m-%dT%H:%M:%SZ"))
        prev = obs_map.get(key)
        if prev is not None and delta_min >= prev["delta_min"]:
            continue

        temp_c = _to_float(row.get("temp"))
        dewp_c = _to_float(row.get("dewp"))
        vis_sm, p01i = _parse_awc_vis_and_precip(row.get("visib"), row.get("rawOb"))

        ceil_ft = None
        clouds = row.get("clouds") or []
        for layer in clouds:
            cov = (layer.get("cover") or "").strip().upper()
            base = _to_float(layer.get("base"))
            if cov in ("BKN", "OVC", "VV") and base is not None:
                ceil_ft = base
                break

        obs_map[key] = {
            "source": "awc_live",
            "obs_time_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "delta_min": delta_min,
            "tmp_f": round(temp_c * 9.0 / 5.0 + 32.0, 1) if temp_c is not None else None,
            "dpt_f": round(dewp_c * 9.0 / 5.0 + 32.0, 1) if dewp_c is not None else None,
            "wdir_deg": _to_float(row.get("wdir")),
            "wsp_kt": _to_float(row.get("wspd")),
            "vis_sm": vis_sm,
            "cover": (row.get("cover") or "").strip().upper() or None,
            "ceiling_ft": ceil_ft,
            "p01i": p01i,
            "wx_string": (row.get("wxString") or "").strip().upper(),
        }
    return obs_map


def _load_observations(
    archive_db: Path,
    training_db: Path,
    icaos: list[str],
    start_utc: datetime,
    end_utc: datetime,
    fetch_iem: bool,
    fetch_awc: bool,
    include_speci: bool,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Build (icao, synoptic_hour_utc) -> observation dict from local DBs and optional live fetches."""
    obs_map: dict[tuple[str, str], dict[str, Any]] = {}
    allowed = set(icaos)
    buf_start_s = (start_utc - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    buf_end_s = (end_utc + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Source 1: Archive DB metar_obs (AWC METARs captured every 6 hr; parse raw_ob for 10SM & Pxxxx precip).
    if archive_db.exists():
        conn = sqlite3.connect(archive_db)
        conn.row_factory = sqlite3.Row
        q = "SELECT * FROM metar_obs WHERE obs_time_utc >= ? AND obs_time_utc <= ?"
        for r in conn.execute(q, (buf_start_s, buf_end_s)).fetchall():
            if r["icao"] not in allowed:
                continue
            rtype = (r["report_type"] or "METAR").upper()
            if not include_speci and rtype == "SPECI":
                continue
            dt = _parse_utc(r["obs_time_utc"])
            snapped, delta_min = _floor_to_nearest_hour(dt)
            if delta_min > 20.0:
                continue
            key = (r["icao"], snapped.strftime("%Y-%m-%dT%H:%M:%SZ"))
            prev = obs_map.get(key)
            # Keep the observation closest to the top of the synoptic hour.
            if prev is None or delta_min < prev["delta_min"]:
                vis_parsed, p01i_parsed = _parse_awc_vis_and_precip(r["visib_sm"], r["raw_ob"])
                obs_map[key] = {
                    "source": "archive_awc",
                    "obs_time_utc": r["obs_time_utc"],
                    "delta_min": delta_min,
                    "tmp_f": _to_float(r["temp_f"]),
                    "dpt_f": _to_float(r["dewp_f"]),
                    "wdir_deg": _to_float(r["wdir"]),
                    "wsp_kt": _to_float(r["wspd_kt"]),
                    "vis_sm": vis_parsed,
                    "cover": (r["cover"] or "").strip().upper() or None,
                    "ceiling_ft": _to_float(r["ceiling_ft"]),
                    "p01i": p01i_parsed,
                    "wx_string": (r["wx_string"] or "").strip().upper(),
                }
        conn.close()

    # Source 2: Training DB iem_metar (if present; overrides AWC so p01i precip is populated).
    if training_db.exists():
        conn = sqlite3.connect(training_db)
        conn.row_factory = sqlite3.Row
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='iem_metar'").fetchone()
        if has_tbl:
            q = "SELECT * FROM iem_metar WHERE valid_utc >= ? AND valid_utc <= ?"
            for r in conn.execute(q, (buf_start_s, buf_end_s)).fetchall():
                if r["icao"] not in allowed:
                    continue
                dt = _parse_utc(r["valid_utc"])
                snapped, delta_min = _floor_to_nearest_hour(dt)
                if delta_min > 20.0:
                    continue
                key = (r["icao"], snapped.strftime("%Y-%m-%dT%H:%M:%SZ"))
                obs_map[key] = {
                    "source": "training_iem",
                    "obs_time_utc": r["valid_utc"],
                    "delta_min": delta_min,
                    "tmp_f": _to_float(r["tmpf"]),
                    "dpt_f": _to_float(r["dwpf"]),
                    "wdir_deg": _to_float(r["drct"]),
                    "wsp_kt": _to_float(r["sknt"]),
                    "vis_sm": _to_float(r["vsby"]),
                    "cover": (r["cover_max"] or "").strip().upper() or None,
                    "ceiling_ft": _to_float(r["ceiling_ft"]),
                    "p01i": _to_float(r["p01i"]),
                    "wx_string": (r["wxcodes"] or "").strip().upper(),
                }
        conn.close()

    # Source 3: Optional live AWC METAR fetch (fast official NOAA HTTPS, up to ~15 days).
    if fetch_awc:
        try:
            obs_map.update(_fetch_awc_obs(icaos, start_utc, end_utc, include_speci))
        except Exception as exc:
            print(f"[WARNING] Live AWC fetch failed ({exc}). Continuing with local archive obs.")

    # Source 4: Optional live IEM ASOS fetch (best for multi-week / seasonal look-backs).
    if fetch_iem:
        try:
            live_iem = _fetch_iem_obs(icaos, start_utc, end_utc)
            obs_map.update(live_iem)
        except Exception as exc:
            window_age_days = (datetime.now(timezone.utc) - start_utc).total_seconds() / 86400.0
            if not fetch_awc and window_age_days <= 15.0:
                print(f"[WARNING] Live IEM fetch failed ({exc}). Falling back to NOAA AWC METAR API...")
                try:
                    awc_obs = _fetch_awc_obs(icaos, start_utc, end_utc, include_speci)
                    obs_map.update(awc_obs)
                    print(f"[INFO] Loaded {len(awc_obs)} routine hourly obs from aviationweather.gov fallback.")
                except Exception as awc_exc:
                    print(f"[WARNING] AWC fallback also failed ({awc_exc}). Continuing with local archive obs only.")
            else:
                print(
                    f"[WARNING] Live IEM fetch failed ({exc}). "
                    "Continuing with local archive obs only (P06 precip & some 10+ SM vis obs may be incomplete)."
                )

    # Compute trailing 6-hr observed precip totals (p6_in) for verifying P06 Brier/BSS/AUC.
    for (icao, valid_s), ob in obs_map.items():
        vdt = _parse_utc(valid_s)
        vals = []
        for back in range(0, 6):
            hk = (icao, (vdt - timedelta(hours=back)).strftime("%Y-%m-%dT%H:%M:%SZ"))
            hist = obs_map.get(hk)
            if hist and hist.get("p01i") is not None:
                # Treat trace (< 0.005 in) as 0 so measurable >= 0.01 in matches NWS MOS PoP.
                vals.append(0.0 if hist["p01i"] < 0.005 else float(hist["p01i"]))
        ob["p6_in"] = sum(vals) if len(vals) >= 4 else None

    return obs_map


# ---------------------------------------------------------------------------
# 4. Forecast loading & pairing
# ---------------------------------------------------------------------------

def _load_paired_records(
    archive_db: Path,
    obs_map: dict[tuple[str, str], dict[str, Any]],
    icaos: list[str],
    start_utc: datetime,
    end_utc: datetime,
) -> list[dict[str, Any]]:
    """Load forecasts whose valid_utc falls inside [start_utc, end_utc) and pair with obs.

    Also synthesizes a `raw_rrfs_dmo` record from ext.dmo_* saved inside each RRFS MOS row,
    enabling direct verification of how much value statistical MOS added over raw RRFS!
    """
    if not archive_db.exists():
        raise FileNotFoundError(f"Forecast archive not found: {archive_db}")

    allowed = set(icaos)
    start_s = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_s = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = sqlite3.connect(archive_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT * FROM forecasts
        WHERE valid_utc >= ? AND valid_utc < ?
        ORDER BY cycle_utc, icao, lead_hr, source_mode
        """,
        (start_s, end_s),
    ).fetchall()
    conn.close()

    paired: list[dict[str, Any]] = []
    for r in rows:
        icao = r["icao"]
        if icao not in allowed:
            continue
        obs = obs_map.get((icao, r["valid_utc"]))
        if not obs:
            continue

        raw_col = json.loads(r["raw_json"]) if r["raw_json"] else {}
        ext = raw_col.get("ext") or {}
        src_mode = r["source_mode"]

        # Normalize model family label for clear reporting.
        if src_mode in ("rrfs_refs_mos", "rrfs_mos"):
            model = "RRFS/REFS MOS"
        elif src_mode == "gfs_mav":
            model = "GFS MOS (MAV)"
        elif src_mode == "nbm_nbs":
            model = "NBM (NBS)"
        elif src_mode == "rrfs_dmo":
            model = "Raw RRFS DMO"
        else:
            model = src_mode

        # Wind direction in degrees (MAV encodes tens of degrees: 27 -> 270°; 00 -> calm).
        wdr = r["wdr"]
        wdir_deg = float(wdr) * 10.0 if (wdr is not None and wdr > 0) else None

        paired.append(
            {
                "model": model,
                "source_mode": src_mode,
                "cycle_utc": r["cycle_utc"],
                "icao": icao,
                "lead_hr": int(r["lead_hr"]),
                "valid_utc": r["valid_utc"],
                "obs_source": obs["source"],
                "fcst_tmp_f": _to_float(r["tmp_f"]),
                "fcst_dpt_f": _to_float(r["dpt_f"]),
                "fcst_wsp_kt": _to_float(r["wsp_kt"]),
                "fcst_wdir_deg": wdir_deg,
                "fcst_p06": (_to_float(r["p06"]) / 100.0) if r["p06"] is not None else None,
                "fcst_cld": (r["cld"] or "").strip().upper() or None,
                "fcst_cig": int(r["cig"]) if r["cig"] is not None else None,
                "fcst_vis": int(r["vis"]) if r["vis"] is not None else None,
                "fcst_obv": (r["obv"] or "").strip().upper() or None,
                "fcst_p_bkn": (_to_float(ext.get("mos_p_bkn")) / 100.0) if ext.get("mos_p_bkn") is not None else None,
                "fcst_p_cig3000": (_to_float(ext.get("mos_p_mvfr_cig")) / 100.0) if ext.get("mos_p_mvfr_cig") is not None else None,
                "fcst_p_vis5": (_to_float(ext.get("mos_p_mvfr_vis")) / 100.0) if ext.get("mos_p_mvfr_vis") is not None else None,
                "obs_tmp_f": obs["tmp_f"],
                "obs_dpt_f": obs["dpt_f"],
                "obs_wsp_kt": obs["wsp_kt"],
                "obs_wdir_deg": obs["wdir_deg"],
                "obs_p6_in": obs["p6_in"],
                "obs_cover": obs["cover"],
                "obs_ceiling_ft": obs["ceiling_ft"],
                "obs_vis_sm": obs["vis_sm"],
                "obs_wx": obs["wx_string"],
            }
        )

        # Also emit the embedded raw RRFS DMO baseline saved before MOS calibration.
        # Newer archive rows also include dmo_wdr, dmo_cld, dmo_cig, dmo_vis, and dmo_obv.
        if src_mode in ("rrfs_refs_mos", "rrfs_mos") and ext.get("dmo_tmp_f") is not None:
            dmo_wdr = ext.get("dmo_wdr")
            dmo_wdir_deg = float(dmo_wdr) * 10.0 if (dmo_wdr is not None and dmo_wdr > 0) else None
            paired.append(
                {
                    "model": "Raw RRFS DMO",
                    "source_mode": "rrfs_dmo_embedded",
                    "cycle_utc": r["cycle_utc"],
                    "icao": icao,
                    "lead_hr": int(r["lead_hr"]),
                    "valid_utc": r["valid_utc"],
                    "obs_source": obs["source"],
                    "fcst_tmp_f": _to_float(ext.get("dmo_tmp_f")),
                    "fcst_dpt_f": _to_float(ext.get("dmo_dpt_f")),
                    "fcst_wsp_kt": _to_float(ext.get("dmo_wsp_kt")),
                    "fcst_wdir_deg": dmo_wdir_deg,
                    "fcst_p06": (_to_float(ext.get("dmo_p06")) / 100.0) if ext.get("dmo_p06") is not None else None,
                    "fcst_cld": (str(ext["dmo_cld"]).strip().upper() if ext.get("dmo_cld") else None),
                    "fcst_cig": int(ext["dmo_cig"]) if ext.get("dmo_cig") is not None else None,
                    "fcst_vis": int(ext["dmo_vis"]) if ext.get("dmo_vis") is not None else None,
                    "fcst_obv": (str(ext["dmo_obv"]).strip().upper() if ext.get("dmo_obv") else None),
                    "fcst_p_bkn": None,
                    "fcst_p_cig3000": None,
                    "fcst_p_vis5": None,
                    "obs_tmp_f": obs["tmp_f"],
                    "obs_dpt_f": obs["dpt_f"],
                    "obs_wsp_kt": obs["wsp_kt"],
                    "obs_wdir_deg": obs["wdir_deg"],
                    "obs_p6_in": obs["p6_in"],
                    "obs_cover": obs["cover"],
                    "obs_ceiling_ft": obs["ceiling_ft"],
                    "obs_vis_sm": obs["vis_sm"],
                    "obs_wx": obs["wx_string"],
                }
            )

    return paired


def _filter_n_way_matched(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Restrict records to exact (cycle_utc, icao, valid_utc) keys shared by all active models.

    Automatically upgrades to 4-way matched (`Raw RRFS DMO`, `RRFS/REFS MOS`, `GFS MOS (MAV)`,
    `NBM (NBS)`) whenever NBM rows overlap in the window; otherwise falls back cleanly to 3-way.
    """
    base_req = ["Raw RRFS DMO", "RRFS/REFS MOS", "GFS MOS (MAV)"]
    with_nbm = base_req + ["NBM (NBS)"]

    def _common(req_list: list[str]) -> set[tuple[str, str, str]]:
        req_set = set(req_list)
        seen: dict[tuple[str, str, str], set[str]] = {}
        for rec in records:
            if rec["model"] in req_set:
                seen.setdefault((rec["cycle_utc"], rec["icao"], rec["valid_utc"]), set()).add(rec["model"])
        return {k for k, models in seen.items() if models == req_set}

    common_4 = _common(with_nbm)
    if common_4:
        required_list, common_keys = with_nbm, common_4
    else:
        required_list, common_keys = base_req, _common(base_req)

    required = set(required_list)
    # Keep at most one row per (model, cycle_utc, icao, valid_utc), preferring embedded DMO
    # from the matched MOS row if a standalone legacy `rrfs_dmo` row also exists for that cycle.
    deduped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in records:
        if r["model"] not in required:
            continue
        ck = (r["cycle_utc"], r["icao"], r["valid_utc"])
        if ck not in common_keys:
            continue
        dk = (r["model"],) + ck
        if dk not in deduped or r["source_mode"] == "rrfs_dmo_embedded":
            deduped[dk] = r
    return list(deduped.values()), len(required_list), required_list


# ---------------------------------------------------------------------------
# 5. Summary computation & formatted output
# ---------------------------------------------------------------------------

def _summarize_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all continuous, categorical, and probabilistic scores for one subset of rows."""
    out: dict[str, Any] = {
        "n_rows": len(recs),
        "n_cycles": len({r["cycle_utc"] for r in recs}),
        "n_valid_hours": len({(r["icao"], r["valid_utc"]) for r in recs}),
    }

    # Continuous variables
    for fk, ok, label in (
        ("fcst_tmp_f", "obs_tmp_f", "tmp_f"),
        ("fcst_dpt_f", "obs_dpt_f", "dpt_f"),
        ("fcst_wsp_kt", "obs_wsp_kt", "wsp_kt"),
    ):
        pairs = [(r[fk], r[ok]) for r in recs if r[fk] is not None and r[ok] is not None]
        out[label] = continuous_metrics([p[0] for p in pairs], [p[1] for p in pairs])

    # Circular wind direction error (only when both forecast and observed >= 5 kt)
    wd_pairs = [
        (r["fcst_wdir_deg"], r["obs_wdir_deg"])
        for r in recs
        if r["fcst_wdir_deg"] is not None
        and r["obs_wdir_deg"] is not None
        and r["fcst_wsp_kt"] is not None
        and r["obs_wsp_kt"] is not None
        and r["fcst_wsp_kt"] >= 5.0
        and r["obs_wsp_kt"] >= 5.0
    ]
    out["wdir"] = wind_dir_mae_deg([p[0] for p in wd_pairs], [p[1] for p in wd_pairs])

    # Categorical contingency scores (exact NWS MAV thresholds)
    cld_pairs = [
        (1 if r["fcst_cld"] in ("BK", "OV") else 0, 1 if r["obs_cover"] in ("BKN", "OVC", "VV") else 0)
        for r in recs
        if r["fcst_cld"] is not None and r["obs_cover"] is not None
    ]
    out["cld_bkn_cat"] = contingency_metrics([p[0] for p in cld_pairs], [p[1] for p in cld_pairs])

    cig_pairs = [
        (1 if r["fcst_cig"] <= 5 else 0, 1 if (r["obs_ceiling_ft"] is not None and r["obs_ceiling_ft"] <= 3000.0) else 0)
        for r in recs
        if r["fcst_cig"] is not None and r["obs_cover"] is not None
    ]
    out["cig_mvfr_cat"] = contingency_metrics([p[0] for p in cig_pairs], [p[1] for p in cig_pairs])

    vis_pairs = [
        (1 if r["fcst_vis"] <= 5 else 0, 1 if r["obs_vis_sm"] <= 5.0 else 0)
        for r in recs
        if r["fcst_vis"] is not None and r["obs_vis_sm"] is not None
    ]
    out["vis_mvfr_cat"] = contingency_metrics([p[0] for p in vis_pairs], [p[1] for p in vis_pairs])

    obv_pairs = [
        (1 if r["fcst_obv"] != "N" else 0, 1 if any(k in r["obs_wx"] for k in ("BR", "FG", "HZ", "FU", "DU", "BL")) else 0)
        for r in recs
        if r["fcst_obv"] is not None and r["obs_vis_sm"] is not None
    ]
    out["obv_cat"] = contingency_metrics([p[0] for p in obv_pairs], [p[1] for p in obv_pairs])

    # Probability verification scores
    p06_pairs = [
        (r["fcst_p06"], 1 if r["obs_p6_in"] >= 0.01 else 0)
        for r in recs
        if r["fcst_p06"] is not None and r["obs_p6_in"] is not None
    ]
    out["p06_prob"] = probability_metrics([p[0] for p in p06_pairs], [p[1] for p in p06_pairs])

    for pk, label, obs_fn in (
        ("fcst_p_bkn", "cld_bkn_prob", lambda r: 1 if r["obs_cover"] in ("BKN", "OVC", "VV") else 0 if r["obs_cover"] else None),
        ("fcst_p_cig3000", "cig_mvfr_prob", lambda r: (1 if (r["obs_ceiling_ft"] is not None and r["obs_ceiling_ft"] <= 3000.0) else 0) if r["obs_cover"] else None),
        ("fcst_p_vis5", "vis_mvfr_prob", lambda r: (1 if r["obs_vis_sm"] <= 5.0 else 0) if r["obs_vis_sm"] is not None else None),
    ):
        pairs = []
        for r in recs:
            if r[pk] is None:
                continue
            y = obs_fn(r)
            if y is not None:
                pairs.append((r[pk], y))
        out[label] = probability_metrics([p[0] for p in pairs], [p[1] for p in pairs])

    return out


def _fmt_cont(m: dict[str, Any]) -> str:
    if not m or m.get("n", 0) == 0:
        return "   —   "
    corr_s = f"{m['corr']:.2f}" if m.get("corr") is not None else " — "
    return f"n={m['n']:3d} MAE={m['mae']:4.2f} RMSE={m['rmse']:4.2f} Bias={m['bias']:+5.2f} r={corr_s}"


def _print_report(
    window_label: str,
    obs_source_counts: dict[str, int],
    n_way: int,
    summary_all: dict[str, dict[str, Any]],
    summary_matched: dict[str, dict[str, Any]],
    by_station: dict[str, dict[str, dict[str, Any]]] | None,
    by_lead: dict[str, dict[str, dict[str, Any]]] | None,
) -> None:
    model_order = ["Raw RRFS DMO", "RRFS/REFS MOS", "GFS MOS (MAV)", "NBM (NBS)"]

    print(f"\n=== OPERATIONAL VERIFICATION: {window_label} ===")
    print(f"Obs sources used (hourly slots): {obs_source_counts}")

    def _show_block(title: str, data: dict[str, dict[str, Any]]) -> None:
        if not data:
            return
        print(f"\n--- {title} ---")
        for var_key, var_lbl in (("tmp_f", "TMP (°F)"), ("dpt_f", "DPT (°F)"), ("wsp_kt", "WSP (kt)")):
            print(f"  {var_lbl}:")
            for mname in model_order:
                if mname in data:
                    print(f"    {mname:15s} | {_fmt_cont(data[mname][var_key])}")
        # Wind direction
        print("  WDIR (>=5 kt):")
        for mname in model_order:
            if mname in data and data[mname]["wdir"].get("n", 0) > 0:
                wd = data[mname]["wdir"]
                print(f"    {mname:15s} | n={wd['n']:3d} Circular MAE={wd['mae_deg']:.1f}°")
        # Categorical 2x2 scores
        print("  Categorical Events (2x2 Contingency):")
        for ck, clbl in (
            ("cld_bkn_cat", "CLD >= BKN"),
            ("cig_mvfr_cat", "CIG <= 3000 ft"),
            ("vis_mvfr_cat", "VIS <= 5 SM"),
            ("obv_cat", "OBV (BR/FG/HZ)"),
        ):
            shown = False
            for mname in model_order:
                cm = data.get(mname, {}).get(ck, {})
                if cm.get("n", 0) == 0:
                    continue
                if not shown:
                    print(f"    {clbl}:")
                    shown = True
                pod_s = f"{cm['pod']:.2f}" if cm["pod"] is not None else " — "
                far_s = f"{cm['far']:.2f}" if cm["far"] is not None else " — "
                csi_s = f"{cm['csi']:.2f}" if cm["csi"] is not None else " — "
                fb_s = f"{cm['freq_bias']:.2f}" if cm["freq_bias"] is not None else " — "
                print(
                    f"      {mname:15s} | n={cm['n']:3d} obs={cm['n_obs']:2d} "
                    f"Acc={cm['accuracy']:.2f} POD={pod_s} FAR={far_s} CSI={csi_s} FBias={fb_s}"
                )
        # Probability scores
        has_any_prob = any(
            data.get(m, {}).get(pk, {}).get("n", 0) > 0
            for m in model_order
            for pk in ("p06_prob", "cld_bkn_prob", "cig_mvfr_prob", "vis_mvfr_prob")
        )
        print("  Probabilistic Scores (Brier / BSS / AUC):")
        if not has_any_prob:
            print("    (No P06 precip obs in local metar_obs — re-run with --fetch-iem for P06 Brier/BSS/AUC.)")
        else:
            for pk, plbl in (
                ("p06_prob", "P06 (>=0.01 in)"),
                ("cld_bkn_prob", "P(CLD >= BKN)"),
                ("cig_mvfr_prob", "P(CIG <= 3000 ft)"),
                ("vis_mvfr_prob", "P(VIS <= 5 SM)"),
            ):
                shown = False
                for mname in model_order:
                    pm = data.get(mname, {}).get(pk, {})
                    if pm.get("n", 0) == 0:
                        continue
                    if not shown:
                        print(f"    {plbl}:")
                        shown = True
                    bss_s = f"{pm['bss']:+.3f}" if pm["bss"] is not None else "  —  "
                    auc_s = f"{pm['auc']:.3f}" if pm["auc"] is not None else " — "
                    print(
                        f"      {mname:15s} | n={pm['n']:3d} pos={pm['n_pos']:2d} "
                        f"Brier={pm['brier']:.4f} BSS={bss_s} AUC={auc_s} Bias={pm['prob_bias']:+.3f}"
                    )

    if summary_matched:
        n_c = next(iter(summary_matched.values()))["n_cycles"]
        n_v = next(iter(summary_matched.values()))["n_valid_hours"]
        _show_block(f"{n_way}-Way Matched Apples-to-Apples (same cycle, station & valid hr | {n_c} cycles, {n_v} valid slots)", summary_matched)
    else:
        print("\n(No overlapping matched cycle/station/valid slots found in this window.)")

    _show_block("All Available Paired Rows per Model", summary_all)

    if by_station:
        print(f"\n--- By Station ({n_way}-Way Matched Continuous RMSE / Bias) ---")
        for icao, mdict in sorted(by_station.items()):
            print(f"  {icao}:")
            for var_key, var_lbl in (("tmp_f", "TMP"), ("dpt_f", "DPT"), ("wsp_kt", "WSP")):
                parts = []
                for mname in model_order:
                    m = mdict.get(mname, {}).get(var_key, {})
                    if m.get("n", 0) > 0:
                        parts.append(f"{mname}: MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} Bias={m['bias']:+.2f} (n={m['n']})")
                if parts:
                    print(f"    {var_lbl:3s} | " + "  |  ".join(parts))

    if by_lead:
        print(f"\n--- By Lead-Hour Bin ({n_way}-Way Matched Continuous RMSE / Bias) ---")
        for blbl, mdict in by_lead.items():
            print(f"  {blbl}:")
            for var_key, var_lbl in (("tmp_f", "TMP"), ("dpt_f", "DPT"), ("wsp_kt", "WSP")):
                parts = []
                for mname in model_order:
                    m = mdict.get(mname, {}).get(var_key, {})
                    if m.get("n", 0) > 0:
                        parts.append(f"{mname}: MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} Bias={m['bias']:+.2f} (n={m['n']})")
                if parts:
                    print(f"    {var_lbl:3s} | " + "  |  ".join(parts))
    print()


def _flatten_summary_rows(
    window_label: str,
    summary_matched: dict[str, dict[str, Any]],
    summary_all: dict[str, dict[str, Any]],
    by_station: dict[str, dict[str, dict[str, Any]]] | None,
    by_lead: dict[str, dict[str, dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    """Flatten all printed summary error metrics into Excel/Sheets-friendly CSV rows."""
    model_order = ["Raw RRFS DMO", "RRFS/REFS MOS", "GFS MOS (MAV)", "NBM (NBS)"]
    rows: list[dict[str, Any]] = []

    def _add_block(scope: str, group: str, block: dict[str, dict[str, Any]]) -> None:
        if not block:
            return
        models = [m for m in model_order if m in block] + [m for m in sorted(block) if m not in model_order]
        for mname in models:
            data = block[mname]
            # Continuous variables (TMP, DPT, WSP)
            for key, label in (("tmp_f", "TMP_F"), ("dpt_f", "DPT_F"), ("wsp_kt", "WSP_kt")):
                m = data.get(key, {})
                if m.get("n", 0) > 0:
                    rows.append({
                        "window": window_label, "scope": scope, "group": group, "model": mname,
                        "metric_type": "continuous", "variable": label, "n": m["n"], "n_events": "",
                        "bias": m["bias"], "mae": m["mae"], "rmse": m["rmse"], "corr": m.get("corr", ""),
                        "wdir_mae_deg": "", "accuracy": "", "pod": "", "far": "", "csi": "", "freq_bias": "",
                        "brier": "", "brier_climo": "", "bss": "", "auc": "", "prob_bias": "",
                    })
            # Wind direction (speeds >= 5 kt)
            wd = data.get("wdir", {})
            if wd.get("n", 0) > 0:
                rows.append({
                    "window": window_label, "scope": scope, "group": group, "model": mname,
                    "metric_type": "wind_dir", "variable": "WDIR_ge_5kt", "n": wd["n"], "n_events": "",
                    "bias": "", "mae": "", "rmse": "", "corr": "",
                    "wdir_mae_deg": wd["mae_deg"], "accuracy": "", "pod": "", "far": "", "csi": "", "freq_bias": "",
                    "brier": "", "brier_climo": "", "bss": "", "auc": "", "prob_bias": "",
                })
            # 2x2 categorical contingency events
            for key, label in (
                ("cld_bkn_cat", "CLD_ge_BKN"),
                ("cig_mvfr_cat", "CIG_le_3000ft"),
                ("vis_mvfr_cat", "VIS_le_5SM"),
                ("obv_cat", "OBV_BR_FG_HZ"),
            ):
                cm = data.get(key, {})
                if cm.get("n", 0) > 0:
                    rows.append({
                        "window": window_label, "scope": scope, "group": group, "model": mname,
                        "metric_type": "categorical", "variable": label, "n": cm["n"], "n_events": cm["n_obs"],
                        "bias": "", "mae": "", "rmse": "", "corr": "", "wdir_mae_deg": "",
                        "accuracy": cm["accuracy"],
                        "pod": cm["pod"] if cm["pod"] is not None else "",
                        "far": cm["far"] if cm["far"] is not None else "",
                        "csi": cm["csi"] if cm["csi"] is not None else "",
                        "freq_bias": cm["freq_bias"] if cm["freq_bias"] is not None else "",
                        "brier": "", "brier_climo": "", "bss": "", "auc": "", "prob_bias": "",
                    })
            # Probabilistic metrics
            for key, label in (
                ("p06_prob", "P06_ge_0.01in"),
                ("cld_bkn_prob", "P_CLD_ge_BKN"),
                ("cig_mvfr_prob", "P_CIG_le_3000ft"),
                ("vis_mvfr_prob", "P_VIS_le_5SM"),
            ):
                pm = data.get(key, {})
                if pm.get("n", 0) > 0:
                    rows.append({
                        "window": window_label, "scope": scope, "group": group, "model": mname,
                        "metric_type": "probability", "variable": label, "n": pm["n"], "n_events": pm["n_pos"],
                        "bias": "", "mae": "", "rmse": "", "corr": "", "wdir_mae_deg": "",
                        "accuracy": "", "pod": "", "far": "", "csi": "", "freq_bias": "",
                        "brier": pm["brier"], "brier_climo": pm["brier_climo"],
                        "bss": pm["bss"] if pm["bss"] is not None else "",
                        "auc": pm["auc"] if pm["auc"] is not None else "",
                        "prob_bias": pm["prob_bias"],
                    })

    _add_block("matched_apples_to_apples", "ALL", summary_matched)
    _add_block("all_available", "ALL", summary_all)
    if by_station:
        for icao, mdict in sorted(by_station.items()):
            _add_block("by_station", icao, mdict)
    if by_lead:
        for blbl, mdict in by_lead.items():
            _add_block("by_lead", blbl, mdict)
    return rows


def _append_history_csv(
    path: Path,
    window_label: str,
    start_utc: datetime,
    end_utc: datetime,
    n_way: int,
    summary_matched: dict[str, dict[str, Any]],
) -> int:
    """Append one compact dated row per model to a rolling verification-history CSV.

    Built for presentation trend charts (e.g., plotting weekly RRFS/REFS MOS vs. GFS MAV
    vs. NBM skill progression from late December 2026 through April 2027).
    """
    if not summary_matched:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_order = ["Raw RRFS DMO", "RRFS/REFS MOS", "GFS MOS (MAV)", "NBM (NBS)"]
    models = [m for m in model_order if m in summary_matched]
    fields = [
        "run_utc", "window", "start_utc", "end_utc", "n_way", "n_cycles", "n_rows", "model",
        "tmp_mae", "tmp_rmse", "tmp_bias", "dpt_mae", "dpt_rmse", "dpt_bias",
        "wsp_mae", "wsp_rmse", "wsp_bias", "wdir_mae_deg",
        "p06_n", "p06_brier", "p06_bss", "p06_auc",
        "cld_csi", "cld_fbias", "cig_csi", "cig_fbias", "vis_csi", "vis_fbias", "obv_csi", "obv_fbias",
        "cld_brier", "cig_brier", "vis_brier",
    ]
    write_hdr = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        for mname in models:
            d = summary_matched[mname]
            w.writerow({
                "run_utc": run_ts,
                "window": window_label,
                "start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_way": n_way,
                "n_cycles": d.get("n_cycles", 0),
                "n_rows": d.get("n_rows", 0),
                "model": mname,
                "tmp_mae": d["tmp_f"].get("mae", ""),
                "tmp_rmse": d["tmp_f"].get("rmse", ""),
                "tmp_bias": d["tmp_f"].get("bias", ""),
                "dpt_mae": d["dpt_f"].get("mae", ""),
                "dpt_rmse": d["dpt_f"].get("rmse", ""),
                "dpt_bias": d["dpt_f"].get("bias", ""),
                "wsp_mae": d["wsp_kt"].get("mae", ""),
                "wsp_rmse": d["wsp_kt"].get("rmse", ""),
                "wsp_bias": d["wsp_kt"].get("bias", ""),
                "wdir_mae_deg": d["wdir"].get("mae_deg", ""),
                "p06_n": d["p06_prob"].get("n", ""),
                "p06_brier": d["p06_prob"].get("brier", ""),
                "p06_bss": d["p06_prob"].get("bss", ""),
                "p06_auc": d["p06_prob"].get("auc", ""),
                "cld_csi": d["cld_bkn_cat"].get("csi", ""),
                "cld_fbias": d["cld_bkn_cat"].get("freq_bias", ""),
                "cig_csi": d["cig_mvfr_cat"].get("csi", ""),
                "cig_fbias": d["cig_mvfr_cat"].get("freq_bias", ""),
                "vis_csi": d["vis_mvfr_cat"].get("csi", ""),
                "vis_fbias": d["vis_mvfr_cat"].get("freq_bias", ""),
                "obv_csi": d["obv_cat"].get("csi", ""),
                "obv_fbias": d["obv_cat"].get("freq_bias", ""),
                "cld_brier": d["cld_bkn_prob"].get("brier", ""),
                "cig_brier": d["cig_mvfr_prob"].get("brier", ""),
                "vis_brier": d["vis_mvfr_prob"].get("brier", ""),
            })
    return len(models)


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify archived RRFS/REFS MOS, Raw RRFS DMO, and GFS MAV forecasts against METAR obs."
    )
    p.add_argument("--days", type=int, help="Look back N days from now (UTC). Default: 3.")
    p.add_argument("--start", help="Start UTC date/timestamp (YYYY-MM-DD or ISO-8601).")
    p.add_argument("--end", help="End UTC date/timestamp (bare YYYY-MM-DD is inclusive).")
    p.add_argument("--season", choices=["DJF", "MAM", "JJA", "SON"], help="Meteorological season shortcut.")
    p.add_argument("--year", type=int, help="Season year (e.g., --season MAM --year 2027).")
    p.add_argument("--stations", help="Comma-separated ICAO subset (default: all configured stations).")
    p.add_argument("--archive-db", type=Path, default=DEFAULT_ARCHIVE_DB, help="Live forecast SQLite path.")
    p.add_argument("--training-db", type=Path, default=DEFAULT_TRAINING_DB, help="Training SQLite path (for iem_metar p01i).")
    p.add_argument("--fetch-awc", action="store_true", help="Pull recent :53 METARs + RMK Pxxxx precip from NOAA AWC (up to ~15 days).")
    p.add_argument("--fetch-iem", action="store_true", help="Pull :53 ASOS obs + p01i precip from IEM (best for seasonal look-backs; falls back to AWC <=15d).")
    p.add_argument("--include-speci", action="store_true", help="Include SPECI obs from archive (default: routine METAR only).")
    p.add_argument("--by-station", action="store_true", help="Print per-station RMSE/MAE/Bias breakdown.")
    p.add_argument("--by-lead", action="store_true", help="Print lead-hour bucket breakdown (f006-24, f027-48, f051-72).")
    p.add_argument("--json-out", type=Path, help="Optional path to save structured JSON summary.")
    p.add_argument("--summary-csv-out", type=Path, help="Optional path to save the printed summary error metrics as a flat CSV.")
    p.add_argument("--history-csv", type=Path, help="Optional CSV file to APPEND one dated snapshot row per model (for weekly trend tracking).")
    p.add_argument("--csv-out", type=Path, help="Optional path to export raw matched forecast-obs rows as CSV.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start_utc, end_utc, window_label = _resolve_window(args)

    settings = load_settings()
    all_stations = load_stations()
    if args.stations:
        want = {s.strip().upper() for s in args.stations.split(",") if s.strip()}
        icaos = [s.icao for s in all_stations if s.icao in want]
    else:
        icaos = [s.icao for s in all_stations]

    if not icaos:
        raise SystemExit("No valid stations selected.")

    # Resolve archive DB from settings if user left default untouched.
    archive_db = args.archive_db
    if archive_db == DEFAULT_ARCHIVE_DB:
        archive_db = Path(settings["paths"]["archive_dir"]) / "mos_archive.sqlite"

    obs_map = _load_observations(
        archive_db=archive_db,
        training_db=args.training_db,
        icaos=icaos,
        start_utc=start_utc,
        end_utc=end_utc,
        fetch_iem=args.fetch_iem,
        fetch_awc=args.fetch_awc,
        include_speci=args.include_speci,
    )
    obs_source_counts: dict[str, int] = {}
    for (_, vs), ob in obs_map.items():
        vdt = _parse_utc(vs)
        if start_utc <= vdt < end_utc:
            obs_source_counts[ob["source"]] = obs_source_counts.get(ob["source"], 0) + 1

    records = _load_paired_records(archive_db, obs_map, icaos, start_utc, end_utc)
    if not records:
        print(f"\nNo matched forecast/observation pairs found for: {window_label}")
        print(f"Obs slots in window: {sum(obs_source_counts.values())} {obs_source_counts}")
        return 0

    matched, n_way, matched_models = _filter_n_way_matched(records)

    def _group_by_model(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        models = sorted({r["model"] for r in rows})
        return {m: _summarize_group([r for r in rows if r["model"] == m]) for m in models}

    summary_all = _group_by_model(records)
    summary_matched = _group_by_model(matched) if matched else {}

    by_station = None
    if args.by_station and matched:
        by_station = {
            icao: _group_by_model([r for r in matched if r["icao"] == icao])
            for icao in icaos
            if any(r["icao"] == icao for r in matched)
        }

    by_lead = None
    if args.by_lead and matched:
        by_lead = {}
        for blbl, lo, hi in LEAD_BINS:
            sub = [r for r in matched if lo <= r["lead_hr"] <= hi]
            if sub:
                by_lead[blbl] = _group_by_model(sub)

    _print_report(window_label, obs_source_counts, n_way, summary_all, summary_matched, by_station, by_lead)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "window": window_label,
            "start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stations": icaos,
            "obs_source_counts": obs_source_counts,
            "n_way": n_way,
            "matched_models": matched_models,
            "matched_apples_to_apples": summary_matched,
            # Keep legacy alias key so older readers keep working seamlessly.
            "three_way_matched": summary_matched,
            "all_available": summary_all,
            "by_station": by_station,
            "by_lead": by_lead,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {args.json_out}")

    if args.history_csv:
        n_app = _append_history_csv(args.history_csv, window_label, start_utc, end_utc, n_way, summary_matched)
        print(f"Appended {n_app} row(s) -> {args.history_csv}")

    if args.summary_csv_out:
        summary_rows = _flatten_summary_rows(window_label, summary_matched, summary_all, by_station, by_lead)
        _write_csv(args.summary_csv_out, summary_rows)
        print(f"Saved summary error CSV -> {args.summary_csv_out} ({len(summary_rows)} rows)")

    if args.csv_out:
        _write_csv(args.csv_out, matched if matched else records)
        print(f"Saved matched pairs CSV -> {args.csv_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
