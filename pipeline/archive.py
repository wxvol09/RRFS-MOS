"""SQLite archive for accumulating matched RRFS/REFS forecasts, GFS MAV, and METAR obs.

Tables inside `data/archive/mos_archive.sqlite`:
  - `forecasts`: Primary key `(source_mode, cycle_utc, icao, lead_hr)`.
      Stores `rrfs_refs_mos` / `rrfs_mos`, `gfs_mav`, and legacy `rrfs_dmo`.
      The `raw_json` column holds the full MAV column dict including `ext.dmo_*` (pre-MOS
      values) and `ext.mos_p_*` probabilities, which `verify_forecasts.py` reads directly.
  - `metar_obs`: Primary key `(icao, obs_time_utc)`.
      Stores AWC METAR/SPECI snapshots fetched during each 6-hr pipeline run.
      NOTE: `visib_sm` is stored as REAL; AWC returns `"10+"` as a string, so `10+ SM` rows
      are saved as NULL here (raw text remains in `raw_ob`, and `verify_forecasts.py` parses
      `raw_ob` / `Pxxxx` remarks automatically).

Troubleshooting:
  - Re-running the same cycle safely overwrites existing rows via `INSERT OR REPLACE`.
  - GitHub Actions commits this file after every 6-hr run (`run_mos.yml`); run `git pull`
    locally before running `pipeline.verify_forecasts` so you score the newest runs.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS forecasts (
    source_mode   TEXT NOT NULL,
    cycle_utc     TEXT NOT NULL,
    icao          TEXT NOT NULL,
    lead_hr       INTEGER NOT NULL,
    valid_utc     TEXT NOT NULL,
    tmp_f         INTEGER,
    tmp_grid_f    REAL,
    dpt_f         INTEGER,
    dpt_grid_f    REAL,
    rh_pct        REAL,
    tcdc_pct      REAL,
    cld           TEXT,
    wdr           INTEGER,
    wsp_kt        INTEGER,
    gust_kt       REAL,
    p06           INTEGER,
    p12           INTEGER,
    q06           INTEGER,
    q12           INTEGER,
    qpf06_in      REAL,
    qpf12_in      REAL,
    snw24_in      REAL,
    poz           INTEGER,
    pos           INTEGER,
    typ           TEXT,
    cig           INTEGER,
    ceil_ft       INTEGER,
    vis           INTEGER,
    vis_sm        REAL,
    obv           TEXT,
    cape_jkg      REAL,
    refc_dbz      REAL,
    raw_json      TEXT,
    PRIMARY KEY (source_mode, cycle_utc, icao, lead_hr)
);

CREATE TABLE IF NOT EXISTS metar_obs (
    icao          TEXT NOT NULL,
    obs_time_utc  TEXT NOT NULL,
    report_type   TEXT,
    temp_f        REAL,
    dewp_f        REAL,
    wdir          INTEGER,
    wspd_kt       INTEGER,
    wgst_kt       INTEGER,
    visib_sm      REAL,
    cover         TEXT,
    ceiling_ft    INTEGER,
    flt_cat       TEXT,
    altim_hpa     REAL,
    wx_string     TEXT,
    raw_ob        TEXT,
    PRIMARY KEY (icao, obs_time_utc)
);

CREATE INDEX IF NOT EXISTS idx_forecasts_valid ON forecasts (icao, valid_utc);
CREATE INDEX IF NOT EXISTS idx_obs_icao_time ON metar_obs (icao, obs_time_utc);
"""


def _connect(archive_dir: Path) -> sqlite3.Connection:
    archive_dir.mkdir(parents=True, exist_ok=True)
    db_path = archive_dir / "mos_archive.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    return conn


def archive_station_forecast(archive_dir: Path, station_data: dict[str, Any], source_mode_override: str | None = None) -> int:
    """Upsert forecast columns into SQLite archive. Returns rows written."""
    source_mode = source_mode_override or station_data.get("source_mode", "rrfs_dmo")
    cycle_utc = station_data["cycle_utc"]
    icao = station_data["icao"]
    rows = []
    for col in station_data.get("columns", []):
        ext = col.get("ext") or {}
        rows.append(
            (
                source_mode,
                cycle_utc,
                icao,
                col["lead_hr"],
                col["valid_utc"],
                col.get("tmp_f"),
                ext.get("tmp_grid_f"),
                col.get("dpt_f"),
                ext.get("dpt_grid_f"),
                ext.get("rh_pct"),
                ext.get("tcdc_pct"),
                col.get("cld"),
                col.get("wdr"),
                col.get("wsp_kt"),
                ext.get("gust_kt"),
                col.get("p06"),
                col.get("p12"),
                col.get("q06"),
                col.get("q12"),
                ext.get("qpf06_in"),
                ext.get("qpf12_in"),
                ext.get("snw24_in"),
                col.get("poz"),
                col.get("pos"),
                col.get("typ"),
                col.get("cig"),
                ext.get("ceil_ft"),
                col.get("vis"),
                ext.get("vis_sm"),
                col.get("obv"),
                ext.get("cape_jkg"),
                ext.get("refc_dbz"),
                json.dumps(col),
            )
        )

    conn = _connect(archive_dir)
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO forecasts (
                source_mode, cycle_utc, icao, lead_hr, valid_utc,
                tmp_f, tmp_grid_f, dpt_f, dpt_grid_f, rh_pct, tcdc_pct, cld,
                wdr, wsp_kt, gust_kt, p06, p12, q06, q12, qpf06_in, qpf12_in, snw24_in,
                poz, pos, typ, cig, ceil_ft, vis, vis_sm, obv, cape_jkg, refc_dbz, raw_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def _parse_visib_sm(val: Any) -> float | None:
    """Convert AWC visibility (number or string like '10+') into a float statute-mile value.

    AWC returns '10+' as a string rather than a float; stripping '+' ensures clear/unlimited
    visibility hours are stored properly in `metar_obs` instead of becoming NULL.
    """
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace("+", "")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def archive_metars(archive_dir: Path, metars_by_icao: dict[str, list[dict[str, Any]]]) -> int:
    """Upsert METAR observations into SQLite archive. Returns rows written."""
    rows = []
    for icao, obs_list in metars_by_icao.items():
        for o in obs_list:
            if not o.get("obs_time_utc"):
                continue
            rows.append(
                (
                    icao,
                    o["obs_time_utc"],
                    o.get("report_type"),
                    o.get("temp_f"),
                    o.get("dewp_f"),
                    o.get("wdir") if isinstance(o.get("wdir"), int) else None,
                    o.get("wspd_kt"),
                    o.get("wgst_kt"),
                    _parse_visib_sm(o.get("visib_sm")),
                    o.get("cover"),
                    o.get("ceiling_ft"),
                    o.get("flt_cat"),
                    o.get("altim_hpa"),
                    o.get("wx_string"),
                    o.get("raw"),
                )
            )
    if not rows:
        return 0

    conn = _connect(archive_dir)
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO metar_obs (
                icao, obs_time_utc, report_type, temp_f, dewp_f,
                wdir, wspd_kt, wgst_kt, visib_sm, cover, ceiling_ft,
                flt_cat, altim_hpa, wx_string, raw_ob
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def get_archive_stats(archive_dir: Path) -> dict[str, Any]:
    db_path = archive_dir / "mos_archive.sqlite"
    if not db_path.exists():
        return {"forecast_rows": 0, "rrfs_cycles": 0, "metar_rows": 0}
    conn = sqlite3.connect(db_path)
    try:
        # Count all active RRFS/REFS forecast rows (MOS + legacy DMO), excluding comparison feeds (gfs_mav, nbm_nbs).
        fc_rows = conn.execute(
            "SELECT COUNT(*) FROM forecasts WHERE source_mode IN ('rrfs_refs_mos', 'rrfs_mos', 'rrfs_dmo')"
        ).fetchone()[0]
        rrfs_cycles = conn.execute(
            "SELECT COUNT(DISTINCT cycle_utc) FROM forecasts WHERE source_mode IN ('rrfs_refs_mos', 'rrfs_mos', 'rrfs_dmo')"
        ).fetchone()[0]
        obs_rows = conn.execute("SELECT COUNT(*) FROM metar_obs").fetchone()[0]
        return {
            "forecast_rows": int(fc_rows),
            "rrfs_cycles": int(rrfs_cycles),
            "metar_rows": int(obs_rows),
        }
    finally:
        conn.close()
