"""Backfill historical NBM NBS text bulletins into `data/archive/mos_archive.sqlite`.

Scans all RRFS MOS cycles already stored in `mos_archive.sqlite` that do not yet have
corresponding `nbm_nbs` rows, fetches exact matching `blend_nbstx.tCCz` files from
`noaa-nbm-grib2-pds` on AWS S3, and upserts them with `source_mode = 'nbm_nbs'`.

Usage (from c:\\Python\\mos):
  python -m pipeline.backfill_nbm
"""

from __future__ import annotations

import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from .archive import archive_station_forecast
from .config import load_settings, load_stations
from .fetch_obs_and_gfs import fetch_nbm_nbs
from .fetch_rrfs import MAV_LEAD_HOURS

logger = logging.getLogger("backfill_nbm")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    settings = load_settings()
    stations = load_stations()
    archive_dir = Path(settings["paths"]["archive_dir"])
    db_path = archive_dir / "mos_archive.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"Archive DB not found: {db_path}")

    conn = sqlite3.connect(db_path)
    rrfs_cycles = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT cycle_utc FROM forecasts WHERE source_mode IN ('rrfs_refs_mos', 'rrfs_mos') ORDER BY cycle_utc"
        ).fetchall()
    ]
    existing_nbm = {
        r[0]
        for r in conn.execute("SELECT DISTINCT cycle_utc FROM forecasts WHERE source_mode='nbm_nbs'").fetchall()
    }
    conn.close()

    missing = [c for c in rrfs_cycles if c not in existing_nbm]
    logger.info("Found %d RRFS MOS cycles; %d missing NBM NBS benchmark rows.", len(rrfs_cycles), len(missing))
    if not missing:
        return 0

    keep_leads = set(MAV_LEAD_HOURS)
    written_cycles = 0
    for cyc_s in missing:
        cyc_dt = datetime.strptime(cyc_s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        nbm_map = fetch_nbm_nbs(stations, settings, preferred_cycle=cyc_dt, keep_leads=keep_leads, strict_cycle=True)
        if not nbm_map:
            logger.warning("Skipping %s (no NBM NBS found on S3)", cyc_s)
            continue
        rows = 0
        for st in stations:
            if st.icao in nbm_map and nbm_map[st.icao].get("columns"):
                rows += archive_station_forecast(archive_dir, nbm_map[st.icao], source_mode_override="nbm_nbs")
        if rows:
            written_cycles += 1
            logger.info("Archived NBM NBS for %s (%d rows)", cyc_s, rows)

    logger.info("Done. Backfilled %d/%d cycles.", written_cycles, len(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
