"""Lightweight hourly METAR updater (stdlib + requests only, zero GRIB2/eccodes needed).

Fetches the newest METAR/SPECI for all configured stations from aviationweather.gov
and writes data/latest/metar_live.json (plus refreshes summary badges in index.json).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_settings, load_stations
from .fetch_obs_and_gfs import fetch_latest_metars

logger = logging.getLogger("update_metar")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    settings = load_settings()
    stations = load_stations()
    output_dir = Path(settings["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    metars = fetch_latest_metars(stations, settings)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    latest_by_icao = {}
    for st in stations:
        obs_list = metars.get(st.icao, [])
        if obs_list:
            latest_by_icao[st.icao] = obs_list[0]

    payload = {
        "updated_utc": now_utc,
        "source": "aviationweather.gov",
        "stations": latest_by_icao,
    }
    out_path = output_dir / "metar_live.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote %s (%d stations)", out_path, len(latest_by_icao))

    # Also update tab summary badges in index.json when present.
    index_path = output_dir / "index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        for st_entry in idx.get("stations", []):
            obs = latest_by_icao.get(st_entry.get("icao"))
            if obs:
                st_entry["latest_flt_cat"] = obs.get("flt_cat")
                st_entry["latest_temp_f"] = obs.get("temp_f")
        idx["metar_updated_utc"] = now_utc
        index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")
        logger.info("Updated METAR badges in %s", index_path)

    for icao, obs in latest_by_icao.items():
        logger.info("  %s | %s | %s", icao, obs.get("obs_time_utc"), obs.get("raw"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
