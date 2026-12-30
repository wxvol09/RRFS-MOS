"""Configuration loader with environment-variable overrides for local, CI & GCP runs.

Config files (relative to repo root):
  - `config/settings.json`: data endpoints, cycle hours, worker counts, default paths.
  - `config/stations.json`: ICAO list, lat/lon, station elevation (m), timezone, WMO ID, TAF flag.

Supported environment overrides (handy for Docker / GCP Cloud Run / testing):
  - `MOS_SETTINGS_PATH` : alternate settings JSON path
  - `MOS_STATIONS_PATH` : alternate stations JSON path
  - `MOS_OUTPUT_DIR`    : override `data/latest` output directory
  - `MOS_ARCHIVE_DIR`   : override `data/archive` SQLite directory
  - `MOS_CACHE_DIR`     : override `data/cache` grid-cache directory
  - `MOS_REFS_ENABLED`  : `"1"/"true"/"yes"` or `"0"/"false"/"no"`

Troubleshooting:
  - When adding a new station to `config/stations.json`, delete `data/cache/rrfs_station_grid.json`
    (or let `extract_points.py` append it on the next run) and retrain MOS before expecting
    station-specific Ridge equations (`rrfs_only` / `rrfs_refs`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


@dataclass(frozen=True)
class Station:
    icao: str
    name: str
    state: str
    lat: float
    lon: float
    elev_m: float
    tz: str
    wmo_id: str | None = None
    has_taf: bool = False

    @property
    def elev_ft(self) -> int:
        return int(round(self.elev_m * 3.28084))


def _resolve_path(raw: str, default_base: Path = PROJECT_ROOT) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (default_base / p)


def load_settings(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or Path(os.environ.get("MOS_SETTINGS_PATH", CONFIG_DIR / "settings.json"))
    with cfg_path.open("r", encoding="utf-8") as f:
        settings: dict[str, Any] = json.load(f)

    # Allow clean environment-variable overrides for GCP Cloud Run / CI
    paths = settings.setdefault("paths", {})
    paths["output_dir"] = str(_resolve_path(os.environ.get("MOS_OUTPUT_DIR", paths.get("output_dir", "data/latest"))))
    paths["archive_dir"] = str(_resolve_path(os.environ.get("MOS_ARCHIVE_DIR", paths.get("archive_dir", "data/archive"))))
    paths["cache_dir"] = str(_resolve_path(os.environ.get("MOS_CACHE_DIR", paths.get("cache_dir", "data/cache"))))

    if os.environ.get("MOS_REFS_ENABLED") is not None:
        settings.setdefault("refs", {})["enabled"] = os.environ["MOS_REFS_ENABLED"].lower() in ("1", "true", "yes")

    return settings


def load_stations(path: Path | None = None, only: list[str] | None = None) -> list[Station]:
    st_path = path or Path(os.environ.get("MOS_STATIONS_PATH", CONFIG_DIR / "stations.json"))
    with st_path.open("r", encoding="utf-8") as f:
        raw_list = json.load(f)

    stations = [Station(**item) for item in raw_list]
    if only:
        wanted = {s.strip().upper() for s in only if s.strip()}
        stations = [s for s in stations if s.icao.upper() in wanted]
        missing = wanted - {s.icao.upper() for s in stations}
        if missing:
            raise ValueError(f"Unknown station(s) not in {st_path}: {sorted(missing)}")
    return stations
