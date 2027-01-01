"""CLI entrypoint for the RRFS/REFS MAV-formatted MOS / DMO pipeline.

End-to-end execution order (run via `python -m pipeline.run_pipeline`):
  1. Discover latest complete 00/06/12/18Z cycle (`f072.idx` on S3, fallback NOMADS).
  2. Byte-range fetch RRFS 3-km 2dfld GRIB2 messages (21 MAV leads: f006..f060 3h, f066, f072).
  3. Extract station points via cached IDW bilinear weights (`data/cache/rrfs_station_grid.json`).
  4. Fetch REFS `ensprod` predictors (`f006..f060`, optional graceful fallback if missing).
  5. Fetch live AWC METARs + official GFS MOS (MAV) for dashboard side-by-side comparison.
  6. Build Phase 1 DMO baseline -> overlay trained MOS equations (`mos_equations.json`) ->
     format exact 69-col MAV text -> write `data/latest/` JSON/TXT + upsert `mos_archive.sqlite`.

Troubleshooting:
  - Use `--raw-dmo-only` to isolate model/GRIB issues from MOS equation calibration issues.
  - Use `--skip-refs`, `--skip-gfs`, `--skip-metar`, or `--skip-archive` to isolate slow feeds.
  - Scheduled via `.github/workflows/run_mos.yml` at `0 3,9,15,21 * * *` UTC.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .archive import archive_metars, archive_station_forecast, get_archive_stats
from .config import load_settings, load_stations
from .extract_points import extract_cycle_points
from .fetch_obs_and_gfs import fetch_gfs_mav, fetch_latest_metars, fetch_nbm_nbs
from .fetch_refs import fetch_refs_cycle_points
from .fetch_rrfs import MAV_LEAD_HOURS, discover_latest_cycle, fetch_cycle_messages
from .format_mav import format_mav_text
from .mos_equations import apply_mos_equations, load_mos_equations
from .mos_phase1 import build_station_mav_forecast

logger = logging.getLogger("rrfs_mos")


def _parse_cycle_args(date_str: str | None, cycle_str: int | None, settings: dict[str, Any]) -> tuple[datetime, str]:
    if date_str is not None and cycle_str is not None:
        dt = datetime.strptime(f"{date_str} {cycle_str:02d}", "%Y%m%d %H").replace(tzinfo=timezone.utc)
        return dt, "s3"
    if (date_str is None) ^ (cycle_str is None):
        raise ValueError("Provide both --date YYYYMMDD and --cycle HH, or omit both to auto-detect latest.")
    return discover_latest_cycle(settings)


def run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    settings = load_settings()
    only = [s.strip() for s in args.stations.split(",")] if args.stations else None
    stations = load_stations(only=only)

    output_dir = Path(settings["paths"]["output_dir"])
    archive_dir = Path(settings["paths"]["archive_dir"])
    cache_dir = Path(settings["paths"]["cache_dir"])
    stations_out_dir = output_dir / "stations"
    stations_out_dir.mkdir(parents=True, exist_ok=True)

    cycle_dt, source = _parse_cycle_args(args.date, args.cycle, settings)
    if args.source:
        source = args.source

    logger.info("Running RRFS MOS pipeline | cycle=%s | source=%s | stations=%s", cycle_dt.strftime("%Y-%m-%d %HZ"), source, [s.icao for s in stations])

    # Step 1: Fetch RRFS GRIB2 byte ranges (include terrain only if cache missing/incomplete).
    grid_cache = cache_dir / "rrfs_station_grid.json"
    need_terrain = True
    if grid_cache.exists():
        try:
            cached = json.loads(grid_cache.read_text(encoding="utf-8"))
            cached_st = cached.get("stations", {})
            need_terrain = any(
                (s.icao not in cached_st) or (cached_st[s.icao].get("grid_elev_m") is None)
                for s in stations
            )
        except Exception:
            need_terrain = True

    cycle_messages = fetch_cycle_messages(
        cycle_dt=cycle_dt,
        lead_hours=MAV_LEAD_HOURS,
        settings=settings,
        source=source,
        need_terrain=need_terrain,
    )

    # Step 2: Decode GRIB2 fields and extract station points.
    raw_points, grid_info, units_by_var = extract_cycle_points(
        cycle_messages=cycle_messages,
        stations=stations,
        cache_dir=cache_dir,
    )

    # Step 2b: Load trained MOS equations (if available) and fetch REFS ensemble predictors.
    models_dir = archive_dir.parent / "models"
    mos_bundle = None if args.raw_dmo_only else load_mos_equations(models_dir / "mos_equations.json")
    want_refs = bool(
        not args.skip_refs
        and (
            settings.get("refs", {}).get("enabled", False)
            or (mos_bundle and "rrfs_refs" in mos_bundle.get("tiers", {}))
        )
    )
    refs_points: dict[str, dict[int, dict[str, Any]]] = {s.icao: {} for s in stations}
    if want_refs:
        try:
            refs_leads = [h for h in MAV_LEAD_HOURS if h <= 60]
            logger.info("Fetching REFS ensprod predictors for %d lead hours...", len(refs_leads))
            refs_points = fetch_refs_cycle_points(cycle_dt, refs_leads, stations, settings)
        except Exception as exc:
            logger.warning("REFS fetch failed (falling back to RRFS-only MOS/DMO): %s", exc)

    # Step 3: Optionally fetch live METAR obs + official GFS MOS (MAV) for comparison.
    metars: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_metar:
        try:
            metars = fetch_latest_metars(stations, settings)
        except Exception as exc:
            logger.warning("METAR fetch failed (continuing): %s", exc)

    gfs_mavs: dict[str, dict[str, Any]] = {}
    if not args.skip_gfs:
        try:
            gfs_mavs = fetch_gfs_mav(stations, settings, preferred_cycle=cycle_dt)
        except Exception as exc:
            logger.warning("GFS MAV fetch failed (continuing): %s", exc)

    # Fetch NBM NBS short-range text bulletins strictly as a verification benchmark (never as a predictor).
    nbm_nbs: dict[str, dict[str, Any]] = {}
    if not args.skip_nbm:
        try:
            nbm_nbs = fetch_nbm_nbs(stations, settings, preferred_cycle=cycle_dt, keep_leads=set(MAV_LEAD_HOURS))
        except Exception as exc:
            logger.warning("NBM NBS fetch failed (continuing): %s", exc)

    # Step 4: Derive MAV elements, write text + JSON, and archive for Phase 2 MOS training.
    combined_bulletins: list[str] = []
    manifest_stations: list[dict[str, Any]] = []
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not args.skip_archive and metars:
        obs_written = archive_metars(archive_dir, metars)
        logger.info("Archived %d METAR observation row(s)", obs_written)

    for st in stations:
        st_fc = build_station_mav_forecast(
            station=st,
            cycle_dt=cycle_dt,
            lead_hours=MAV_LEAD_HOURS,
            raw_by_fxx=raw_points[st.icao],
            grid_meta=grid_info[st.icao],
            settings=settings,
            units_by_var=units_by_var,
            refs_data=None,
        )
        if mos_bundle:
            st_fc = apply_mos_equations(
                station=st,
                station_fc=st_fc,
                raw_by_fxx=raw_points[st.icao],
                refs_by_fxx=refs_points.get(st.icao),
                grid_meta=grid_info[st.icao],
                bundle=mos_bundle,
            )
        mav_text = format_mav_text(st_fc)
        st_fc["raw_text"] = mav_text
        st_fc["generated_utc"] = generated_utc
        st_fc["gfs_mav"] = gfs_mavs.get(st.icao)
        st_fc["metar_latest"] = metars.get(st.icao, [None])[0] if metars.get(st.icao) else None
        st_fc["metar_history"] = metars.get(st.icao, [])

        txt_path = stations_out_dir / f"{st.icao}_rrfs_mav.txt"
        json_path = stations_out_dir / f"{st.icao}.json"
        txt_path.write_text(mav_text + "\n", encoding="utf-8")
        json_path.write_text(json.dumps(st_fc, indent=2), encoding="utf-8")
        combined_bulletins.append(mav_text)

        if not args.skip_archive:
            archive_station_forecast(archive_dir, st_fc)
            if st_fc.get("gfs_mav") and st_fc["gfs_mav"].get("columns"):
                archive_station_forecast(archive_dir, st_fc["gfs_mav"], source_mode_override="gfs_mav")
            if nbm_nbs.get(st.icao) and nbm_nbs[st.icao].get("columns"):
                archive_station_forecast(archive_dir, nbm_nbs[st.icao], source_mode_override="nbm_nbs")

        latest_obs = st_fc["metar_latest"]
        manifest_stations.append(
            {
                "icao": st.icao,
                "name": st.name,
                "state": st.state,
                "lat": st.lat,
                "lon": st.lon,
                "elev_ft": st.elev_ft,
                "tz": st.tz,
                "has_taf": st.has_taf,
                "json_file": f"stations/{st.icao}.json",
                "txt_file": f"stations/{st.icao}_rrfs_mav.txt",
                "gfs_cycle_utc": st_fc["gfs_mav"].get("cycle_utc") if st_fc.get("gfs_mav") else None,
                "latest_flt_cat": latest_obs.get("flt_cat") if latest_obs else None,
                "latest_temp_f": latest_obs.get("temp_f") if latest_obs else None,
            }
        )

    combined_path = output_dir / "combined_rrfs_mav.txt"
    combined_path.write_text("\n\n".join(combined_bulletins) + "\n", encoding="utf-8")

    stats = get_archive_stats(archive_dir)
    first_st = json.loads((stations_out_dir / f"{stations[0].icao}.json").read_text(encoding="utf-8"))
    verif_file = output_dir / "mos_verification.json"
    manifest: dict[str, Any] = {
        "model": first_st.get("model", settings["bulletin"].get("model_header_label", "RRFS DMO")),
        "source_mode": first_st.get("source_mode", "rrfs_dmo"),
        "refs_enabled": bool(first_st.get("refs_available", False)),
        "phase_label": first_st.get("phase_label", settings["bulletin"].get("phase_label")),
        "mos_trained_utc": mos_bundle.get("trained_utc") if mos_bundle else None,
        "verification_file": "mos_verification.json" if verif_file.exists() else None,
        "rrfs_source": source,
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cycle_dt.strftime("%m/%d/%Y  %H00 UTC"),
        "generated_utc": generated_utc,
        "combined_txt_file": "combined_rrfs_mav.txt",
        "stations": manifest_stations,
        "archive_stats": stats,
    }
    manifest_path = output_dir / "index.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    logger.info("Pipeline complete in %.1fs -> %s", elapsed, manifest_path)
    print("\n" + "\n\n".join(combined_bulletins) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate RRFS MAV-formatted guidance & archive for MOS training.")
    p.add_argument("--date", help="Cycle date in YYYYMMDD (UTC). Omit to auto-detect latest.")
    p.add_argument("--cycle", type=int, choices=[0, 6, 12, 18], help="Main cycle hour (UTC).")
    p.add_argument("--source", choices=["s3", "nomads"], help="Force RRFS source (default: auto/s3).")
    p.add_argument("--stations", help="Comma-separated ICAO subset, e.g. KOQT,KTYS.")
    p.add_argument("--skip-gfs", action="store_true", help="Skip fetching official GFS MOS (MAV) comparison.")
    p.add_argument("--skip-nbm", action="store_true", help="Skip fetching NBM (NBS) verification benchmark.")
    p.add_argument("--skip-metar", action="store_true", help="Skip fetching live METAR observations.")
    p.add_argument("--skip-refs", action="store_true", help="Skip fetching REFS ensemble predictors.")
    p.add_argument("--raw-dmo-only", action="store_true", help="Disable trained MOS equations and output raw DMO.")
    p.add_argument("--skip-archive", action="store_true", help="Skip writing SQLite archive.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
