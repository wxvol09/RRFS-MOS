# RRFS MOS (MAV-Format) — East Tennessee v1

A Python + static HTML/JS pipeline that produces **GFS MOS (MAV)-formatted guidance** from operational **NOAA RRFSv1** (`3 km` CONUS `2dfld` on `s3://noaa-rrfs-ops-pds/`) for:

- **KOQT** — Oak Ridge, TN (906 ft, Eastern Time)
- **KTYS** — Knoxville / McGhee Tyson Airport, TN (984 ft, Eastern Time)
- **KCSV** — Crossville Memorial-Whitson Field, TN (1,867 ft, Central Time)
- **KPAH** — Paducah / Barkley Regional Airport, KY (410 ft, Central Time)

Alongside RRFS output, it fetches live **METARs** (`aviationweather.gov` in pipeline + direct hourly `api.weather.gov` refresh in the browser) and official **GFS MOS (MAV)** bulletins (`nomads.ncep.noaa.gov`) for side-by-side comparison, and archives every cycle + observation in SQLite (`data/archive/mos_archive.sqlite`).

> **Real Statistical MOS (Trained):** Backed by **classic NWS-style Ridge linear (residual error-targeting) + pooled L2 logistic regression equations** trained on **`26,828` matched `(model, METAR)` pairs** across all 4 stations, all 4 daily cycles (`00/06/12/18Z`, `2026-08-13` → `2026-12-24 00Z`), and all 4 seasons (`noaa-rrfs-pds/retro_output_final/` Summer 2023 / Winter 2024 / Spring 2024). Automatic apples-to-apples best-source selection picks the best-verified source per variable (`rrfs_only`, `rrfs_refs`, or `refs_eas_direct`), and rare events below minimum sample thresholds fall back honestly.

---

## Project Layout

```text
config/
  stations.json         # KOQT, KTYS, KCSV station metadata
  settings.json         # Data URLs, lapse rate, REFS flag, paths
pipeline/
  config.py             # Settings/station loader with env var overrides
  fetch_rrfs.py         # Direct S3/NOMADS .idx byte-range fetcher (no Herbie needed)
  fetch_refs.py         # REFS ensprod byte-range fetcher (mean, sprd, eas, prob)
  extract_points.py     # eccodes decoder + cached bilinear weights & terrain height
  fetch_obs_and_gfs.py  # Live METAR + official GFS MOS (MAV) fetcher/parser
  features.py           # Shared feature engineering (zero train/serve skew)
  backfill_training.py  # Resumable historical backfill (IEM METAR + ops RRFS/REFS + retro RRFSv1)
  train_mos.py          # Pure NumPy Ridge + L2 Logistic MOS trainer + chronological CV/hold-out
  mos_equations.py      # Inference engine applying trained Tier A (RRFS+REFS) & Tier B (RRFS-only) MOS
  mos_phase1.py         # Base MAV element builder & DMO fallback
  format_mav.py         # Exact 69-column MAV text bulletin formatter
  archive.py            # Live SQLite archive for ongoing MOS retraining
  run_pipeline.py       # CLI entrypoint (auto-uses trained MOS + REFS when present)
web/
  index.html            # Zero-dependency dashboard (works offline)
  styles.css            # Dark/light meteorological console styling
  app.js                # Interactive MAV grid, decoder, GFS diff, SVG meteograms, Verification Scoreboard
data/
  archive/              # mos_training.sqlite (backfill) + mos_archive.sqlite (live runs)
  models/               # mos_equations.json (fitted Ridge/Logistic coefficients & scalers)
  cache/                # rrfs_station_grid.json (cached grid indices & terrain)
  latest/               # Static JSON + .txt + mos_verification.json served by web/ or GCS
serve_local.py          # Local HTTP server mapping / -> web/ and /data/ -> data/latest/
Dockerfile              # Cloud Run Job-ready container for GCP migration
```

---

## Local Usage (Windows)

On this machine, **Python 3.14** has working `eccodes` 2.50.0 bindings:

```powershell
# Run live pipeline (auto-detects latest 00/06/12/18Z cycle, fetches RRFS + REFS, applies trained MOS)
C:\Users\jlbuc\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pipeline.run_pipeline

# Compare against raw uncalibrated DMO
C:\Users\jlbuc\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pipeline.run_pipeline --raw-dmo-only --skip-refs

# Incrementally update training archive (resumable; skips already-downloaded cycles)
C:\Users\jlbuc\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pipeline.backfill_training --ops-cycles 12

# Retrain MOS equations & regenerate verification scoreboard
C:\Users\jlbuc\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pipeline.train_mos

# Launch local viewer
C:\Users\jlbuc\AppData\Local\Python\pythoncore-3.14-64\python.exe serve_local.py
```

Then open `http://127.0.0.1:8080/` in your browser.

---

## Roadmap

### Step 2: REFS Ensemble Probabilities
- Operational REFS shares `s3://noaa-rrfs-ops-pds/`.
- Add `pipeline/fetch_refs.py` to pull ensemble probability/member summaries for `P06`, `P12`, `Q06`, `Q12`, `POZ`, `POS`, and `T06`/`T12`.
- Wire it into `apply_refs_probabilities()` in `pipeline/mos_phase1.py` and flip `refs.enabled` to `true` in `config/settings.json` (or `MOS_REFS_ENABLED=true`).

### Phase 2: True Statistical MOS Calibration
- Keep running `pipeline.run_pipeline` on each `00/06/12/18Z` cycle (via Windows Task Scheduler locally or Cloud Scheduler on GCP).
- `data/archive/mos_archive.sqlite` accumulates `forecasts` (`rrfs_dmo` + `gfs_mav`) and `metar_obs`.
- Once weeks/months accumulate, add rolling/Kalman bias correction for `TMP`, `DPT`, `WDR`, `WSP`, followed by seasonal logistic/ordinal models for precipitation, ceiling, and visibility.

### Moving to Google Cloud Platform (GCP)
The pipeline is already stateless and uses environment-variable path overrides:
1. Build and push `Dockerfile` to Artifact Registry as a **Cloud Run Job**.
2. Trigger it 4×/day with **Cloud Scheduler** (~2.5–3 hours after `00/06/12/18Z`).
3. Upload `web/*` and generated `data/latest/*` (into `data/`) to a **Google Cloud Storage** static bucket (or behind Cloud CDN) and persist `mos_archive.sqlite` (or migrate `archive.py` to **BigQuery** / **Cloud Storage**).
4. Set `MOS_OUTPUT_DIR`, `MOS_ARCHIVE_DIR`, and `MOS_CACHE_DIR` env vars as needed — zero code changes required in `web/`.
