"""Shared feature engineering for both training (train_mos.py) and live inference (mos_equations.py).

Keeping ONE implementation guarantees zero train/serve skew.

Model feature layout:
  - `RRFS_FEATURE_NAMES` (33 features): base deterministic RRFS predictors + diurnal/seasonal
    harmonics + elevation difference + 6 physics interaction terms (#5: `rad_cool`,
    `rad_cool_x_dep`, `moist_calm`, `apcp_x_tcdc`, `wsp_x_tcdc`, `tmp_tend_6h`).
  - `REFS_EXTRA_FEATURE_NAMES` (25 features): REFS ensemble mean diffs vs. deterministic RRFS,
    spreads, log-odds/raw EAS 6-hr PoP, and exceedance probabilities.
  - `STATION_ORDER` one-hot indicators (`st_KOQT`, `st_KTYS`, `st_KCSV`, `st_KPAH`): appended
    ONLY for pooled logistic probability equations (each station keeps unique intercept offset;
    continuous Ridge equations are trained completely separately per station!).

Troubleshooting & gotchas:
  - `elev_diff_m = grid_elev_m - station_elev_m`: positive means RRFS terrain is higher than
    the ASOS sensor, so lapse correction warms the grid temp/dewpoint slightly down to station.
  - REFS `prob` / `eas` GRIB2 fields are ALWAYS encoded as percent (0..100). Divide by 100.0
    unconditionally — never use a threshold like `if val > 1`, which corrupts values like 0.8%.
  - `sin_doy` / `cos_doy` are intentionally dropped in `rrfs_refs` because the operational REFS
    archive is still <1 year long; extrapolating annual harmonics would bias unseen seasons.
  - If you add or rename a feature here, you MUST retrain `data/models/mos_equations.json` via
    `python -m pipeline.train_mos` before deploying.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

K_TO_C = 273.15
MS_TO_KT = 1.9438444924
M_TO_FT = 3.280839895
M_TO_SM = 1.0 / 1609.344

LAPSE_C_PER_M = 0.0065

RRFS_FEATURE_NAMES: list[str] = [
    "tmp_f_adj",
    "dpt_f_adj",
    "dewpt_dep_f",
    "rh_pct",
    "u_kt",
    "v_kt",
    "wsp_kt",
    "gust_kt",
    "tcdc_pct",
    "vis_log_sm",
    "has_ceil",
    "ceil_log_ft",
    "apcp6_log",
    "apcp6_nbhd_mean_log",
    "apcp6_nbhd_max_log",
    "refc_pos",
    "cape_log",
    "crain_nbhd",
    "csnow_nbhd",
    "cfrzr_nbhd",
    "lead_hr",
    "sin_hr",
    "cos_hr",
    "sin_doy",
    "cos_doy",
    "tcdc_x_cos_hr",
    "elev_diff_m",
    # #5 Physics interaction features (A/B verified across normal + cold-front hours)
    "rad_cool",
    "rad_cool_x_dep",
    "moist_calm",
    "apcp_x_tcdc",
    "wsp_x_tcdc",
    "tmp_tend_6h",
]

REFS_EXTRA_FEATURE_NAMES: list[str] = [
    "refs_tmp_diff_f",
    "refs_dpt_diff_f",
    "refs_wind_diff_kt",
    "refs_tcdc_diff",
    "refs_apcp6_mean_log",
    "refs_sprd_tmp_f",
    "refs_sprd_dpt_f",
    "refs_sprd_wind_kt",
    "refs_sprd_tcdc",
    "refs_sprd_apcp6_log",
    "refs_eas_pop6_01",
    "refs_eas_pop6_01_logit",
    "refs_eas_pop6_25",
    "refs_eas_pop6_50",
    "refs_prob_vis_1sm",
    "refs_prob_vis_3sm",
    "refs_prob_vis_5sm",
    "refs_prob_cig_1000",
    "refs_prob_cig_3000",
    "refs_prob_crain",
    "refs_prob_csnow",
    "refs_prob_cfrzr",
    "refs_prob_tmp_lt0c",
    "refs_prob_ltng",
    "refs_prob_refc30",
]

STATION_ORDER = ["KOQT", "KTYS", "KCSV", "KPAH"]


def _c_to_f(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _num(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_valid_utc(valid_utc: str) -> datetime:
    return datetime.strptime(valid_utc[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def extract_feature_dict(
    rec: dict[str, Any],
    icao: str,
    lead_hr: int,
    valid_utc: str,
    station_elev_m: float,
    grid_elev_m: float | None = None,
    prev_tmp_f_adj: float | None = None,
) -> dict[str, float]:
    """Build numeric feature dict from one extracted RRFS (+ optional REFS) station record."""
    ge = grid_elev_m if grid_elev_m is not None else _num(rec.get("grid_elev_m"), station_elev_m)
    # Positive elev_diff_m = model terrain is higher than station -> station slightly warmer.
    elev_diff_m = ge - station_elev_m
    corr_c = elev_diff_m * LAPSE_C_PER_M

    tmp_k = rec.get("tmp_2m")
    dpt_k = rec.get("dpt_2m")
    tmp_c = (_num(tmp_k, K_TO_C) - K_TO_C) + corr_c
    dpt_c = (_num(dpt_k, K_TO_C) - K_TO_C) + corr_c
    if dpt_c > tmp_c:
        dpt_c = tmp_c
    tmp_f = _c_to_f(tmp_c)
    dpt_f = _c_to_f(dpt_c)
    dewpt_dep_f = max(0.0, tmp_f - dpt_f)

    rh_pct = _num(rec.get("rh_2m"), 65.0)
    u_kt = _num(rec.get("ugrd_10m"), 0.0) * MS_TO_KT
    v_kt = _num(rec.get("vgrd_10m"), 0.0) * MS_TO_KT
    wsp_kt = math.hypot(u_kt, v_kt)
    gust_kt = max(wsp_kt, _num(rec.get("gust"), 0.0) * MS_TO_KT)

    tcdc_pct = max(0.0, min(100.0, _num(rec.get("tcdc"), 50.0)))
    vis_sm = max(0.05, min(10.0, _num(rec.get("vis"), 16093.0) * M_TO_SM))

    ceil_m = rec.get("ceiling")
    if ceil_m is not None and math.isfinite(float(ceil_m)) and float(ceil_m) < 19500.0 and tcdc_pct >= 55.0:
        has_ceil = 1.0
        ceil_ft = max(50.0, min(15000.0, float(ceil_m) * M_TO_FT))
    else:
        has_ceil = 0.0
        ceil_ft = 15000.0

    apcp6_mm = max(0.0, _num(rec.get("apcp6_mm"), 0.0))
    apcp6_mean = max(0.0, _num(rec.get("apcp6_nbhd_mean_mm"), apcp6_mm))
    apcp6_max = max(0.0, _num(rec.get("apcp6_nbhd_max_mm"), apcp6_mm))
    refc_pos = max(0.0, _num(rec.get("refc"), 0.0))
    cape_pos = max(0.0, _num(rec.get("cape"), 0.0))

    vdt = _parse_valid_utc(valid_utc)
    hr_rad = 2.0 * math.pi * (vdt.hour / 24.0)
    doy = vdt.timetuple().tm_yday
    doy_rad = 2.0 * math.pi * (doy / 365.25)

    feats: dict[str, float] = {
        "tmp_f_adj": tmp_f,
        "dpt_f_adj": dpt_f,
        "dewpt_dep_f": dewpt_dep_f,
        "rh_pct": rh_pct,
        "u_kt": u_kt,
        "v_kt": v_kt,
        "wsp_kt": wsp_kt,
        "gust_kt": gust_kt,
        "tcdc_pct": tcdc_pct,
        "vis_log_sm": math.log1p(vis_sm),
        "has_ceil": has_ceil,
        "ceil_log_ft": math.log1p(ceil_ft),
        "apcp6_log": math.log1p(apcp6_mm),
        "apcp6_nbhd_mean_log": math.log1p(apcp6_mean),
        "apcp6_nbhd_max_log": math.log1p(apcp6_max),
        "refc_pos": refc_pos,
        "cape_log": math.log1p(cape_pos),
        "crain_nbhd": _num(rec.get("crain_nbhd"), _num(rec.get("crain"), 0.0)),
        "csnow_nbhd": _num(rec.get("csnow_nbhd"), _num(rec.get("csnow"), 0.0)),
        "cfrzr_nbhd": _num(rec.get("cfrzr_nbhd"), _num(rec.get("cfrzr"), 0.0)),
        "lead_hr": float(lead_hr),
        "sin_hr": math.sin(hr_rad),
        "cos_hr": math.cos(hr_rad),
        "sin_doy": math.sin(doy_rad),
        "cos_doy": math.cos(doy_rad),
        "tcdc_x_cos_hr": (tcdc_pct / 100.0) * math.cos(hr_rad),
        "elev_diff_m": elev_diff_m,
        "rad_cool": (1.0 - tcdc_pct / 100.0) * math.exp(-wsp_kt / 5.0),
        "rad_cool_x_dep": (1.0 - tcdc_pct / 100.0) * math.exp(-wsp_kt / 5.0) * dewpt_dep_f,
        "moist_calm": ((rh_pct / 100.0) ** 2) * math.exp(-wsp_kt / 6.0),
        "apcp_x_tcdc": math.log1p(apcp6_mm) * (tcdc_pct / 100.0),
        "wsp_x_tcdc": wsp_kt * (tcdc_pct / 100.0),
        "tmp_tend_6h": (tmp_f - prev_tmp_f_adj) if prev_tmp_f_adj is not None else 0.0,
    }

    # Station one-hot indicators for pooled/regionalized equations.
    for st_id in STATION_ORDER:
        feats[f"st_{st_id}"] = 1.0 if icao == st_id else 0.0

    # Optional REFS ensemble predictor fields (present on ops RRFS+REFS rows f06..f60).
    if rec.get("refs_mean_tmp") is not None:
        refs_tmp_f = _c_to_f((_num(rec["refs_mean_tmp"]) - K_TO_C) + corr_c)
        refs_dpt_f = _c_to_f((_num(rec.get("refs_mean_dpt"), rec["refs_mean_tmp"]) - K_TO_C) + corr_c)
        refs_wind_kt = _num(rec.get("refs_mean_wind"), 0.0) * MS_TO_KT
        refs_tcdc = max(0.0, min(100.0, _num(rec.get("refs_mean_tcdc"), tcdc_pct)))
        refs_apcp6 = max(0.0, _num(rec.get("refs_mean_apcp6"), apcp6_mm))

        feats["refs_tmp_diff_f"] = max(-25.0, min(25.0, refs_tmp_f - tmp_f))
        feats["refs_dpt_diff_f"] = max(-25.0, min(25.0, refs_dpt_f - dpt_f))
        feats["refs_wind_diff_kt"] = max(-25.0, min(25.0, refs_wind_kt - wsp_kt))
        feats["refs_tcdc_diff"] = max(-100.0, min(100.0, refs_tcdc - tcdc_pct))
        feats["refs_apcp6_mean_log"] = math.log1p(refs_apcp6)
        feats["refs_sprd_tmp_f"] = max(0.0, _num(rec.get("refs_sprd_tmp"), 0.0) * 1.8)
        feats["refs_sprd_dpt_f"] = max(0.0, _num(rec.get("refs_sprd_dpt"), 0.0) * 1.8)
        feats["refs_sprd_wind_kt"] = max(0.0, _num(rec.get("refs_sprd_wind"), 0.0) * MS_TO_KT)
        feats["refs_sprd_tcdc"] = max(0.0, _num(rec.get("refs_sprd_tcdc"), 0.0))
        feats["refs_sprd_apcp6_log"] = math.log1p(max(0.0, _num(rec.get("refs_sprd_apcp6"), 0.0)))
        # REFS probability/eas GRIB2 messages are always encoded as percent (0..100); normalize unconditionally to [0, 1].
        for src_k, dst_k in (
            ("refs_eas_pop6_01", "refs_eas_pop6_01"),
            ("refs_eas_pop6_25", "refs_eas_pop6_25"),
            ("refs_eas_pop6_50", "refs_eas_pop6_50"),
            ("refs_prob_vis_1sm", "refs_prob_vis_1sm"),
            ("refs_prob_vis_3sm", "refs_prob_vis_3sm"),
            ("refs_prob_vis_5sm", "refs_prob_vis_5sm"),
            ("refs_prob_cig_1000", "refs_prob_cig_1000"),
            ("refs_prob_cig_3000", "refs_prob_cig_3000"),
            ("refs_prob_crain", "refs_prob_crain"),
            ("refs_prob_csnow", "refs_prob_csnow"),
            ("refs_prob_cfrzr", "refs_prob_cfrzr"),
            ("refs_prob_tmp_lt0c", "refs_prob_tmp_lt0c"),
            ("refs_prob_ltng", "refs_prob_ltng"),
            ("refs_prob_refc30", "refs_prob_refc30"),
        ):
            pv = _num(rec.get(src_k), 0.0)
            feats[dst_k] = max(0.0, min(1.0, pv / 100.0))
        # Log-odds transform of REFS EAS 6-hr PoP (classic NWS ensemble MOS calibration predictor).
        ep = max(0.005, min(0.995, feats["refs_eas_pop6_01"]))
        feats["refs_eas_pop6_01_logit"] = math.log(ep / (1.0 - ep))

    return feats


def has_refs_features(rec: dict[str, Any]) -> bool:
    return rec.get("refs_mean_tmp") is not None


def feature_names_for_tier(tier: str, pooled: bool) -> list[str]:
    names = list(RRFS_FEATURE_NAMES)
    if tier == "rrfs_refs":
        # Avoid extrapolating an annual harmonic (sin_doy/cos_doy) on a <1-year archive.
        names = [n for n in names if n not in ("sin_doy", "cos_doy")]
        names.extend(REFS_EXTRA_FEATURE_NAMES)
    if pooled:
        names.extend([f"st_{s}" for s in STATION_ORDER])
    return names
