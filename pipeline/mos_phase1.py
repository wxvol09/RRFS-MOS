"""Phase 1 RRFS Direct Model Output (DMO) -> MAV element derivation + Step 2 REFS hook."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

from .config import Station

K_TO_C = 273.15
MS_TO_KT = 1.9438444924
MM_TO_IN = 1.0 / 25.4
M_TO_FT = 3.280839895
M_TO_SM = 1.0 / 1609.344
M_TO_IN = 39.37007874


def _c_to_f(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _cld_category(tcdc_pct: float | None) -> str | None:
    if tcdc_pct is None:
        return None
    if tcdc_pct < 10.0:
        return "CL"
    if tcdc_pct < 30.0:
        return "FW"
    if tcdc_pct < 60.0:
        return "SC"
    if tcdc_pct < 90.0:
        return "BK"
    return "OV"


def _wind_dir_spd(u_ms: float | None, v_ms: float | None) -> tuple[int | None, int | None, float | None, float | None]:
    """Return (mav_wdr_tens, mav_wsp_kt, exact_dir_deg, exact_spd_kt)."""
    if u_ms is None or v_ms is None:
        return None, None, None, None
    spd_ms = math.hypot(u_ms, v_ms)
    spd_kt = spd_ms * MS_TO_KT
    if spd_kt < 1.5:
        return 0, 0, 0.0, round(spd_kt, 1)
    deg = (270.0 - math.degrees(math.atan2(v_ms, u_ms))) % 360.0
    tens = int((deg + 5.0) // 10.0) % 36
    if tens == 0:
        tens = 36
    return tens, int(round(spd_kt)), round(deg, 1), round(spd_kt, 1)


def _qpf_category(inches: float | None) -> int | None:
    if inches is None:
        return None
    if inches < 0.01:
        return 0
    if inches < 0.10:
        return 1
    if inches < 0.25:
        return 2
    if inches < 0.50:
        return 3
    if inches < 1.00:
        return 4
    if inches < 2.00:
        return 5
    return 6


def _snw_category(inches: float | None) -> int | None:
    if inches is None:
        return None
    if inches < 0.1:
        return 0
    if inches < 2.0:
        return 1
    if inches < 4.0:
        return 2
    if inches < 6.0:
        return 4
    if inches < 8.0:
        return 6
    return 8


def _ceiling_category(ceil_m: float | None, cld: str | None) -> tuple[int | None, int | None]:
    """Return (mav_cig_1_to_8, ceil_ft_or_none)."""
    if cld in ("CL", "FW", "SC"):
        return 8, None
    if ceil_m is None or ceil_m >= 19500.0:
        return 8, None
    ceil_ft = int(round(ceil_m * M_TO_FT))
    if ceil_ft < 200:
        cat = 1
    elif ceil_ft < 500:
        cat = 2
    elif ceil_ft < 1000:
        cat = 3
    elif ceil_ft < 2000:
        cat = 4
    elif ceil_ft < 3100:
        cat = 5
    elif ceil_ft < 6600:
        cat = 6
    elif ceil_ft <= 12000:
        cat = 7
    else:
        cat = 8
    return cat, ceil_ft


def _vis_category(vis_m: float | None) -> tuple[int | None, float | None]:
    if vis_m is None:
        return None, None
    vis_sm = vis_m * M_TO_SM
    if vis_sm < 0.5:
        cat = 1
    elif vis_sm < 1.0:
        cat = 2
    elif vis_sm < 2.0:
        cat = 3
    elif vis_sm < 3.0:
        cat = 4
    elif vis_sm <= 5.0:
        cat = 5
    elif vis_sm <= 6.5:
        cat = 6
    else:
        cat = 7
    return cat, round(vis_sm, 2)


def _obv_code(vis_sm: float | None, rh_pct: float | None, tmp_c: float | None, dpt_c: float | None, csnow: float, wsp_kt: int | None) -> str:
    if vis_sm is None or vis_sm > 6.5:
        return "N"
    spread = (tmp_c - dpt_c) if (tmp_c is not None and dpt_c is not None) else 99.0
    if csnow > 0.5 and (wsp_kt or 0) >= 15 and vis_sm <= 5.0:
        return "BL"
    if vis_sm <= 0.625 and (rh_pct is None or rh_pct >= 85.0):
        return "FG"
    if vis_sm <= 5.0 and ((rh_pct is not None and rh_pct >= 80.0) or spread <= 3.5):
        return "BR"
    if vis_sm <= 6.0 and (rh_pct is not None and rh_pct < 80.0):
        return "HZ"
    return "N"


def _flight_category(cig_cat: int | None, ceil_ft: int | None, vis_sm: float | None) -> str:
    c_ft = ceil_ft if ceil_ft is not None else 99999
    v_sm = vis_sm if vis_sm is not None else 99.0
    if c_ft < 500 or v_sm < 1.0:
        return "LIFR"
    if c_ft < 1000 or v_sm < 3.0:
        return "IFR"
    if c_ft <= 3000 or v_sm <= 5.0:
        return "MVFR"
    return "VFR"


def _dmo_pop_proxy(
    qpf_in: float | None,
    qpf_nbhd_max_in: float | None,
    qpf_nbhd_mean_in: float | None,
    wet_hits: int,
    sample_count: int,
) -> int | None:
    """Transparent Phase 1 deterministic PoP proxy (0-100%) until REFS ensemble replaces it in Step 2."""
    if qpf_in is None:
        return None
    # Point QPF sigmoid-like curve: 0.00 -> ~0, 0.01 -> ~32, 0.05 -> ~55, 0.15 -> ~78, 0.30+ -> ~92.
    if qpf_in >= 0.005:
        pt_score = min(96.0, 26.0 + 68.0 * (1.0 - math.exp(-qpf_in / 0.10)))
    else:
        pt_score = 0.0
    mean_v = qpf_nbhd_mean_in or 0.0
    max_v = qpf_nbhd_max_in or 0.0
    nbhd_score = 0.0
    if mean_v >= 0.005:
        nbhd_score = min(85.0, 20.0 + 65.0 * (1.0 - math.exp(-mean_v / 0.08)))
    elif max_v >= 0.02:
        nbhd_score = min(40.0, 12.0 + 28.0 * (1.0 - math.exp(-max_v / 0.10)))
    elif max_v >= 0.005:
        nbhd_score = 10.0

    wet_bonus = (wet_hits / max(sample_count, 1)) * 15.0 if wet_hits > 0 else 0.0
    pop = max(pt_score, nbhd_score) + (wet_bonus if max(pt_score, nbhd_score) > 0 else 0.0)
    return int(round(max(0.0, min(99.0, pop))))


def _dmo_tstorm_proxy(max_cape: float | None, max_ltng: float | None, max_refc: float | None) -> str:
    """Phase 1 thunderstorm probability proxy ('pp/--'); severe conditional prob is left uncalibrated."""
    prob = 0
    ltng = max_ltng or 0.0
    cape = max_cape or 0.0
    refc = max_refc or 0.0

    if ltng > 0.05:
        prob = max(prob, min(85, int(round(25 + ltng * 15))))
    if cape >= 1500:
        prob = max(prob, 40 if refc >= 40 else 20)
    elif cape >= 750:
        prob = max(prob, 25 if refc >= 40 else 10)
    elif cape >= 250 and refc >= 40:
        prob = max(prob, 15)
    elif refc >= 48:
        prob = max(prob, 12)
    return f"{prob:>2}/--"


def _conditional_ptype(rec: dict[str, Any], tmp_adj_c: float | None) -> tuple[int, int, str]:
    """Compute (poz_pct, pos_pct, typ_char) from categorical flags + 5x5 neighborhood + 2m T fallback."""
    f_rain = rec.get("crain_nbhd_frac", 0.0) or 0.0
    f_snow = rec.get("csnow_nbhd_frac", 0.0) or 0.0
    f_frzr = rec.get("cfrzr_nbhd_frac", 0.0) or 0.0
    f_icep = rec.get("cicep_nbhd_frac", 0.0) or 0.0
    f_frozen_z = min(1.0, f_frzr + f_icep)
    total_active = f_rain + f_snow + f_frozen_z

    if total_active >= 0.08:
        poz = int(round(100.0 * f_frozen_z / total_active))
        pos = int(round(100.0 * f_snow / total_active))
        # Direct grid point flag takes precedence for TYP when active.
        if (rec.get("cfrzr", 0.0) or 0.0) > 0.5 or (rec.get("cicep", 0.0) or 0.0) > 0.5:
            typ = "Z"
        elif (rec.get("csnow", 0.0) or 0.0) > 0.5:
            typ = "S"
        elif (rec.get("crain", 0.0) or 0.0) > 0.5:
            typ = "R"
        else:
            if poz >= max(pos, 100 - poz - pos):
                typ = "Z"
            elif pos >= (100 - poz - pos):
                typ = "S"
            else:
                typ = "R"
        return poz, pos, typ

    # Dry hour: fall back smoothly to 2 m temperature for conditional p-type (matches MAV behavior).
    if tmp_adj_c is None:
        return 0, 0, "R"
    t_f = _c_to_f(tmp_adj_c)
    if t_f <= 30.0:
        return 5, 92, "S"
    if t_f <= 33.0:
        return 10, 65, "S"
    if t_f <= 36.0:
        return 3, 35, "R"
    if t_f <= 39.0:
        return 0, 10, "R"
    return 0, 0, "R"


def _nx_label_for_cycle(cycle_hour: int) -> str:
    # Matches official MDL MAV convention: 12Z & 18Z lead with N (min), 00Z & 06Z lead with X (max).
    return "N/X" if cycle_hour in (12, 18) else "X/N"


def _period_diff(raw_by_fxx: dict[int, dict[str, Any]], key: str, end_fxx: int, start_fxx: int) -> float | None:
    end_v = raw_by_fxx.get(end_fxx, {}).get(key)
    if end_v is None:
        return None
    if start_fxx <= 0:
        return max(0.0, float(end_v))
    start_v = raw_by_fxx.get(start_fxx, {}).get(key)
    if start_v is None:
        return None
    return max(0.0, float(end_v) - float(start_v))


def apply_refs_probabilities(columns: list[dict[str, Any]], refs_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Step 2 hook: replace deterministic DMO PoP/QPF/ptype/tstorm proxies with REFS ensemble probs."""
    if not refs_data:
        return columns
    # Reserved for Step 2 implementation once REFS member ingest is added.
    return columns


def build_station_mav_forecast(
    station: Station,
    cycle_dt: datetime,
    lead_hours: list[int],
    raw_by_fxx: dict[int, dict[str, Any]],
    grid_meta: dict[str, Any],
    settings: dict[str, Any],
    units_by_var: dict[str, str],
    refs_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build MAV-aligned forecast columns and metadata for one station."""
    lapse = float(settings["rrfs"].get("lapse_rate_c_per_m", 0.0065))
    grid_elev_m = grid_meta.get("grid_elev_m")
    elev_diff_m = (grid_elev_m - station.elev_m) if grid_elev_m is not None else 0.0
    # Positive elev_diff_m means model terrain is higher than station -> warm station slightly.
    temp_corr_c = elev_diff_m * lapse

    asnow_unit = units_by_var.get("asnow_cum", "m").lower()
    asnow_to_in = MM_TO_IN if "kg" in asnow_unit or "mm" in asnow_unit else M_TO_IN

    apcp_unit = units_by_var.get("apcp_cum", "kg m**-2").lower()
    apcp_to_in = M_TO_IN if apcp_unit == "m" else MM_TO_IN

    columns: list[dict[str, Any]] = []
    # Track adjusted temps for 12-hr N/X extremes (alongside 1-hr TMAX/TMIN snapshots).
    nx_label = _nx_label_for_cycle(cycle_dt.hour)

    for idx, fxx in enumerate(lead_hours):
        rec = raw_by_fxx[fxx]
        vdt = cycle_dt + timedelta(hours=fxx)

        tmp_k = rec.get("tmp_2m")
        dpt_k = rec.get("dpt_2m")
        tmp_grid_c = (tmp_k - K_TO_C) if tmp_k is not None else None
        dpt_grid_c = (dpt_k - K_TO_C) if dpt_k is not None else None
        tmp_adj_c = (tmp_grid_c + temp_corr_c) if tmp_grid_c is not None else None
        dpt_adj_c = (dpt_grid_c + temp_corr_c) if dpt_grid_c is not None else None
        if tmp_adj_c is not None and dpt_adj_c is not None and dpt_adj_c > tmp_adj_c:
            dpt_adj_c = tmp_adj_c

        tmp_f = int(round(_c_to_f(tmp_adj_c))) if tmp_adj_c is not None else None
        dpt_f = int(round(_c_to_f(dpt_adj_c))) if dpt_adj_c is not None else None
        tmp_grid_f = round(_c_to_f(tmp_grid_c), 1) if tmp_grid_c is not None else None
        dpt_grid_f = round(_c_to_f(dpt_grid_c), 1) if dpt_grid_c is not None else None

        cld = _cld_category(rec.get("tcdc"))
        wdr, wsp_kt, wdir_deg, wsp_exact_kt = _wind_dir_spd(rec.get("ugrd_10m"), rec.get("vgrd_10m"))
        gust_kt = round(rec["gust"] * MS_TO_KT, 1) if rec.get("gust") is not None else None

        cig, ceil_ft = _ceiling_category(rec.get("ceiling"), cld)
        vis, vis_sm = _vis_category(rec.get("vis"))
        obv = _obv_code(
            vis_sm=vis_sm,
            rh_pct=rec.get("rh_2m"),
            tmp_c=tmp_adj_c,
            dpt_c=dpt_adj_c,
            csnow=rec.get("csnow", 0.0) or 0.0,
            wsp_kt=wsp_kt,
        )
        flt_cat = _flight_category(cig, ceil_ft, vis_sm)
        poz, pos, typ = _conditional_ptype(rec, tmp_adj_c)

        # Period fields aligned to ending valid UTC hour, matching official MDL MAV layout.
        p06 = q06 = p12 = q12 = snw = nx_val = None
        t06 = t12 = None
        qpf06_in = qpf12_in = snw24_in = None

        # P06 / Q06 at every 00, 06, 12, 18 UTC ending hour starting at f012.
        if fxx >= 12 and vdt.hour in (0, 6, 12, 18):
            prev6 = fxx - 6
            apcp_diff = _period_diff(raw_by_fxx, "apcp_cum", fxx, prev6)
            apcp_max_diff = _period_diff(raw_by_fxx, "apcp_cum_nbhd_max", fxx, prev6)
            apcp_mean_diff = _period_diff(raw_by_fxx, "apcp_cum_nbhd_mean", fxx, prev6)
            if apcp_diff is not None:
                qpf06_in = round(apcp_diff * apcp_to_in, 3)
                qpf06_max_in = (apcp_max_diff * apcp_to_in) if apcp_max_diff is not None else None
                qpf06_mean_in = (apcp_mean_diff * apcp_to_in) if apcp_mean_diff is not None else None
                window_hrs = [h for h in lead_hours if prev6 < h <= fxx]
                wet_hits = sum(1 for h in window_hrs if (raw_by_fxx[h].get("prate") or 0.0) > 1e-5 or (raw_by_fxx[h].get("refc") or 0.0) >= 20.0)
                p06 = _dmo_pop_proxy(qpf06_in, qpf06_max_in, qpf06_mean_in, wet_hits, len(window_hrs))
                q06 = _qpf_category(qpf06_in)

        # T06 at every 00, 06, 12, 18 UTC ending hour from f012 through f072, skipping f066
        # (official MDL MAV skips f066 so 5-char 'pp/qq' tokens never collide across 6-hr step columns).
        if 12 <= fxx <= 72 and fxx != 66 and vdt.hour in (0, 6, 12, 18):
            prev6 = fxx - 6
            window_hrs = [h for h in lead_hours if prev6 <= h <= fxx]
            max_cape = max((raw_by_fxx[h].get("cape_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            max_ltng = max((raw_by_fxx[h].get("ltng_1h_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            max_refc = max((raw_by_fxx[h].get("refc_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            t06 = _dmo_tstorm_proxy(max_cape, max_ltng, max_refc)

        # T12 at every 06, 18 UTC ending hour from f018 through f072 (matches live MDL MAV).
        if 18 <= fxx <= 72 and vdt.hour in (6, 18):
            prev12 = fxx - 12
            window_hrs = [h for h in lead_hours if prev12 <= h <= fxx]
            max_cape = max((raw_by_fxx[h].get("cape_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            max_ltng = max((raw_by_fxx[h].get("ltng_1h_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            max_refc = max((raw_by_fxx[h].get("refc_nbhd_max") or 0.0 for h in window_hrs), default=0.0)
            t12 = _dmo_tstorm_proxy(max_cape, max_ltng, max_refc)

        # P12 / Q12 at every 00, 12 UTC ending hour starting at f018 (matches live MDL MAV).
        if fxx >= 18 and vdt.hour in (0, 12):
            prev12 = fxx - 12
            apcp_diff = _period_diff(raw_by_fxx, "apcp_cum", fxx, prev12)
            apcp_max_diff = _period_diff(raw_by_fxx, "apcp_cum_nbhd_max", fxx, prev12)
            apcp_mean_diff = _period_diff(raw_by_fxx, "apcp_cum_nbhd_mean", fxx, prev12)
            if apcp_diff is not None:
                qpf12_in = round(apcp_diff * apcp_to_in, 3)
                qpf12_max_in = (apcp_max_diff * apcp_to_in) if apcp_max_diff is not None else None
                qpf12_mean_in = (apcp_mean_diff * apcp_to_in) if apcp_mean_diff is not None else None
                window_hrs = [h for h in lead_hours if prev12 < h <= fxx]
                wet_hits = sum(1 for h in window_hrs if (raw_by_fxx[h].get("prate") or 0.0) > 1e-5 or (raw_by_fxx[h].get("refc") or 0.0) >= 20.0)
                p12 = _dmo_pop_proxy(qpf12_in, qpf12_max_in, qpf12_mean_in, wet_hits, len(window_hrs))
                q12 = _qpf_category(qpf12_in)

        # N/X (or X/N): 12Z ending = min (N), 00Z ending = max (X), starting at f018 (06/18Z) or f024 (00/12Z).
        if fxx >= 18 and vdt.hour in (0, 12):
            # Look over preceding ~12h window using both 2m TMP and 1-hr TMAX/TMIN fields.
            win_start = max(lead_hours[0], fxx - 12)
            win_hrs = [h for h in lead_hours if win_start <= h <= fxx]
            if vdt.hour == 12:  # Overnight min
                vals_c = []
                for h in win_hrs:
                    for k in ("tmin_1h", "tmp_2m"):
                        vk = raw_by_fxx[h].get(k)
                        if vk is not None:
                            vals_c.append((vk - K_TO_C) + temp_corr_c)
                if vals_c:
                    nx_val = int(round(_c_to_f(min(vals_c))))
            else:  # Daytime max (00Z ending)
                vals_c = []
                for h in win_hrs:
                    for k in ("tmax_1h", "tmp_2m"):
                        vk = raw_by_fxx[h].get(k)
                        if vk is not None:
                            vals_c.append((vk - K_TO_C) + temp_corr_c)
                if vals_c:
                    nx_val = int(round(_c_to_f(max(vals_c))))

        # SNW: 24-hr snowfall ending at 12Z (f024, f048, f072 for 12Z cycle; f036, f060 for 00Z cycle; etc.).
        if fxx >= 24 and vdt.hour == 12:
            snw_diff = _period_diff(raw_by_fxx, "asnow_cum", fxx, fxx - 24)
            if snw_diff is not None:
                snw24_in = round(snw_diff * asnow_to_in, 2)
                snw = _snw_category(snw24_in)

        columns.append(
            {
                "lead_hr": fxx,
                "valid_utc": vdt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_hr": vdt.hour,
                "nx": nx_val,
                "tmp_f": tmp_f,
                "dpt_f": dpt_f,
                "cld": cld,
                "wdr": wdr,
                "wsp_kt": wsp_kt,
                "p06": p06,
                "p12": p12,
                "q06": q06,
                "q12": q12,
                "t06": t06,
                "t12": t12,
                "poz": poz,
                "pos": pos,
                "typ": typ,
                "snw": snw,
                "cig": cig,
                "vis": vis,
                "obv": obv,
                # Extended physical / diagnostic values for charts, tooltips & Phase 2 archive
                "ext": {
                    "tmp_grid_f": tmp_grid_f,
                    "dpt_grid_f": dpt_grid_f,
                    "elev_adj_f": round(temp_corr_c * 9.0 / 5.0, 2),
                    "rh_pct": round(rec["rh_2m"], 1) if rec.get("rh_2m") is not None else None,
                    "tcdc_pct": round(rec["tcdc"], 1) if rec.get("tcdc") is not None else None,
                    "lcdc_pct": round(rec["lcdc"], 1) if rec.get("lcdc") is not None else None,
                    "mcdc_pct": round(rec["mcdc"], 1) if rec.get("mcdc") is not None else None,
                    "hcdc_pct": round(rec["hcdc"], 1) if rec.get("hcdc") is not None else None,
                    "wdir_deg": wdir_deg,
                    "wsp_exact_kt": wsp_exact_kt,
                    "gust_kt": gust_kt,
                    "ceil_ft": ceil_ft,
                    "vis_sm": vis_sm,
                    "flt_cat": flt_cat,
                    "qpf06_in": qpf06_in,
                    "qpf12_in": qpf12_in,
                    "snw24_in": snw24_in,
                    "refc_dbz": round(rec["refc"], 1) if rec.get("refc") is not None else None,
                    "cape_jkg": round(rec["cape"], 0) if rec.get("cape") is not None else None,
                    "apcp_cum_in": round(rec["apcp_cum"] * apcp_to_in, 3) if rec.get("apcp_cum") is not None else None,
                    "asnow_cum_in": round(rec["asnow_cum"] * asnow_to_in, 2) if rec.get("asnow_cum") is not None else None,
                },
            }
        )

    columns = apply_refs_probabilities(columns, refs_data)

    return {
        "icao": station.icao,
        "name": station.name,
        "state": station.state,
        "lat": station.lat,
        "lon": station.lon,
        "elev_m": station.elev_m,
        "elev_ft": station.elev_ft,
        "tz": station.tz,
        "has_taf": station.has_taf,
        "grid": {
            "lat_near": round(grid_meta["lat_near"], 4),
            "lon_near": round(grid_meta["lon_near"], 4),
            "dist_km": grid_meta["dist_km"],
            "grid_elev_m": grid_meta.get("grid_elev_m"),
            "grid_elev_ft": int(round(grid_meta["grid_elev_m"] * M_TO_FT)) if grid_meta.get("grid_elev_m") is not None else None,
            "elev_adj_f": round(temp_corr_c * 9.0 / 5.0, 2),
        },
        "model": settings["bulletin"].get("model_header_label", "RRFS DMO"),
        "source_mode": "refs_hybrid" if refs_data else "rrfs_dmo",
        "refs_available": bool(refs_data),
        "probability_source": "refs_ensemble" if refs_data else "deterministic_proxy",
        "phase_label": settings["bulletin"].get("phase_label", "Phase 1: Direct Model Output (pre-MOS calibration)"),
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_label": cycle_dt.strftime("%m/%d/%Y  %H00 UTC"),
        "nx_label": nx_label,
        "columns": columns,
    }
