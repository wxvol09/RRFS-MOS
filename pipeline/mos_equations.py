"""Inference engine applying trained Ridge + Logistic MOS equations to live RRFS/REFS output.

Equation architecture (loaded from `data/models/mos_equations.json`):
  - Continuous elements (`TMP`, `DPT`, `WSP`, `U`, `V`): UNIQUE per-station Residual Ridge
    regression (`y_hat = x_raw + intercept + coef . (x - mean)/std`). Each site learns its own
    terrain/valley/plateau bias, alpha penalty, and predictor weights.
  - Probabilistic / categorical elements (`P06`, `CLD`, `CIG`, `VIS`, `OBV`, `POS`, `POZ`):
    pooled regionalized L2 Logistic equations (shared slopes across all 4 stations for stability
    on rare events) with UNIQUE per-station one-hot intercept offsets (`st_KOQT`, etc.).
  - `best_source_map` selects the winning tier/blend per variable from apples-to-apples hold-out
    verification (`rrfs_only`, `rrfs_refs`, `blend_50_50`, `blend_70_30`, or `refs_eas_direct`).

Fallback order & safety guards:
  - Lead hours `f066–f072` (past REFS `f60`) or runs where REFS fails use `rrfs_only`.
  - If `mos_equations.json` is missing/corrupt, output gracefully falls back to Phase 1 DMO.
  - Enforces `DPT <= TMP`, `WSP >= 0`, monotonic cloud probabilities, and physical `N/X` bounds
    (`N <= min(TMP)` at 12Z; `X >= max(TMP)` at 00Z across the 12-hr window).

Troubleshooting:
  - Inspect `ext.mos_sources` and `ext.dmo_*` inside `data/latest/stations/{ICAO}.json` to verify
    which tier/blend produced each cell and how far MOS shifted the raw RRFS forecast.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import Station
from .features import extract_feature_dict, has_refs_features

logger = logging.getLogger(__name__)


def load_mos_equations(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("tiers"):
            return data
    except Exception as exc:
        logger.warning("Could not load MOS equations from %s: %s", path, exc)
    return None


def _eval_ridge(model: dict[str, Any], feat_dict: dict[str, float], feat_names: list[str]) -> float:
    x = np.array([feat_dict.get(k, 0.0) for k in feat_names], dtype=np.float64)
    m = np.array(model["mean"], dtype=np.float64)
    s = np.array(model["std"], dtype=np.float64)
    w = np.array(model["coef"], dtype=np.float64)
    pred = float(model["intercept"] + np.dot((x - m) / s, w))
    base_k = model.get("residual_base")
    if base_k:
        pred += feat_dict.get(base_k, 0.0)
    return pred


def _eval_logistic(model: dict[str, Any], feat_dict: dict[str, float]) -> float | None:
    if model.get("status") != "trained":
        return None
    fnames = model["features"]
    x = np.array([feat_dict.get(k, 0.0) for k in fnames], dtype=np.float64)
    m = np.array(model["mean"], dtype=np.float64)
    s = np.array(model["std"], dtype=np.float64)
    w = np.array(model["coef"], dtype=np.float64)
    z = float(np.clip(model["intercept"] + np.dot((x - m) / s, w), -35.0, 35.0))
    return float(1.0 / (1.0 + math.exp(-z)))


def _choose_cld_from_probs(p_fw: float, p_sc: float, p_bk: float, p_ov: float) -> str:
    # Monotonicity clamp for independent cumulative binary classifiers.
    p_sc = min(p_sc, p_fw)
    p_bk = min(p_bk, p_sc)
    p_ov = min(p_ov, p_bk)
    if p_ov >= 0.5:
        return "OV"
    if p_bk >= 0.5:
        return "BK"
    if p_sc >= 0.5:
        return "SC"
    if p_fw >= 0.5:
        return "FW"
    return "CL"


def _choose_cig_from_probs(p1000: float | None, p3000: float | None, p6500: float | None, p12000: float | None, fallback_cig: int) -> int:
    if p3000 is None or p6500 is None:
        return fallback_cig
    if p1000 is not None and p1000 >= 0.5:
        return 3 if fallback_cig >= 3 else fallback_cig
    if p3000 >= 0.5:
        return fallback_cig if fallback_cig in (4, 5) else 5
    if p6500 >= 0.5:
        return 6
    if p12000 is not None and p12000 >= 0.5:
        return 7
    return 8


def _choose_vis_from_probs(
    p3: float | None,
    p5: float | None,
    p6: float | None,
    fallback_vis: int,
    thr_vis5: float = 0.50,
) -> int:
    """Map calibrated cumulative visibility probabilities to MAV category 1..7.

    Uses the out-of-fold tuned cutoff `thr_vis5` (typically ~0.20–0.28 for imbalanced MVFR
    visibility) so `VIS <= 5 SM` achieves balanced CSI and frequency bias near 1.0 instead
    of collapsing under a naive 0.50 cutoff. Preserves ordering against `p3` (IFR).
    """
    if p5 is None:
        return fallback_vis
    # Keep IFR (<=3 SM) cutoff stricter than MVFR (<=5 SM) cutoff to maintain physical ordering.
    thr_vis3 = min(0.50, max(thr_vis5 + 0.08, 0.30))
    if p3 is not None and p3 >= thr_vis3:
        return fallback_vis if fallback_vis <= 4 else 4
    if p5 >= thr_vis5:
        return 5
    if p6 is not None and p6 >= max(thr_vis5, 0.50):
        return 6
    return 7


def apply_mos_equations(
    station: Station,
    station_fc: dict[str, Any],
    raw_by_fxx: dict[int, dict[str, Any]],
    refs_by_fxx: dict[int, dict[str, Any]] | None,
    grid_meta: dict[str, Any],
    bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply trained RRFS+REFS (or RRFS-only) MOS equations onto a station's MAV columns."""
    if not bundle:
        return station_fc

    tiers = bundle.get("tiers", {})
    best_map = bundle.get("best_source_map", {})
    # Out-of-fold tuned categorical cutoffs for imbalanced events (default 0.50 for legacy models).
    cat_thresholds = bundle.get("cat_thresholds", {})
    thr_vis5 = float(cat_thresholds.get("vis_le_5", 0.50))
    thr_obv = float(cat_thresholds.get("obv_any", 0.50))
    used_refs_count = 0
    used_rrfs_only_count = 0

    def _pick_tier(var_key: str, has_refs: bool) -> dict[str, Any] | None:
        if not has_refs:
            return tiers.get("rrfs_only") or tiers.get("rrfs_refs")
        pref = best_map.get(var_key, "rrfs_refs")
        if pref == "rrfs_only" and "rrfs_only" in tiers:
            return tiers["rrfs_only"]
        if pref == "rrfs_refs" and "rrfs_refs" in tiers:
            return tiers["rrfs_refs"]
        return tiers.get("rrfs_only") or tiers.get("rrfs_refs")

    def _tier_label(var_key: str, has_refs: bool) -> str:
        if not has_refs:
            return "rrfs_only"
        return best_map.get(var_key, "rrfs_refs")

    def _eval_prob_blended(var_key: str, target_key: str, feats_d: dict[str, float], has_refs: bool) -> float | None:
        pref = _tier_label(var_key, has_refs)
        m_ro = tiers.get("rrfs_only", {}).get("probabilities", {}).get(target_key)
        m_rr = tiers.get("rrfs_refs", {}).get("probabilities", {}).get(target_key)
        p_ro = _eval_logistic(m_ro, feats_d) if m_ro else None
        p_rr = _eval_logistic(m_rr, feats_d) if (has_refs and m_rr) else None

        if pref == "blend_50_50" and p_ro is not None and p_rr is not None:
            return 0.5 * p_ro + 0.5 * p_rr
        if pref == "blend_70_30" and p_ro is not None and p_rr is not None:
            return 0.7 * p_ro + 0.3 * p_rr
        if pref == "rrfs_refs" and p_rr is not None:
            return p_rr
        return p_ro if p_ro is not None else p_rr

    # Precompute elevation-adjusted tmp_f per lead hour for exact 6-hr temperature tendency feature.
    ge_val = grid_meta.get("grid_elev_m")
    ge_float = float(ge_val) if ge_val is not None else station.elev_m
    corr_c = (ge_float - station.elev_m) * 0.0065
    adj_tmp_by_lead: dict[int, float] = {}
    for lh, lh_rec in raw_by_fxx.items():
        if lh_rec.get("tmp_2m") is not None:
            adj_tmp_by_lead[lh] = (float(lh_rec["tmp_2m"]) - 273.15 + corr_c) * 9.0 / 5.0 + 32.0

    for col in station_fc["columns"]:
        fxx = col["lead_hr"]
        rec = dict(raw_by_fxx.get(fxx, {}))
        # Attach 6-hr apcp_mm from ext for exact match with training features.
        ext = col.setdefault("ext", {})
        if ext.get("qpf06_in") is not None:
            rec["apcp6_mm"] = float(ext["qpf06_in"]) * 25.4
            rec["apcp6_nbhd_mean_mm"] = rec["apcp6_mm"]
            rec["apcp6_nbhd_max_mm"] = rec["apcp6_mm"]
        if refs_by_fxx and refs_by_fxx.get(fxx):
            rec.update(refs_by_fxx[fxx])

        # Also normalize categorical neighborhood key names used in features.py.
        for base_k in ("crain", "csnow", "cfrzr", "cicep"):
            if f"{base_k}_nbhd_frac" in rec and f"{base_k}_nbhd" not in rec:
                rec[f"{base_k}_nbhd"] = rec[f"{base_k}_nbhd_frac"]

        use_refs = bool("rrfs_refs" in tiers and has_refs_features(rec))
        if use_refs:
            used_refs_count += 1
        else:
            used_rrfs_only_count += 1

        feats = extract_feature_dict(
            rec=rec,
            icao=station.icao,
            lead_hr=fxx,
            valid_utc=col["valid_utc"],
            station_elev_m=station.elev_m,
            grid_elev_m=grid_meta.get("grid_elev_m"),
            prev_tmp_f_adj=adj_tmp_by_lead.get(fxx - 6),
        )

        # Save full raw DMO baseline in ext so UI tooltips AND verify_forecasts.py can score
        # Raw RRFS DMO head-to-head across continuous, wind-direction, and aviation categories.
        ext["dmo_tmp_f"] = col.get("tmp_f")
        ext["dmo_dpt_f"] = col.get("dpt_f")
        ext["dmo_wsp_kt"] = col.get("wsp_kt")
        ext["dmo_wdr"] = col.get("wdr")
        ext["dmo_p06"] = col.get("p06")
        ext["dmo_cld"] = col.get("cld")
        ext["dmo_cig"] = col.get("cig")
        ext["dmo_vis"] = col.get("vis")
        ext["dmo_obv"] = col.get("obv")
        ext["mos_tier"] = "best_blend" if best_map and use_refs else ("rrfs_refs" if use_refs else "rrfs_only")
        ext["mos_sources"] = {
            "tmp_f": _tier_label("tmp_f", use_refs),
            "dpt_f": _tier_label("dpt_f", use_refs),
            "wsp_kt": _tier_label("wsp_kt", use_refs),
            "pop6": _tier_label("pop6", use_refs),
            "cld": _tier_label("cld_ge_bk", use_refs),
            "cig": _tier_label("cig_lt_3000", use_refs),
            "vis": _tier_label("vis_le_5", use_refs),
        }

        # 1. Per-variable best-tier continuous Ridge residual predictions
        tmp_pred = dpt_pred = wsp_pred = u_pred = v_pred = None

        t_tmp = _pick_tier("tmp_f", use_refs)
        m_tmp = t_tmp.get("continuous", {}).get("tmp_f", {}).get("stations", {}).get(station.icao) if t_tmp else None
        if m_tmp and t_tmp:
            tmp_pred = _eval_ridge(m_tmp, feats, t_tmp["continuous"]["tmp_f"]["features"])

        t_dpt = _pick_tier("dpt_f", use_refs)
        m_dpt = t_dpt.get("continuous", {}).get("dpt_f", {}).get("stations", {}).get(station.icao) if t_dpt else None
        if m_dpt and t_dpt:
            dpt_pred = _eval_ridge(m_dpt, feats, t_dpt["continuous"]["dpt_f"]["features"])

        if tmp_pred is not None and dpt_pred is not None and dpt_pred > tmp_pred:
            dpt_pred = tmp_pred

        t_wsp = _pick_tier("wsp_kt", use_refs)
        if t_wsp:
            cont_w = t_wsp.get("continuous", {})
            m_wsp = cont_w.get("wsp_kt", {}).get("stations", {}).get(station.icao)
            if m_wsp:
                wsp_pred = max(0.0, _eval_ridge(m_wsp, feats, cont_w["wsp_kt"]["features"]))
            m_u = cont_w.get("u_kt", {}).get("stations", {}).get(station.icao)
            m_v = cont_w.get("v_kt", {}).get("stations", {}).get(station.icao)
            if m_u and m_v:
                u_pred = _eval_ridge(m_u, feats, cont_w["u_kt"]["features"])
                v_pred = _eval_ridge(m_v, feats, cont_w["v_kt"]["features"])

        if tmp_pred is not None:
            col["tmp_f"] = int(round(tmp_pred))
        if dpt_pred is not None:
            col["dpt_f"] = int(round(dpt_pred))
        if wsp_pred is not None:
            wsp_i = int(round(wsp_pred))
            col["wsp_kt"] = wsp_i
            ext["wsp_exact_kt"] = round(wsp_pred, 1)
            if wsp_i == 0:
                col["wdr"] = 0
                ext["wdir_deg"] = 0.0
            elif u_pred is not None and v_pred is not None and math.hypot(u_pred, v_pred) >= 0.5:
                deg = (270.0 - math.degrees(math.atan2(v_pred, u_pred))) % 360.0
                tens = int((deg + 5.0) // 10.0) % 36
                col["wdr"] = 36 if tens == 0 else tens
                ext["wdir_deg"] = round(deg, 1)

        # 2. Per-variable best-tier / blended logistic probability & categorical equations
        p_fw = _eval_prob_blended("cld_ge_bk", "cld_ge_fw", feats, use_refs)
        p_sc = _eval_prob_blended("cld_ge_bk", "cld_ge_sc", feats, use_refs)
        p_bk = _eval_prob_blended("cld_ge_bk", "cld_ge_bk", feats, use_refs)
        p_ov = _eval_prob_blended("cld_ge_bk", "cld_ge_ov", feats, use_refs)
        if None not in (p_fw, p_sc, p_bk, p_ov):
            col["cld"] = _choose_cld_from_probs(p_fw, p_sc, p_bk, p_ov)
            ext["mos_p_bkn"] = round(p_bk * 100.0, 1)

        p1000 = _eval_prob_blended("cig_lt_3000", "cig_lt_1000", feats, use_refs)
        p3000 = _eval_prob_blended("cig_lt_3000", "cig_lt_3000", feats, use_refs)
        p6500 = _eval_prob_blended("cig_lt_3000", "cig_lt_6500", feats, use_refs)
        p12000 = _eval_prob_blended("cig_lt_3000", "cig_le_12000", feats, use_refs)
        col["cig"] = _choose_cig_from_probs(p1000, p3000, p6500, p12000, col.get("cig") or 8)
        if p3000 is not None:
            ext["mos_p_mvfr_cig"] = round(p3000 * 100.0, 1)

        pv3 = _eval_prob_blended("vis_le_5", "vis_lt_3", feats, use_refs)
        pv5 = _eval_prob_blended("vis_le_5", "vis_le_5", feats, use_refs)
        pv6 = _eval_prob_blended("vis_le_5", "vis_le_6", feats, use_refs)
        col["vis"] = _choose_vis_from_probs(pv3, pv5, pv6, col.get("vis") or 7, thr_vis5=thr_vis5)
        if pv5 is not None:
            ext["mos_p_mvfr_vis"] = round(pv5 * 100.0, 1)

        # Apply calibrated OBV (BR/FG/HZ) probability equation with out-of-fold tuned cutoff.
        p_obv = _eval_prob_blended("obv_any", "obv_any", feats, use_refs)
        if p_obv is not None:
            ext["mos_p_obv"] = round(p_obv * 100.0, 1)
            if p_obv >= thr_obv:
                # Choose specific obscuration type from visibility & moisture when MOS triggers OBV.
                if (col.get("vis") or 7) <= 2:
                    col["obv"] = "FG"
                elif feats.get("rh_pct", 0.0) >= 75.0 or feats.get("dewpt_dep_f", 99.0) <= 6.0:
                    col["obv"] = "BR"
                else:
                    col["obv"] = "HZ"
            else:
                col["obv"] = "N"

        if col.get("p06") is not None:
            ext["refs_eas_pop6_01"] = round(feats.get("refs_eas_pop6_01", 0.0) * 100.0, 1) if use_refs else None
            if use_refs and best_map.get("pop6") == "refs_eas_direct" and rec.get("refs_eas_pop6_01") is not None:
                col["p06"] = int(round(max(0.0, min(99.0, feats["refs_eas_pop6_01"] * 100.0))))
            else:
                pp = _eval_prob_blended("pop6", "pop6", feats, use_refs)
                if pp is not None:
                    col["p06"] = int(round(max(0.0, min(99.0, pp * 100.0))))

        # Conditional POS / POZ: prefer 4-season rrfs_only MOS (trained across Winter 2024), else REFS raw prob.
        probs = tiers.get("rrfs_only", {}).get("probabilities", {})
        fallback_probs = tiers.get("rrfs_refs", {}).get("probabilities", {})
        p_pos_mos = _eval_logistic(probs["pos_cond"], feats) if "pos_cond" in probs else None
        if p_pos_mos is None and "pos_cond" in fallback_probs:
            p_pos_mos = _eval_logistic(fallback_probs["pos_cond"], feats)
        p_poz_mos = _eval_logistic(probs["poz_cond"], feats) if "poz_cond" in probs else None
        if p_poz_mos is None and "poz_cond" in fallback_probs:
            p_poz_mos = _eval_logistic(fallback_probs["poz_cond"], feats)
        if p_pos_mos is not None:
            col["pos"] = int(round(max(0.0, min(100.0, p_pos_mos * 100.0))))
        elif use_refs and rec.get("refs_prob_csnow") is not None and (rec.get("refs_mean_apcp6") or 0.0) >= 0.1:
            col["pos"] = int(round(max(0.0, min(100.0, feats["refs_prob_csnow"] * 100.0))))
        if p_poz_mos is not None:
            col["poz"] = int(round(max(0.0, min(100.0, p_poz_mos * 100.0))))
        elif use_refs and rec.get("refs_prob_cfrzr") is not None and (rec.get("refs_mean_apcp6") or 0.0) >= 0.1:
            col["poz"] = int(round(max(0.0, min(100.0, feats["refs_prob_cfrzr"] * 100.0))))

        # Re-derive flight category from MOS CIG/VIS.
        cig_c = col.get("cig") or 8
        vis_c = col.get("vis") or 7
        if cig_c <= 2 or vis_c <= 2:
            ext["flt_cat"] = "LIFR"
        elif cig_c == 3 or vis_c in (3, 4):
            ext["flt_cat"] = "IFR"
        elif cig_c in (4, 5) or vis_c == 5:
            ext["flt_cat"] = "MVFR"
        else:
            ext["flt_cat"] = "VFR"

    # Update P12 from combined pair of calibrated P06 values (independent-complement blend).
    cols = station_fc["columns"]
    by_lead = {c["lead_hr"]: c for c in cols}
    for col in cols:
        if col.get("p12") is not None:
            p_cur = col.get("p06")
            prev_col = by_lead.get(col["lead_hr"] - 6)
            p_prev = prev_col.get("p06") if prev_col else None
            if p_cur is not None and p_prev is not None:
                p_union = 1.0 - (1.0 - p_cur / 100.0) * (1.0 - p_prev / 100.0)
                col["p12"] = int(round(max(p_cur, p_prev, min(99.0, 100.0 * p_union * 0.92))))

    # Update N/X extremes coherently from calibrated 3-hr TMPs and enforce physical consistency:
    # Overnight min (N at 12Z) <= min(TMP in 12h window); Daytime max (X at 00Z) >= max(TMP in 12h window).
    for col in cols:
        if col.get("nx") is not None:
            win = [c for c in cols if col["lead_hr"] - 12 <= c["lead_hr"] <= col["lead_hr"] and c.get("tmp_f") is not None]
            if win:
                deltas = [c["tmp_f"] - c["ext"]["dmo_tmp_f"] for c in win if c["ext"].get("dmo_tmp_f") is not None]
                shift = sum(deltas) / len(deltas) if deltas else 0.0
                shifted_nx = int(round(col["nx"] + shift))
                win_tmps = [int(c["tmp_f"]) for c in win]
                if col.get("valid_hr") == 12:
                    col["nx"] = min(shifted_nx, min(win_tmps))
                else:
                    col["nx"] = max(shifted_nx, max(win_tmps))

    station_fc["model"] = "RRFS/REFS MOS" if used_refs_count > 0 else "RRFS MOS"
    station_fc["source_mode"] = "rrfs_refs_mos" if used_refs_count > 0 else "rrfs_mos"
    station_fc["refs_available"] = used_refs_count > 0
    station_fc["probability_source"] = "trained_mos_refs_rrfs" if used_refs_count > 0 else "trained_mos_rrfs"
    station_fc["phase_label"] = (
        f"True Statistical MOS (Ridge + L2 Logistic) · {used_refs_count} RRFS+REFS hrs, {used_rrfs_only_count} RRFS-only hrs"
    )
    station_fc["mos_trained_utc"] = bundle.get("trained_utc")
    return station_fc
