"""True statistical MOS trainer (pure numpy Ridge + L2 Logistic regression).

Reads `data/archive/mos_training.sqlite`, pairs RRFS/REFS forecasts with historical routine
`:53` IEM METAR observations, performs chronological 75/25 train/test splits inside EACH dataset
(zero temporal leakage), tunes L2 penalties via 4-fold chronological block cross-validation,
computes verification skill scores vs. raw RRFS DMO, and writes:
  - `data/models/mos_equations.json` (used live by `mos_equations.py`)
  - `data/latest/mos_verification.json` (rendered on the dashboard verification scoreboard)

Per-station vs. pooled design:
  - Continuous targets (`tmp_f`, `dpt_f`, `wsp_kt`, `u_kt`, `v_kt`): trained SEPARATELY for
    each station (unique `alpha`, intercept, standardization, and predictor weights per site).
  - Probability/category targets (`pop6`, `cld_*`, `cig_*`, `vis_*`, `obv_*`, `pos_cond`,
    `poz_cond`): POOLED across all 4 stations for rare-event sample size, with unique
    per-station one-hot intercept offsets (`st_KOQT`, `st_KTYS`, `st_KCSV`, `st_KPAH`).

Troubleshooting:
  - Watch `alpha` / `lam` values inside `data/models/mos_equations.json`: if several stations
    pin at the top of the grid (`alpha=1000`, `lam=300`) or bottom (`alpha=1`, `lam=1`),
    expand the grid and/or add a cycle embargo gap between CV folds.
  - `pos_cond` and `poz_cond` require >= 40 positive training events before activating so rare
    winter p-types do not overfit (`insufficient_samples` falls back to REFS/DMO).
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_settings, load_stations
from .features import STATION_ORDER, extract_feature_dict, feature_names_for_tier, has_refs_features

logger = logging.getLogger("train_mos")


# ---------- Pure NumPy Linear / Logistic Solvers ----------

def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    Xs, mean, std = _standardize(X)
    n, p = Xs.shape
    intercept = float(y.mean())
    yc = y - intercept
    A = Xs.T @ Xs + alpha * np.eye(p)
    w = np.linalg.solve(A, Xs.T @ yc)
    return intercept, w, mean, std


def _predict_ridge(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)
    w = np.array(model["coef"], dtype=np.float64)
    return float(model["intercept"]) + ((X - mean) / std) @ w


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 35) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact L2-regularized binary logistic regression via Newton-Raphson (IRLS)."""
    Xs, mean, std = _standardize(X)
    n, p = Xs.shape
    Xd = np.hstack([np.ones((n, 1)), Xs])
    # Small ridge on intercept avoids singularity on skewed classes without distorting base rate.
    reg = np.full(p + 1, lam, dtype=np.float64)
    reg[0] = 1e-6

    p_bar = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    beta = np.zeros(p + 1, dtype=np.float64)
    beta[0] = math.log(p_bar / (1.0 - p_bar))

    for _ in range(max_iter):
        eta = Xd @ beta
        prob = _sigmoid(eta)
        W = np.clip(prob * (1.0 - prob), 1e-6, 0.25)
        grad = Xd.T @ (prob - y) + reg * beta
        H = (Xd.T * W) @ Xd + np.diag(reg)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        # Backtracking line search ensures monotonic convergence.
        cur_loss = float(
            -np.sum(y * np.log(np.clip(prob, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - prob, 1e-12, 1.0)))
            + 0.5 * np.sum(reg * beta * beta)
        )
        t = 1.0
        while t > 1e-4:
            cand = beta - t * step
            cp = _sigmoid(Xd @ cand)
            closs = float(
                -np.sum(y * np.log(np.clip(cp, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - cp, 1e-12, 1.0)))
                + 0.5 * np.sum(reg * cand * cand)
            )
            if closs <= cur_loss + 1e-7:
                beta = cand
                break
            t *= 0.5
        if float(np.max(np.abs(t * step))) < 1e-5:
            break

    return float(beta[0]), beta[1:], mean, std


def _predict_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)
    w = np.array(model["coef"], dtype=np.float64)
    return _sigmoid(float(model["intercept"]) + ((X - mean) / std) @ w)


def _block_cv_indices(n: int, k: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological block k-fold CV (rows must already be sorted by cycle_utc)."""
    idx = np.arange(n)
    folds = np.array_split(idx, k)
    splits = []
    for i in range(k):
        val = folds[i]
        trn = np.concatenate([folds[j] for j in range(k) if j != i])
        if trn.size >= 20 and val.size >= 10:
            splits.append((trn, val))
    return splits


def _tune_and_fit_ridge(X: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], float]:
    # NOTE: Inspect fitted `alpha` in mos_equations.json after retraining; expanding above 1000
    # and adding a cycle embargo gap in _block_cv_indices are top next improvements.
    alphas = [1.0, 5.0, 20.0, 80.0, 300.0, 1000.0]
    splits = _block_cv_indices(len(y), k=4)
    best_alpha = 20.0
    best_mse = float("inf")
    if splits:
        for a in alphas:
            mses = []
            for trn, val in splits:
                b0, w, m, s = _fit_ridge(X[trn], y[trn], a)
                pred = b0 + ((X[val] - m) / s) @ w
                mses.append(float(np.mean((pred - y[val]) ** 2)))
            avg = float(np.mean(mses))
            if avg < best_mse:
                best_mse = avg
                best_alpha = a
    b0, w, m, s = _fit_ridge(X, y, best_alpha)
    return {
        "type": "ridge",
        "alpha": best_alpha,
        "intercept": round(b0, 6),
        "coef": [round(float(v), 6) for v in w],
        "mean": [round(float(v), 6) for v in m],
        "std": [round(float(v), 6) for v in s],
        "n_train": int(len(y)),
    }, best_mse


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _auc(p: np.ndarray, y: np.ndarray) -> float | None:
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return None
    # Exact rank-based Mann-Whitney U AUC (tie-safe).
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # Handle ties cleanly.
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    u = float(np.sum(ranks[y > 0.5]) - pos.size * (pos.size + 1) / 2.0)
    return round(u / (pos.size * neg.size), 4)


def _embargo_cycle_splits(
    rows: list[dict[str, Any]],
    k: int = 4,
    embargo_hours: int = 24,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological block k-fold CV grouped by `cycle_utc` with a temporal embargo buffer.

    Used for rare precipitation-type equations (`pos_cond`, `poz_cond`), where overlapping
    adjacent cycles sharing one winter storm can otherwise leak into row-split CV and
    trick the solver into picking an under-regularized penalty (e.g., `lam=5`).
    """
    if len(rows) < 60:
        return []
    cycles_sorted = sorted({r["cycle_utc"] for r in rows})
    if len(cycles_sorted) < k * 2:
        return []
    cyc_ts = np.array([_parse_iso(c).timestamp() for c in cycles_sorted], dtype=np.float64)
    row_ts = np.array([_parse_iso(r["cycle_utc"]).timestamp() for r in rows], dtype=np.float64)
    embargo_s = embargo_hours * 3600.0

    folds = np.array_split(np.arange(len(cycles_sorted)), k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fidx in range(k):
        val_idx = folds[fidx]
        val_set = {cycles_sorted[j] for j in val_idx}
        val_min = float(cyc_ts[val_idx[0]])
        val_max = float(cyc_ts[val_idx[-1]])
        val_mask = np.array([r["cycle_utc"] in val_set for r in rows], dtype=bool)
        # Exclude any training row within `embargo_hours` of the validation block boundaries.
        trn_mask = (~val_mask) & ((row_ts < val_min - embargo_s) | (row_ts > val_max + embargo_s))
        trn = np.where(trn_mask)[0]
        val = np.where(val_mask)[0]
        if trn.size >= 30 and val.size >= 15:
            splits.append((trn, val))
    return splits


def _optimize_cat_threshold(probs: np.ndarray, y: np.ndarray, min_thr: float = 0.18) -> float:
    """Tune binary probability cutoff strictly on out-of-fold (OOF) training predictions.

    Imbalanced events like `VIS <= 5 SM` and `OBV` (~10-13% base rate) severely under-forecast
    at a hard `p >= 0.50` cutoff. Following NWS MOS practice, this selects the threshold in
    `[min_thr, 0.55]` that maximizes Critical Success Index (CSI) while keeping frequency bias
    (`(hits + false_alarms) / (hits + misses)`) balanced in `[0.80, 1.25]`.
    """
    best_t = 0.50
    best_csi = -1.0
    for t in np.linspace(min_thr, 0.55, int(round((0.55 - min_thr) * 100)) + 1):
        pred = probs >= t
        obs = y > 0.5
        hits = int(np.sum(pred & obs))
        fa = int(np.sum(pred & ~obs))
        miss = int(np.sum(~pred & obs))
        if hits + miss == 0:
            continue
        fbias = (hits + fa) / (hits + miss)
        csi = hits / (hits + miss + fa) if (hits + miss + fa) > 0 else 0.0
        if 0.80 <= fbias <= 1.25 and csi > best_csi:
            best_csi = csi
            best_t = float(round(t, 3))
    if best_csi < 0.0:
        # Relax FBias window slightly if no threshold landed inside [0.80, 1.25].
        for t in np.linspace(min_thr, 0.55, int(round((0.55 - min_thr) * 100)) + 1):
            pred = probs >= t
            obs = y > 0.5
            hits = int(np.sum(pred & obs))
            fa = int(np.sum(pred & ~obs))
            miss = int(np.sum(~pred & obs))
            if hits + miss == 0:
                continue
            fbias = (hits + fa) / (hits + miss)
            csi = hits / (hits + miss + fa) if (hits + miss + fa) > 0 else 0.0
            if 0.65 <= fbias <= 1.40 and csi > best_csi:
                best_csi = csi
                best_t = float(round(t, 3))
    return best_t


def _cat_threshold_metrics(probs: np.ndarray, y: np.ndarray, thr: float) -> dict[str, float]:
    """Compute POD, FAR, CSI, and frequency bias for a given probability cutoff."""
    pred = probs >= thr
    obs = y > 0.5
    hits = int(np.sum(pred & obs))
    fa = int(np.sum(pred & ~obs))
    miss = int(np.sum(~pred & obs))
    return {
        "threshold": round(float(thr), 3),
        "pod": round(hits / (hits + miss), 3) if (hits + miss) else 0.0,
        "far": round(fa / (hits + fa), 3) if (hits + fa) else 0.0,
        "csi": round(hits / (hits + miss + fa), 3) if (hits + miss + fa) else 0.0,
        "freq_bias": round((hits + fa) / (hits + miss), 3) if (hits + miss) else 0.0,
    }


def _tune_and_fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    min_pos: int = 15,
    rows_meta: list[dict[str, Any]] | None = None,
    use_embargo: bool = False,
    lams: list[float] | None = None,
    return_oof: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    n_pos = int(np.sum(y > 0.5))
    n_neg = int(len(y) - n_pos)
    if n_pos < min_pos or n_neg < min_pos:
        out = {
            "type": "logistic",
            "status": "insufficient_samples",
            "n_train": int(len(y)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "base_rate": round(float(y.mean()), 4) if len(y) else 0.0,
        }
        return (out, None, None) if return_oof else out

    lam_grid = lams if lams is not None else [1.0, 5.0, 20.0, 80.0, 300.0]
    if use_embargo and rows_meta is not None:
        splits = _embargo_cycle_splits(rows_meta, k=4, embargo_hours=24)
    else:
        splits = _block_cv_indices(len(y), k=4)
    best_lam = 80.0 if use_embargo else 20.0
    best_brier = float("inf")
    best_oof_p: list[np.ndarray] = []
    best_oof_y: list[np.ndarray] = []
    if splits:
        for lam in lam_grid:
            bs = []
            oof_p, oof_y = [], []
            for trn, val in splits:
                if np.sum(y[trn] > 0.5) < 5 or np.sum(y[trn] <= 0.5) < 5:
                    continue
                b0, w, m, s = _fit_logistic_l2(X[trn], y[trn], lam)
                pred = _sigmoid(b0 + ((X[val] - m) / s) @ w)
                bs.append(_brier(pred, y[val]))
                oof_p.append(pred)
                oof_y.append(y[val])
            if bs:
                avg = float(np.mean(bs))
                if avg < best_brier:
                    best_brier = avg
                    best_lam = lam
                    best_oof_p = oof_p
                    best_oof_y = oof_y

    b0, w, m, s = _fit_logistic_l2(X, y, best_lam)
    mdl = {
        "type": "logistic",
        "status": "trained",
        "lam": best_lam,
        "intercept": round(b0, 6),
        "coef": [round(float(v), 6) for v in w],
        "mean": [round(float(v), 6) for v in m],
        "std": [round(float(v), 6) for v in s],
        "n_train": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "base_rate": round(float(y.mean()), 4),
    }
    if return_oof:
        if best_oof_p:
            return mdl, np.concatenate(best_oof_p), np.concatenate(best_oof_y)
        return mdl, None, None
    return mdl


def _reg_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "bias": round(float(np.mean(err)), 3),
    }


def _clf_metrics(prob: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    bs = _brier(prob, y)
    p_climo = float(y.mean())
    bs_climo = _brier(np.full_like(y, p_climo), y)
    bss = (1.0 - bs / bs_climo) if bs_climo > 1e-8 else 0.0
    eps = 1e-6
    pc = np.clip(prob, eps, 1.0 - eps)
    logloss = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    return {
        "n": int(len(y)),
        "n_pos": int(np.sum(y > 0.5)),
        "base_rate": round(p_climo, 4),
        "brier": round(bs, 4),
        "brier_climo": round(bs_climo, 4),
        "bss": round(bss, 4),
        "logloss": round(logloss, 4),
        "auc": _auc(prob, y),
    }


# ---------- Data Loading & METAR Pairing ----------

def _parse_iso(s: str) -> datetime:
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def _load_paired_rows(db_path: Path, stations_by_icao: dict[str, Any]) -> list[dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Load all routine METARs indexed by (icao, rounded_hour_utc).
    obs_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in conn.execute("SELECT * FROM iem_metar").fetchall():
        dt = _parse_iso(r["valid_utc"])
        # Routine METARs arrive at :53 (e.g. 11:53Z -> nearest synoptic hour 12:00Z).
        if dt.minute >= 30:
            hr_dt = (dt + timedelta(hours=1)).replace(minute=0, second=0)
        else:
            hr_dt = dt.replace(minute=0, second=0)
        key = (r["icao"], hr_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        obs_map[key] = dict(r)

    samples: list[dict[str, Any]] = []
    raw_rows = conn.execute(
        "SELECT dataset, cycle_utc, icao, lead_hr, valid_utc, features_json FROM training_samples ORDER BY cycle_utc, icao, lead_hr"
    ).fetchall()
    # Precompute elevation-adjusted tmp_f per (dataset, cycle_utc, icao, lead_hr) for exact 6-hr tendency.
    adj_tmp_lookup: dict[tuple[str, str, str, int], float] = {}
    decoded_recs: list[tuple[sqlite3.Row, dict[str, Any]]] = []
    for r in raw_rows:
        st = stations_by_icao.get(r["icao"])
        if not st:
            continue
        rec = json.loads(r["features_json"])
        decoded_recs.append((r, rec))
        tmp_k = rec.get("tmp_2m")
        if tmp_k is not None:
            ge = rec.get("grid_elev_m")
            ge_val = float(ge) if ge is not None else st.elev_m
            corr_c = (ge_val - st.elev_m) * 0.0065
            adj_tmp_lookup[(r["dataset"], r["cycle_utc"], r["icao"], int(r["lead_hr"]))] = (float(tmp_k) - 273.15 + corr_c) * 9.0 / 5.0 + 32.0

    for r, rec in decoded_recs:
        icao = r["icao"]
        st = stations_by_icao[icao]
        valid_utc = r["valid_utc"]
        obs = obs_map.get((icao, valid_utc))
        if not obs:
            continue
        prev_tmp = adj_tmp_lookup.get((r["dataset"], r["cycle_utc"], icao, int(r["lead_hr"]) - 6))
        feats = extract_feature_dict(
            rec=rec,
            icao=icao,
            lead_hr=int(r["lead_hr"]),
            valid_utc=valid_utc,
            station_elev_m=st.elev_m,
            grid_elev_m=rec.get("grid_elev_m"),
            prev_tmp_f_adj=prev_tmp,
        )

        # Compute 6-hr observed precip sum ending at valid_utc (trace 0.0001 treated as 0 for >=0.01").
        vdt = _parse_iso(valid_utc)
        p6_vals = []
        wx6 = []
        for back in range(0, 6):
            hk = (icao, (vdt - timedelta(hours=back)).strftime("%Y-%m-%dT%H:%M:%SZ"))
            ob = obs_map.get(hk)
            if ob and ob.get("p01i") is not None:
                p6_vals.append(0.0 if ob["p01i"] < 0.005 else float(ob["p01i"]))
            if ob and ob.get("wxcodes"):
                wx6.append(str(ob["wxcodes"]).upper())
        p6_in = sum(p6_vals) if len(p6_vals) >= 4 else None

        # Wind components (meteorological FROM -> U, V).
        u_obs = v_obs = None
        if obs["sknt"] is not None and obs["drct"] is not None:
            spd = float(obs["sknt"])
            if spd < 1.0:
                u_obs = v_obs = 0.0
            else:
                rad = math.radians(float(obs["drct"]))
                u_obs = -spd * math.sin(rad)
                v_obs = -spd * math.cos(rad)

        cov = (obs.get("cover_max") or "").upper()
        ceil_ft = obs.get("ceiling_ft")
        vsby = obs.get("vsby")
        wxc = (obs.get("wxcodes") or "").upper()
        wx6_str = " ".join(wx6)

        # Observed targets (None when missing).
        targets = {
            "tmp_f": obs["tmpf"],
            "dpt_f": obs["dwpf"],
            "wsp_kt": obs["sknt"],
            "u_kt": u_obs,
            "v_kt": v_obs,
            "pop6": (1.0 if p6_in >= 0.01 else 0.0) if p6_in is not None else None,
            "p6_in": p6_in,
            "cld_ge_fw": (1.0 if cov in ("FEW", "SCT", "BKN", "OVC", "VV") else 0.0) if cov else None,
            "cld_ge_sc": (1.0 if cov in ("SCT", "BKN", "OVC", "VV") else 0.0) if cov else None,
            "cld_ge_bk": (1.0 if cov in ("BKN", "OVC", "VV") else 0.0) if cov else None,
            "cld_ge_ov": (1.0 if cov in ("OVC", "VV") else 0.0) if cov else None,
            "cig_lt_1000": (1.0 if (ceil_ft is not None and ceil_ft < 1000.0) else 0.0) if cov else None,
            "cig_lt_3000": (1.0 if (ceil_ft is not None and ceil_ft <= 3000.0) else 0.0) if cov else None,
            "cig_lt_6500": (1.0 if (ceil_ft is not None and ceil_ft <= 6500.0) else 0.0) if cov else None,
            "cig_le_12000": (1.0 if (ceil_ft is not None and ceil_ft <= 12000.0) else 0.0) if cov else None,
            "vis_lt_3": (1.0 if vsby < 3.0 else 0.0) if vsby is not None else None,
            "vis_le_5": (1.0 if vsby <= 5.0 else 0.0) if vsby is not None else None,
            "vis_le_6": (1.0 if vsby <= 6.0 else 0.0) if vsby is not None else None,
            "obv_any": (1.0 if any(k in wxc for k in ("BR", "FG", "HZ", "FU", "DU", "BL")) else 0.0) if vsby is not None else None,
            "pos_cond": (1.0 if any(k in wx6_str for k in ("SN", "SW", "SG")) else 0.0) if (p6_in is not None and p6_in >= 0.01) else None,
            "poz_cond": (1.0 if any(k in wx6_str for k in ("FZ", "PL", "IC")) else 0.0) if (p6_in is not None and p6_in >= 0.01) else None,
        }

        samples.append(
            {
                "dataset": r["dataset"],
                "cycle_utc": r["cycle_utc"],
                "icao": icao,
                "lead_hr": int(r["lead_hr"]),
                "valid_utc": valid_utc,
                "has_refs": has_refs_features(rec),
                "features": feats,
                "targets": targets,
                "raw_dmo": {
                    "tmp_f": feats["tmp_f_adj"],
                    "dpt_f": feats["dpt_f_adj"],
                    "wsp_kt": feats["wsp_kt"],
                    "u_kt": feats["u_kt"],
                    "v_kt": feats["v_kt"],
                    "pop6_proxy": min(0.99, max(0.0, 1.0 - math.exp(-max(0.0, (rec.get("apcp6_mm") or 0.0) / 25.4) / 0.10))) if (rec.get("apcp6_mm") or 0.0) >= 0.12 else 0.0,
                    "refs_eas_pop6_01": feats.get("refs_eas_pop6_01"),
                },
            }
        )
    conn.close()
    return samples


def _split_chronological(rows: list[dict[str, Any]], test_frac: float = 0.25) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out the final test_frac of cycle dates inside EACH dataset (zero temporal leakage)."""
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    train_out: list[dict[str, Any]] = []
    test_out: list[dict[str, Any]] = []
    for ds, ds_rows in sorted(by_ds.items()):
        cycles = sorted({r["cycle_utc"] for r in ds_rows})
        if len(cycles) < 4:
            train_out.extend(ds_rows)
            continue
        cut = max(1, int(round(len(cycles) * (1.0 - test_frac))))
        trn_cycles = set(cycles[:cut])
        for r in ds_rows:
            if r["cycle_utc"] in trn_cycles:
                train_out.append(r)
            else:
                test_out.append(r)
    train_out.sort(key=lambda r: (r["cycle_utc"], r["icao"], r["lead_hr"]))
    test_out.sort(key=lambda r: (r["cycle_utc"], r["icao"], r["lead_hr"]))
    return train_out, test_out


def _to_matrix(rows: list[dict[str, Any]], feat_names: list[str], target_key: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    kept = [r for r in rows if r["targets"].get(target_key) is not None]
    if not kept:
        return np.empty((0, len(feat_names))), np.empty(0), []
    X = np.array([[r["features"].get(k, 0.0) for k in feat_names] for r in kept], dtype=np.float64)
    y = np.array([float(r["targets"][target_key]) for r in kept], dtype=np.float64)
    return X, y, kept


def train_tier(
    tier_name: str,
    rows: list[dict[str, Any]],
    stations: list[Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train continuous (per-station Ridge) and categorical/prob (pooled Logistic) MOS equations."""
    trn_rows, tst_rows = _split_chronological(rows, test_frac=0.25)
    f_station = feature_names_for_tier(tier_name, pooled=False)
    f_pooled = feature_names_for_tier(tier_name, pooled=True)

    ds_counts: dict[str, int] = {}
    for r in rows:
        ds_counts[r["dataset"]] = ds_counts.get(r["dataset"], 0) + 1

    trn_dates = sorted({r["cycle_utc"][:10] for r in trn_rows})
    tst_dates = sorted({r["cycle_utc"][:10] for r in tst_rows})

    tier_model: dict[str, Any] = {
        "tier": tier_name,
        "n_total": len(rows),
        "n_train": len(trn_rows),
        "n_test": len(tst_rows),
        "datasets": ds_counts,
        "train_date_range": [trn_dates[0], trn_dates[-1]] if trn_dates else [],
        "test_date_range": [tst_dates[0], tst_dates[-1]] if tst_dates else [],
        "continuous": {},
        "probabilities": {},
    }
    tier_verif: dict[str, Any] = {
        "tier": tier_name,
        "n_total": len(rows),
        "n_train": len(trn_rows),
        "n_test": len(tst_rows),
        "datasets": ds_counts,
        "continuous": {},
        "probabilities": {},
    }

    # 1. Per-station Ridge regression predicting FORECAST ERROR (residual MOS: y - x_raw).
    # Residual targeting prevents seasonal-mean shrinkage when extrapolating to colder/warmer test windows.
    residual_base_key = {
        "tmp_f": "tmp_f_adj",
        "dpt_f": "dpt_f_adj",
        "wsp_kt": "wsp_kt",
        "u_kt": "u_kt",
        "v_kt": "v_kt",
    }
    for target in ("tmp_f", "dpt_f", "wsp_kt", "u_kt", "v_kt"):
        base_k = residual_base_key[target]
        tier_model["continuous"][target] = {"features": f_station, "residual_base": base_k, "stations": {}}
        tier_verif["continuous"][target] = {"by_station": {}, "overall": {}}
        all_mos_pred, all_raw_pred, all_y = [], [], []
        for st in stations:
            st_trn = [r for r in trn_rows if r["icao"] == st.icao]
            st_tst = [r for r in tst_rows if r["icao"] == st.icao]
            Xtr, ytr, kept_tr = _to_matrix(st_trn, f_station, target)
            Xte, yte, kept_te = _to_matrix(st_tst, f_station, target)
            if len(ytr) < 40:
                continue
            b_tr = np.array([r["features"][base_k] for r in kept_tr], dtype=np.float64)
            mdl, _ = _tune_and_fit_ridge(Xtr, ytr - b_tr)
            mdl["residual_base"] = base_k
            tier_model["continuous"][target]["stations"][st.icao] = mdl
            if len(yte) >= 10:
                b_te = np.array([r["features"][base_k] for r in kept_te], dtype=np.float64)
                pm = b_te + _predict_ridge(mdl, Xte)
                if target == "wsp_kt":
                    pm = np.maximum(0.0, pm)
                pr = np.array([r["raw_dmo"][target] for r in kept_te], dtype=np.float64)
                tier_verif["continuous"][target]["by_station"][st.icao] = {
                    "raw_rrfs": _reg_metrics(pr, yte),
                    "mos": _reg_metrics(pm, yte),
                }
                all_mos_pred.append(pm)
                all_raw_pred.append(pr)
                all_y.append(yte)
        if all_y:
            ym = np.concatenate(all_mos_pred)
            yr = np.concatenate(all_raw_pred)
            yy = np.concatenate(all_y)
            tier_verif["continuous"][target]["overall"] = {
                "raw_rrfs": _reg_metrics(yr, yy),
                "mos": _reg_metrics(ym, yy),
            }

    # 2. Pooled regionalized L2 Logistic regression for probabilities & ordinal categories.
    prob_targets = [
        "pop6",
        "cld_ge_fw", "cld_ge_sc", "cld_ge_bk", "cld_ge_ov",
        "cig_lt_1000", "cig_lt_3000", "cig_lt_6500", "cig_le_12000",
        "vis_lt_3", "vis_le_5", "vis_le_6",
        "obv_any", "pos_cond", "poz_cond",
    ]
    for target in prob_targets:
        Xtr, ytr, kept_tr = _to_matrix(trn_rows, f_pooled, target)
        Xte, yte, kept_te = _to_matrix(tst_rows, f_pooled, target)
        # Require >=40 positives for conditional winter p-types so rare events never overfit.
        # Also use 24-hr cycle-embargoed CV with stronger minimum regularization (lam >= 20)
        # for pos_cond/poz_cond — A/B verified to boost POS AUC (0.905 -> 0.918) and BSS (+0.143 -> +0.166).
        is_rare_ptype = target in ("pos_cond", "poz_cond")
        min_pos = 40 if is_rare_ptype else 15
        want_thr = target in ("vis_le_5", "obv_any")
        mdl, oof_p, oof_y = _tune_and_fit_logistic(
            Xtr,
            ytr,
            min_pos=min_pos,
            rows_meta=kept_tr if is_rare_ptype else None,
            use_embargo=is_rare_ptype,
            lams=[20.0, 80.0, 300.0, 1000.0] if is_rare_ptype else None,
            return_oof=True,
        )
        mdl["features"] = f_pooled
        if want_thr and mdl.get("status") == "trained" and oof_p is not None and oof_y is not None:
            mdl["cat_threshold"] = _optimize_cat_threshold(oof_p, oof_y, min_thr=0.18)
        tier_model["probabilities"][target] = mdl

        ver: dict[str, Any] = {
            "status": mdl.get("status"),
            "n_train": mdl.get("n_train", 0),
            "n_pos_train": mdl.get("n_pos", 0),
        }
        if mdl.get("status") == "trained" and len(yte) >= 15 and int(np.sum(yte > 0.5)) >= 2 and int(np.sum(yte <= 0.5)) >= 2:
            pm = _predict_logistic(mdl, Xte)
            ver["mos"] = _clf_metrics(pm, yte)
            if want_thr and "cat_threshold" in mdl:
                # Record strict out-of-sample comparison of tuned cutoff p* vs naive 0.50 cutoff.
                ver["threshold_eval"] = {
                    "at_050": _cat_threshold_metrics(pm, yte, 0.50),
                    "at_tuned": _cat_threshold_metrics(pm, yte, mdl["cat_threshold"]),
                }
            if target == "pop6":
                raw_p = np.array([r["raw_dmo"]["pop6_proxy"] for r in kept_te], dtype=np.float64)
                ver["raw_rrfs_proxy"] = _clf_metrics(raw_p, yte)
                if tier_name == "rrfs_refs":
                    ep = np.array([r["raw_dmo"]["refs_eas_pop6_01"] or 0.0 for r in kept_te], dtype=np.float64)
                    ver["raw_refs_eas"] = _clf_metrics(ep, yte)
        tier_verif["probabilities"][target] = ver

    # Refit final production equations on ALL available rows of this tier (standard post-CV step).
    # Keep held-out verification metrics untouched above!
    for target in ("tmp_f", "dpt_f", "wsp_kt", "u_kt", "v_kt"):
        base_k = residual_base_key[target]
        for st in stations:
            if st.icao not in tier_model["continuous"][target]["stations"]:
                continue
            alpha = tier_model["continuous"][target]["stations"][st.icao]["alpha"]
            Xall, yall, kept_all = _to_matrix([r for r in rows if r["icao"] == st.icao], f_station, target)
            b_all = np.array([r["features"][base_k] for r in kept_all], dtype=np.float64)
            b0, w, m, s = _fit_ridge(Xall, yall - b_all, alpha)
            tier_model["continuous"][target]["stations"][st.icao].update(
                {"intercept": round(b0, 6), "coef": [round(float(v), 6) for v in w], "mean": [round(float(v), 6) for v in m], "std": [round(float(v), 6) for v in s], "n_final": int(len(yall))}
            )
    for target in prob_targets:
        entry = tier_model["probabilities"][target]
        if entry.get("status") != "trained":
            continue
        Xall, yall, _ = _to_matrix(rows, f_pooled, target)
        b0, w, m, s = _fit_logistic_l2(Xall, yall, entry["lam"])
        entry.update(
            {"intercept": round(b0, 6), "coef": [round(float(v), 6) for v in w], "mean": [round(float(v), 6) for v in m], "std": [round(float(v), 6) for v in s], "n_final": int(len(yall)), "n_pos_final": int(np.sum(yall > 0.5))}
        )

    return tier_model, tier_verif


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    settings = load_settings()
    stations = load_stations()
    st_map = {s.icao: s for s in stations}

    archive_dir = Path(settings["paths"]["archive_dir"])
    output_dir = Path(settings["paths"]["output_dir"])
    models_dir = archive_dir.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = archive_dir / "mos_training.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"Training database not found: {db_path}. Run pipeline.backfill_training first.")

    all_rows = _load_paired_rows(db_path, st_map)
    refs_rows = [r for r in all_rows if r["has_refs"] and r["dataset"] == "ops"]
    logger.info("Loaded %d paired RRFS+METAR rows (%d with REFS ensprod features)", len(all_rows), len(refs_rows))

    if len(all_rows) < 100:
        raise RuntimeError(f"Only {len(all_rows)} paired rows found — backfill more data before training.")

    rrfs_only_model, rrfs_only_verif = train_tier("rrfs_only", all_rows, stations)
    tiers_model = {"rrfs_only": rrfs_only_model}
    tiers_verif = {"rrfs_only": rrfs_only_verif}

    if len(refs_rows) >= 200:
        rrfs_refs_model, rrfs_refs_verif = train_tier("rrfs_refs", refs_rows, stations)
        tiers_model["rrfs_refs"] = rrfs_refs_model
        tiers_verif["rrfs_refs"] = rrfs_refs_verif
    else:
        logger.warning("Only %d REFS rows found (<200); skipping rrfs_refs tier.", len(refs_rows))

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    equations_bundle = {
        "schema_version": 1,
        "trained_utc": generated,
        "method": "Classic NWS-style Ridge linear + pooled L2 logistic regression (chronological block CV)",
        "stations": [s.icao for s in stations],
        "tiers": tiers_model,
    }
    verif_bundle = {
        "trained_utc": generated,
        "method": equations_bundle["method"],
        "split": "Chronological hold-out: final 25% of cycles inside each dataset (no temporal leakage)",
        "tiers": tiers_verif,
    }

    eq_path = models_dir / "mos_equations.json"
    vf_path = output_dir / "mos_verification.json"

    # Apples-to-apples comparison on the exact same held-out REFS ops window -> select best source per variable!
    best_source_map: dict[str, str] = {}
    apples_to_apples: dict[str, Any] = {}
    if len(refs_rows) >= 200:
        ops_cycles = sorted({r["cycle_utc"] for r in refs_rows})
        cut = max(1, int(round(len(ops_cycles) * 0.75)))
        ops_tst_cycles = set(ops_cycles[cut:])
        ops_trn_cycles = set(ops_cycles[:cut])

        all_trn_a2a = [r for r in all_rows if r["cycle_utc"] not in ops_tst_cycles]
        refs_trn_a2a = [r for r in refs_rows if r["cycle_utc"] in ops_trn_cycles]
        ops_tst_a2a = [r for r in refs_rows if r["cycle_utc"] in ops_tst_cycles]

        residual_base_key = {"tmp_f": "tmp_f_adj", "dpt_f": "dpt_f_adj", "wsp_kt": "wsp_kt", "u_kt": "u_kt", "v_kt": "v_kt"}
        cont_a2a: dict[str, Any] = {}
        for tgt in ("tmp_f", "dpt_f", "wsp_kt", "u_kt", "v_kt"):
            bk = residual_base_key[tgt]
            scores: dict[str, dict[str, float]] = {}
            for mode, trn_src, tier_k in (("rrfs_only", all_trn_a2a, "rrfs_only"), ("rrfs_refs", refs_trn_a2a, "rrfs_refs")):
                fn = feature_names_for_tier(tier_k, pooled=False)
                pm_l, pr_l, yy_l = [], [], []
                for st in stations:
                    Xtr, ytr, ktr = _to_matrix([r for r in trn_src if r["icao"] == st.icao], fn, tgt)
                    Xte, yte, kte = _to_matrix([r for r in ops_tst_a2a if r["icao"] == st.icao], fn, tgt)
                    if len(ytr) < 40 or len(yte) < 5:
                        continue
                    btr = np.array([r["features"][bk] for r in ktr], dtype=np.float64)
                    bte = np.array([r["features"][bk] for r in kte], dtype=np.float64)
                    mdl, _ = _tune_and_fit_ridge(Xtr, ytr - btr)
                    pm = bte + _predict_ridge(mdl, Xte)
                    if tgt == "wsp_kt":
                        pm = np.maximum(0.0, pm)
                    pm_l.append(pm)
                    pr_l.append(np.array([r["raw_dmo"][tgt] for r in kte], dtype=np.float64))
                    yy_l.append(yte)
                if yy_l:
                    if "raw_rrfs" not in scores:
                        scores["raw_rrfs"] = _reg_metrics(np.concatenate(pr_l), np.concatenate(yy_l))
                    scores[mode] = _reg_metrics(np.concatenate(pm_l), np.concatenate(yy_l))
            if "rrfs_only" in scores and "rrfs_refs" in scores:
                winner = "rrfs_refs" if scores["rrfs_refs"]["rmse"] < scores["rrfs_only"]["rmse"] else "rrfs_only"
            else:
                winner = "rrfs_only"
            best_source_map[tgt] = winner
            cont_a2a[tgt] = {"winner": winner, "scores": scores}

        # Keep wind vector components aligned with wsp_kt winner.
        best_source_map["u_kt"] = best_source_map.get("wsp_kt", "rrfs_only")
        best_source_map["v_kt"] = best_source_map.get("wsp_kt", "rrfs_only")

        prob_a2a: dict[str, Any] = {}
        for tgt in ("pop6", "cld_ge_bk", "cig_lt_3000", "vis_le_5", "obv_any"):
            scores_p: dict[str, Any] = {}
            preds_p: dict[str, np.ndarray] = {}
            yte_ref = None
            for mode, trn_src, tier_k in (("rrfs_only", all_trn_a2a, "rrfs_only"), ("rrfs_refs", refs_trn_a2a, "rrfs_refs")):
                fn = feature_names_for_tier(tier_k, pooled=True)
                Xtr, ytr, _ = _to_matrix(trn_src, fn, tgt)
                Xte, yte, kte = _to_matrix(ops_tst_a2a, fn, tgt)
                mdl = _tune_and_fit_logistic(Xtr, ytr, min_pos=15)
                if mdl.get("status") == "trained" and len(yte) >= 15:
                    pm = _predict_logistic(mdl, Xte)
                    preds_p[mode] = pm
                    yte_ref = yte
                    scores_p[mode] = _clf_metrics(pm, yte)
                    if tgt == "pop6" and mode == "rrfs_refs":
                        ep = np.array([r["raw_dmo"]["refs_eas_pop6_01"] or 0.0 for r in kte], dtype=np.float64)
                        scores_p["refs_eas_direct"] = _clf_metrics(ep, yte)
                        rp = np.array([r["raw_dmo"]["pop6_proxy"] for r in kte], dtype=np.float64)
                        scores_p["raw_rrfs_proxy"] = _clf_metrics(rp, yte)
            # #2 Probability blending: combine 4-season rrfs_only base rate with REFS ranking!
            if "rrfs_only" in preds_p and "rrfs_refs" in preds_p and yte_ref is not None:
                p50 = 0.5 * preds_p["rrfs_only"] + 0.5 * preds_p["rrfs_refs"]
                p70 = 0.7 * preds_p["rrfs_only"] + 0.3 * preds_p["rrfs_refs"]
                scores_p["blend_50_50"] = _clf_metrics(p50, yte_ref)
                scores_p["blend_70_30"] = _clf_metrics(p70, yte_ref)
            allowed = ("rrfs_only", "rrfs_refs", "blend_50_50", "blend_70_30", "refs_eas_direct")
            candidates = {k: v["brier"] for k, v in scores_p.items() if k in allowed}
            winner = min(candidates, key=candidates.get) if candidates else "rrfs_only"
            best_source_map[tgt] = winner
            prob_a2a[tgt] = {"winner": winner, "scores": scores_p}

        apples_to_apples = {
            "n_test": len(ops_tst_a2a),
            "test_cycles": len(ops_cycles) - cut,
            "best_source_map": best_source_map,
            "continuous": cont_a2a,
            "probabilities": prob_a2a,
        }

    equations_bundle["best_source_map"] = best_source_map
    # Derive production categorical thresholds for imbalanced visibility/obstruction events
    # strictly from training out-of-fold predictions of the selected source tier (balanced blend
    # uses the average of its component OOF-tuned thresholds, defaulting to 0.50 if unavailable).
    cat_thresholds: dict[str, float] = {}
    for tgt in ("vis_le_5", "obv_any"):
        winner = best_source_map.get(tgt, "rrfs_only")
        t_ro = tiers_model.get("rrfs_only", {}).get("probabilities", {}).get(tgt, {}).get("cat_threshold")
        t_rr = tiers_model.get("rrfs_refs", {}).get("probabilities", {}).get(tgt, {}).get("cat_threshold")
        if winner == "blend_50_50" and t_ro is not None and t_rr is not None:
            cat_thresholds[tgt] = round(0.5 * t_ro + 0.5 * t_rr, 3)
        elif winner == "blend_70_30" and t_ro is not None and t_rr is not None:
            cat_thresholds[tgt] = round(0.7 * t_ro + 0.3 * t_rr, 3)
        elif winner == "rrfs_refs" and t_rr is not None:
            cat_thresholds[tgt] = float(t_rr)
        elif t_ro is not None:
            cat_thresholds[tgt] = float(t_ro)
        else:
            cat_thresholds[tgt] = 0.50
    equations_bundle["cat_thresholds"] = cat_thresholds
    verif_bundle["cat_thresholds"] = cat_thresholds
    verif_bundle["apples_to_apples"] = apples_to_apples

    eq_path.write_text(json.dumps(equations_bundle, indent=2), encoding="utf-8")
    vf_path.write_text(json.dumps(verif_bundle, indent=2), encoding="utf-8")

    logger.info("Saved trained MOS equations -> %s", eq_path)
    logger.info("Saved verification scoreboard -> %s", vf_path)

    # Print crisp verification summary.
    for tname, v in tiers_verif.items():
        print(f"\n=== TIER: {tname} | total={v['n_total']} train={v['n_train']} test={v['n_test']} datasets={v['datasets']} ===")
        for tgt in ("tmp_f", "dpt_f", "wsp_kt"):
            ov = v["continuous"].get(tgt, {}).get("overall", {})
            if ov:
                r = ov["raw_rrfs"]
                m = ov["mos"]
                print(f"  {tgt:6s} | RAW MAE={r['mae']:.2f} RMSE={r['rmse']:.2f} Bias={r['bias']:+.2f} | MOS MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} Bias={m['bias']:+.2f}")
        for tgt in ("pop6", "cld_ge_bk", "cig_lt_3000", "vis_le_5", "obv_any", "pos_cond", "poz_cond"):
            pv = v["probabilities"].get(tgt, {})
            if pv.get("status") == "trained" and pv.get("mos"):
                m = pv["mos"]
                extra = ""
                if pv.get("raw_rrfs_proxy"):
                    extra += f" | RAW_DMO Brier={pv['raw_rrfs_proxy']['brier']:.4f}"
                if pv.get("raw_refs_eas"):
                    extra += f" | RAW_REFS_EAS Brier={pv['raw_refs_eas']['brier']:.4f}"
                print(f"  {tgt:12s} | MOS Brier={m['brier']:.4f} BSS={m['bss']:+.3f} AUC={m['auc']} (n_pos={m['n_pos']}/{m['n']}){extra}")
            else:
                print(f"  {tgt:12s} | {pv.get('status')} (n_pos_train={pv.get('n_pos_train')})")

    if apples_to_apples:
        print(f"\n=== BEST-SOURCE AUTO-SELECTION (Apples-to-Apples ops hold-out, n={apples_to_apples['n_test']}) ===")
        for k, v in apples_to_apples["best_source_map"].items():
            if k in ("u_kt", "v_kt"):
                continue
            print(f"  {k:12s} -> {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
