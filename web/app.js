(() => {
  "use strict";

  const DATA_BASE = (window.MOS_DATA_BASE || "./data").replace(/\/$/, "");
  const SVG_NS = "http://www.w3.org/2000/svg";

  const DECODERS = {
    CIG: {
      1: "< 200 ft AGL (LIFR)",
      2: "200–400 ft AGL (LIFR)",
      3: "500–900 ft AGL (IFR)",
      4: "1,000–1,900 ft AGL (MVFR)",
      5: "2,000–3,000 ft AGL (MVFR)",
      6: "3,100–6,500 ft AGL (VFR)",
      7: "6,600–12,000 ft AGL (VFR)",
      8: "> 12,000 ft AGL or unlimited",
    },
    VIS: {
      1: "< 1/2 SM (LIFR)",
      2: "1/2 to < 1 SM (LIFR)",
      3: "1 to < 2 SM (IFR)",
      4: "2 to < 3 SM (IFR)",
      5: "3 to 5 SM (MVFR)",
      6: "6 SM (VFR)",
      7: "> 6 SM (VFR)",
    },
    Q06: {
      0: '0.00" (None / Trace)',
      1: '0.01" – 0.09"',
      2: '0.10" – 0.24"',
      3: '0.25" – 0.49"',
      4: '0.50" – 0.99"',
      5: '1.00" – 1.99"',
      6: '≥ 2.00"',
    },
    Q12: {
      0: '0.00" (None / Trace)',
      1: '0.01" – 0.09"',
      2: '0.10" – 0.24"',
      3: '0.25" – 0.49"',
      4: '0.50" – 0.99"',
      5: '1.00" – 1.99"',
      6: '≥ 2.00"',
    },
    SNW: {
      0: 'None / Trace (< 0.1")',
      1: '0.1" – < 2.0"',
      2: '2.0" – < 4.0"',
      4: '4.0" – < 6.0"',
      6: '6.0" – < 8.0"',
      8: '≥ 8.0"',
    },
    CLD: {
      CL: "Clear (< 10%)",
      FW: "Few (10–29%)",
      SC: "Scattered (30–59%)",
      BK: "Broken (60–89%)",
      OV: "Overcast (≥ 90%)",
    },
    TYP: {
      R: "Rain",
      S: "Snow",
      Z: "Freezing Rain / Sleet",
    },
    OBV: {
      N: "None",
      HZ: "Haze / Smoke / Dust",
      BR: "Mist (vis ≥ 5/8 SM)",
      FG: "Fog (vis < 5/8 SM)",
      BL: "Blowing snow / dust",
    },
  };

  const state = {
    manifest: null,
    activeIcao: null,
    stationCache: {},
    liveMetars: {},
    lastMetarRefreshMs: 0,
    colorize: true,
    compareGfs: true,
    localTime: false,
    selectedCell: null,
  };

  const KMH_TO_KT = 0.5399568;
  const MS_TO_KT = 1.9438445;
  const M_TO_FT = 3.2808399;
  const M_TO_SM = 0.0006213712;

  function convertWindToKt(obj) {
    if (!obj || obj.value === null || obj.value === undefined) return null;
    const unit = obj.unitCode || "";
    if (unit.includes("km_h-1")) return Math.round(obj.value * KMH_TO_KT);
    if (unit.includes("m_s-1")) return Math.round(obj.value * MS_TO_KT);
    return Math.round(obj.value);
  }

  function parseNwsObservation(icao, props) {
    if (!props) return null;
    const raw = (props.rawMessage || "").trim();
    const tC = props.temperature?.value;
    const dC = props.dewpoint?.value;
    const visM = props.visibility?.value;
    const visSm = visM !== null && visM !== undefined ? Math.round(visM * M_TO_SM * 10) / 10 : null;

    let altimHpa = props.barometricPressure?.value ? props.barometricPressure.value / 100.0 : null;
    if (altimHpa === null && raw) {
      const mAlt = raw.match(/\bA(\d{4})\b/);
      if (mAlt) {
        altimHpa = (Number(mAlt[1]) / 100.0) / 0.02952998;
      }
    }

    let wgstKt = convertWindToKt(props.windGust);
    if (wgstKt === null && raw) {
      const mGust = raw.match(/\b(?:\d{3}|VRB)\d{2,3}G(\d{2,3})KT\b/);
      if (mGust) wgstKt = Number(mGust[1]);
    }

    let ceilFt = null;
    let cover = "CLR";
    const rank = { CLR: 0, SKC: 0, FEW: 1, SCT: 2, BKN: 3, OVC: 4, VV: 4 };
    let bestRank = -1;
    const layers = Array.isArray(props.cloudLayers) ? props.cloudLayers : [];
    for (const layer of layers) {
      const amt = (layer.amount || "").toUpperCase();
      const baseM = layer.base?.value;
      const baseFt = baseM !== null && baseM !== undefined ? Math.round(baseM * M_TO_FT / 100) * 100 : null;
      if ((rank[amt] ?? -1) > bestRank) {
        bestRank = rank[amt];
        cover = amt;
      }
      if ((amt === "BKN" || amt === "OVC" || amt === "VV") && baseFt !== null) {
        ceilFt = ceilFt === null ? baseFt : Math.min(ceilFt, baseFt);
      }
    }
    // Fallback to rawMessage sky groups if NWS cloudLayers omitted them (e.g. SCT046, BKN019).
    if (bestRank <= 0 && raw) {
      const reSky = /\b(FEW|SCT|BKN|OVC|VV)(\d{3})\b/g;
      let mSky;
      while ((mSky = reSky.exec(raw)) !== null) {
        const amt = mSky[1];
        const baseFt = Number(mSky[2]) * 100;
        if ((rank[amt] ?? -1) > bestRank) {
          bestRank = rank[amt];
          cover = amt;
        }
        if (amt === "BKN" || amt === "OVC" || amt === "VV") {
          ceilFt = ceilFt === null ? baseFt : Math.min(ceilFt, baseFt);
        }
      }
    }

    const cCheck = ceilFt !== null ? ceilFt : 99999;
    const vCheck = visSm !== null ? visSm : 99;
    let fltCat = "VFR";
    if (cCheck < 500 || vCheck < 1.0) fltCat = "LIFR";
    else if (cCheck < 1000 || vCheck < 3.0) fltCat = "IFR";
    else if (cCheck <= 3000 || vCheck <= 5.0) fltCat = "MVFR";

    return {
      icao,
      obs_time_utc: props.timestamp ? new Date(props.timestamp).toISOString().replace(".000Z", "Z") : null,
      report_type: raw.startsWith("SPECI") ? "SPECI" : "METAR",
      raw,
      temp_c: tC !== null && tC !== undefined ? Math.round(tC * 10) / 10 : null,
      temp_f: tC !== null && tC !== undefined ? Math.round((tC * 9 / 5 + 32) * 10) / 10 : null,
      dewp_c: dC !== null && dC !== undefined ? Math.round(dC * 10) / 10 : null,
      dewp_f: dC !== null && dC !== undefined ? Math.round((dC * 9 / 5 + 32) * 10) / 10 : null,
      wdir: props.windDirection?.value !== null && props.windDirection?.value !== undefined ? Math.round(props.windDirection.value) : null,
      wspd_kt: convertWindToKt(props.windSpeed),
      wgst_kt: wgstKt,
      visib_sm: visSm,
      cover,
      ceiling_ft: ceilFt,
      flt_cat: fltCat,
      altim_hpa: altimHpa,
      wx_string: null,
      _source: "live_nws",
    };
  }

  function getLatestMetar(icao, fallbackData) {
    const live = state.liveMetars[icao];
    const snap = fallbackData?.metar_latest || null;
    if (!live) return snap;
    if (!snap || !snap.obs_time_utc) return live;
    return new Date(live.obs_time_utc) > new Date(snap.obs_time_utc) ? live : snap;
  }

  async function refreshAllLiveMetars(manual = false) {
    if (!state.manifest?.stations?.length) return;
    const btn = el("refreshMetarBtn");
    if (manual && btn) btn.textContent = "Loading…";

    const updateIfNewer = (icao, obs) => {
      if (!obs || !obs.obs_time_utc) return;
      const cur = state.liveMetars[icao];
      if (!cur || new Date(obs.obs_time_utc) > new Date(cur.obs_time_utc)) {
        state.liveMetars[icao] = obs;
      }
    };

    // 1. Primary: same-origin hourly AWC feed updated by GitHub Actions (zero CORS, fresh :53 METARs).
    try {
      const resp = await fetch(`${DATA_BASE}/metar_live.json?t=${Date.now()}`);
      if (resp.ok) {
        const liveData = await resp.json();
        for (const [icao, obs] of Object.entries(liveData.stations || {})) {
          updateIfNewer(icao, { ...obs, _source: "live_awc" });
        }
      }
    } catch (err) {
      // Optional file may not exist on older snapshots; fall through to NWS.
    }

    // 2. Secondary: direct CORS-safe simple GET to api.weather.gov (NO custom headers / NO cache-control
    //    so browsers never fail CORS preflight against api.weather.gov's restricted Allow-Headers!).
    await Promise.allSettled(
      state.manifest.stations.map(async (st) => {
        try {
          const url = `https://api.weather.gov/stations/${encodeURIComponent(st.icao)}/observations?limit=15`;
          const resp = await fetch(url);
          if (!resp.ok) return;
          const payload = await resp.json();
          const features = payload.features || [];
          const metarFeat = features.find((f) => (f?.properties?.rawMessage || "").trim().length > 0);
          if (metarFeat) {
            const parsed = parseNwsObservation(st.icao, metarFeat.properties);
            if (parsed) updateIfNewer(st.icao, parsed);
          }
        } catch (err) {
          // Non-fatal: dashboard keeps newest valid observation.
        }
      })
    );

    state.lastMetarRefreshMs = Date.now();
    if (manual && btn) btn.textContent = "↻ METAR";
    if (state.activeIcao && state.stationCache[state.activeIcao]) {
      renderTabs();
      renderSummary(state.stationCache[state.activeIcao]);
    }
  }

  function scheduleHourlyMetarUpdates() {
    // Poll every 10 minutes + schedule one hit right at :56 past each hour (after :53 ASOS release).
    setInterval(() => refreshAllLiveMetars(false), 10 * 60 * 1000);
    const scheduleNext56 = () => {
      const now = new Date();
      const next = new Date(now);
      next.setUTCMinutes(56, 30, 0);
      if (next <= now) next.setUTCHours(next.getUTCHours() + 1);
      setTimeout(() => {
        refreshAllLiveMetars(false);
        scheduleNext56();
      }, next - now);
    };
    scheduleNext56();

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && Date.now() - state.lastMetarRefreshMs > 5 * 60 * 1000) {
        refreshAllLiveMetars(false);
      }
    });
  }

  const el = (id) => document.getElementById(id);

  function fmtTime(isoUtc, tz, useLocal, includeDate = true) {
    if (!isoUtc) return "—";
    const d = new Date(isoUtc);
    if (Number.isNaN(d.getTime())) return isoUtc;
    if (useLocal && tz) {
      const opts = includeDate
        ? { timeZone: tz, month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false, timeZoneName: "short" }
        : { timeZone: tz, hour: "2-digit", hour12: false };
      return new Intl.DateTimeFormat("en-US", opts).format(d);
    }
    const hh = String(d.getUTCHours()).padStart(2, "0");
    if (!includeDate) return `${hh}Z`;
    const mon = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
    const day = d.getUTCDate();
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${mon} ${day} ${hh}:${mm}Z`;
  }

  function svgEl(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function showTooltip(evt, text) {
    const tip = el("chartTooltip");
    tip.textContent = text;
    tip.classList.remove("hidden");
    const pad = 12;
    const x = Math.min(window.innerWidth - 295, evt.clientX + pad);
    const y = Math.min(window.innerHeight - 110, evt.clientY + pad);
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    el("chartTooltip").classList.add("hidden");
  }

  async function loadManifest() {
    const resp = await fetch(`${DATA_BASE}/index.json`, { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`Could not load ${DATA_BASE}/index.json (HTTP ${resp.status}). Run the Python pipeline first.`);
    }
    return resp.json();
  }

  async function loadStation(icao) {
    if (state.stationCache[icao]) return state.stationCache[icao];
    const info = state.manifest.stations.find((s) => s.icao === icao);
    if (!info) throw new Error(`Station ${icao} not found in manifest.`);
    const resp = await fetch(`${DATA_BASE}/${info.json_file}`, { cache: "no-store" });
    if (!resp.ok) throw new Error(`Failed loading ${info.json_file} (HTTP ${resp.status}).`);
    const data = await resp.json();
    state.stationCache[icao] = data;
    return data;
  }

  function renderTabs() {
    const wrap = el("stationTabs");
    wrap.innerHTML = "";
    for (const st of state.manifest.stations) {
      const btn = document.createElement("button");
      btn.className = `station-tab ${st.icao === state.activeIcao ? "active" : ""}`;
      btn.type = "button";
      const liveObs = state.liveMetars[st.icao];
      const flt = liveObs?.flt_cat || st.latest_flt_cat || "";
      const tempVal = liveObs?.temp_f ?? st.latest_temp_f;
      const tempTxt = tempVal !== null && tempVal !== undefined ? `${Math.round(tempVal)}°F` : "—";
      btn.innerHTML = `
        <span class="dot ${flt ? "dot-" + flt : ""}" title="${flt || "No METAR"}"></span>
        <strong>${st.icao}</strong>
        <span class="muted">${st.name.split("/")[0].trim()}</span>
        <span class="tab-temp">${tempTxt}</span>
      `;
      btn.addEventListener("click", () => selectStation(st.icao));
      wrap.appendChild(btn);
    }
  }

  function renderSummary(data) {
    el("stationTitle").textContent = `${data.icao} — ${data.name}, ${data.state}`;
    el("stationMeta").textContent = `${data.lat.toFixed(4)}°N, ${Math.abs(data.lon).toFixed(4)}°W · Elev ${data.elev_ft} ft (${data.elev_m} m) · TZ ${data.tz}`;

    const obs = getLatestMetar(data.icao, data);
    const pill = el("metarFltCat");
    const srcChip = el("metarSourceChip");
    if (srcChip) {
      if (obs?._source === "live_awc") {
        srcChip.textContent = "Hourly AWC";
        srcChip.className = "chip chip-live";
        srcChip.title = "Fresh hourly METAR from aviationweather.gov (updated at :58 past each hour)";
      } else if (obs?._source === "live_nws") {
        srcChip.textContent = "Live NWS";
        srcChip.className = "chip chip-live";
        srcChip.title = "Updated directly from api.weather.gov (CORS-safe GET)";
      } else {
        srcChip.textContent = "Snapshot";
        srcChip.className = "chip";
        srcChip.title = "From latest 6-hr pipeline run snapshot";
      }
    }
    const stats = el("metarStats");
    stats.innerHTML = "";

    if (obs) {
      pill.textContent = obs.flt_cat || "OBS";
      pill.className = `flt-pill ${obs.flt_cat ? "flt-" + obs.flt_cat : ""}`;
      const windStr =
        obs.wdir === null || obs.wdir === undefined
          ? "—"
          : obs.wspd_kt === 0
          ? "CALM"
          : `${String(obs.wdir).padStart(3, "0")}°/${obs.wspd_kt}${obs.wgst_kt ? "G" + obs.wgst_kt : ""} kt`;
      const items = [
        ["Obs Time", fmtTime(obs.obs_time_utc, data.tz, state.localTime)],
        ["Temp / Dewpt", `${obs.temp_f !== null ? obs.temp_f + "°F" : "—"} / ${obs.dewp_f !== null ? obs.dewp_f + "°F" : "—"}`],
        ["Wind", windStr],
        ["Visibility", obs.visib_sm !== null && obs.visib_sm !== undefined ? `${obs.visib_sm} SM` : "—"],
        ["Ceiling", obs.ceiling_ft !== null && obs.ceiling_ft !== undefined ? `${obs.ceiling_ft.toLocaleString()} ft` : obs.cover || "UNL"],
        ["Altimeter", obs.altim_hpa ? `${(obs.altim_hpa * 0.02952998).toFixed(2)}"` : "—"],
      ];
      for (const [lbl, val] of items) {
        const box = document.createElement("div");
        box.className = "stat-box";
        box.innerHTML = `<div class="stat-label">${lbl}</div><div class="stat-value">${val}</div>`;
        stats.appendChild(box);
      }
      el("rawMetar").textContent = obs.raw || "—";
    } else {
      pill.textContent = "NO OBS";
      pill.className = "flt-pill";
      el("rawMetar").textContent = "No recent METAR available.";
    }

    const g = data.grid || {};
    el("gridDistChip").textContent = g.dist_km !== undefined ? `${g.dist_km.toFixed(2)} km away` : "3 km grid";
    const gridRows = [
      ["Nearest RRFS Point", g.lat_near !== undefined ? `${g.lat_near}°N, ${Math.abs(g.lon_near)}°W` : "—"],
      ["Model vs Station Elev", g.grid_elev_ft !== null && g.grid_elev_ft !== undefined ? `${g.grid_elev_ft} ft vs ${data.elev_ft} ft` : "—"],
      ["Lapse-Rate Adj (T/Td)", g.elev_adj_f !== undefined ? `${g.elev_adj_f >= 0 ? "+" : ""}${g.elev_adj_f.toFixed(2)} °F` : "—"],
      ["Probability Source", data.refs_available ? "REFS Ensemble" : "DMO Proxy (REFS Step 2)"],
      ["Cycle Init (UTC)", data.cycle_label || data.cycle_utc],
      ["Cycle Init (Local)", fmtTime(data.cycle_utc, data.tz, true)],
    ];
    el("gridInfo").innerHTML = gridRows
      .map(([k, v]) => `<div class="kv-item"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
  }

  function cellColorClass(rowKey, col) {
    if (rowKey === "TMP" || rowKey === "nx") {
      const t = rowKey === "nx" ? col.nx : col.tmp_f;
      if (t !== null && t !== undefined) {
        if (t <= 32) return "tmp-cold";
        if (t >= 75) return "tmp-warm";
      }
    }
    if (rowKey === "P06" || rowKey === "P12") {
      const p = rowKey === "P06" ? col.p06 : col.p12;
      if (p === null || p === undefined) return "";
      if (p >= 60) return "pop-hi";
      if (p >= 30) return "pop-med";
      if (p >= 15) return "pop-low";
    }
    if (rowKey === "TYP") {
      if (col.typ === "S") return "typ-S";
      if (col.typ === "Z") return "typ-Z";
    }
    if (rowKey === "CIG") {
      if (col.cig <= 2) return "cig-LIFR";
      if (col.cig === 3) return "cig-IFR";
      if (col.cig === 4 || col.cig === 5) return "cig-MVFR";
    }
    if (rowKey === "VIS") {
      if (col.vis <= 2) return "vis-LIFR";
      if (col.vis === 3 || col.vis === 4) return "vis-IFR";
      if (col.vis === 5) return "vis-MVFR";
    }
    if (rowKey === "OBV" && col.obv && col.obv !== "N") {
      return "obv-warn";
    }
    return "";
  }

  function fmtMosSrc(src) {
    if (src === "blend_50_50") return "50/50 blend";
    if (src === "blend_70_30") return "70/30 blend";
    if (src === "refs_eas_direct") return "REFS EAS direct";
    if (src === "rrfs_refs") return "RRFS+REFS MOS";
    if (src === "rrfs_only") return "RRFS-only MOS";
    return src || "DMO";
  }

  function describeCell(rowKey, col, data) {
    const ext = col.ext || {};
    const validStr = fmtTime(col.valid_utc, data.tz, state.localTime);
    const base = `[${rowKey}] Valid ${validStr} (f${String(col.lead_hr).padStart(3, "0")})`;
    switch (rowKey) {
      case "HR":
        return `${base} · UTC ${String(col.valid_hr).padStart(2, "0")}Z · Local ${fmtTime(col.valid_utc, data.tz, true, false)}`;
      case "nx":
        if (col.nx === null || col.nx === undefined) return `${base} · No 12-hr extreme at this hour`;
        return `${base} · ${col.valid_hr === 12 ? "Overnight Min (N)" : "Daytime Max (X)"}: ${col.nx}°F`;
      case "TMP": {
        const src = fmtMosSrc(ext.mos_sources?.tmp_f || ext.mos_tier);
        const dmo = ext.dmo_tmp_f !== undefined ? ` · raw DMO ${ext.dmo_tmp_f}°F (${src})` : "";
        return `${base} · ${col.tmp_f}°F (grid ${ext.tmp_grid_f}°F, elev adj ${ext.elev_adj_f >= 0 ? "+" : ""}${ext.elev_adj_f}°F${dmo})`;
      }
      case "DPT": {
        const src = fmtMosSrc(ext.mos_sources?.dpt_f || ext.mos_tier);
        const dmo = ext.dmo_dpt_f !== undefined ? ` · raw DMO ${ext.dmo_dpt_f}°F (${src})` : "";
        return `${base} · ${col.dpt_f}°F (grid ${ext.dpt_grid_f}°F, RH ${ext.rh_pct ?? "—"}%${dmo})`;
      }
      case "CLD": {
        const src = ext.mos_sources?.cld ? ` · ${fmtMosSrc(ext.mos_sources.cld)}` : "";
        const pbk = ext.mos_p_bkn !== undefined ? ` · MOS P(BKN+)=${ext.mos_p_bkn}%${src}` : "";
        return `${base} · ${col.cld} = ${DECODERS.CLD[col.cld] || ""} (Total ${ext.tcdc_pct ?? "—"}%${pbk})`;
      }
      case "WDR":
        return `${base} · ${String(col.wdr).padStart(2, "0")} (${col.wdr === 0 ? "Calm" : ext.wdir_deg + "° true"})`;
      case "WSP": {
        const src = fmtMosSrc(ext.mos_sources?.wsp_kt || ext.mos_tier);
        const dmo = ext.dmo_wsp_kt !== undefined ? ` · raw DMO ${ext.dmo_wsp_kt} kt (${src})` : "";
        return `${base} · ${col.wsp_kt} kt (exact ${ext.wsp_exact_kt ?? "—"} kt, gust ${ext.gust_kt ?? "—"} kt${dmo})`;
      }
      case "P06": {
        const pSrc = ext.mos_sources?.pop6 || ext.mos_tier;
        const srcTag = pSrc === "refs_eas_direct"
          ? `REFS EAS direct (DMO proxy ${ext.dmo_p06 ?? "—"}%)`
          : pSrc === "blend_50_50" || pSrc === "blend_70_30"
          ? `MOS ${fmtMosSrc(pSrc)} (REFS EAS ${ext.refs_eas_pop6_01 ?? "—"}%, DMO ${ext.dmo_p06 ?? "—"}%)`
          : pSrc === "rrfs_refs"
          ? `MOS RRFS+REFS (REFS EAS ${ext.refs_eas_pop6_01 ?? "—"}%, DMO ${ext.dmo_p06 ?? "—"}%)`
          : pSrc === "rrfs_only"
          ? `MOS RRFS-only (DMO ${ext.dmo_p06 ?? "—"}%)`
          : "DMO proxy";
        return `${base} · ${col.p06 !== null ? col.p06 + "% (" + srcTag + ")" : "—"} · 6h QPF: ${ext.qpf06_in ?? "—"}"`;
      }
      case "P12":
        return `${base} · ${col.p12 !== null ? col.p12 + "% (derived from calibrated P06)" : "—"} · 12h QPF: ${ext.qpf12_in ?? "—"}"`;
      case "Q06":
        return `${base} · Cat ${col.q06 ?? "—"}: ${DECODERS.Q06[col.q06] || "—"} (RRFS: ${ext.qpf06_in ?? "—"}")`;
      case "Q12":
        return `${base} · Cat ${col.q12 ?? "—"}: ${DECODERS.Q12[col.q12] || "—"} (RRFS: ${ext.qpf12_in ?? "—"}")`;
      case "T06":
        return `${base} · ${col.t06 || "—"} (Thunderstorm % proxy / Severe uncalibrated) · CAPE: ${ext.cape_jkg ?? "—"} J/kg, REFC: ${ext.refc_dbz ?? "—"} dBZ`;
      case "T12":
        return `${base} · ${col.t12 || "—"} (12h T-storm % proxy / Severe uncalibrated)`;
      case "POZ":
        return `${base} · Conditional freezing precip probability proxy: ${col.poz}%`;
      case "POS":
        return `${base} · Conditional snow probability proxy: ${col.pos}%`;
      case "TYP":
        return `${base} · ${col.typ} = ${DECODERS.TYP[col.typ] || ""}`;
      case "SNW":
        return `${base} · Cat ${col.snw ?? "—"}: ${DECODERS.SNW[col.snw] || "—"} (24h ASNOW: ${ext.snw24_in ?? "—"}")`;
      case "CIG": {
        const src = ext.mos_sources?.cig ? ` · ${fmtMosSrc(ext.mos_sources.cig)}` : "";
        const pm = ext.mos_p_mvfr_cig !== undefined ? ` · MOS P(≤3000)=${ext.mos_p_mvfr_cig}%${src}` : "";
        return `${base} · Cat ${col.cig}: ${DECODERS.CIG[col.cig] || ""} (RRFS: ${ext.ceil_ft !== null && ext.ceil_ft !== undefined ? ext.ceil_ft.toLocaleString() + " ft" : "Unlimited/No BKN-OVC"} · ${ext.flt_cat}${pm})`;
      }
      case "VIS": {
        const src = ext.mos_sources?.vis ? ` · ${fmtMosSrc(ext.mos_sources.vis)}` : "";
        const pm = ext.mos_p_mvfr_vis !== undefined ? ` · MOS P(≤5SM)=${ext.mos_p_mvfr_vis}%${src}` : "";
        return `${base} · Cat ${col.vis}: ${DECODERS.VIS[col.vis] || ""} (RRFS: ${ext.vis_sm ?? "—"} SM · ${ext.flt_cat}${pm})`;
      }
      case "OBV":
        return `${base} · ${col.obv} = ${DECODERS.OBV[col.obv] || ""}`;
      default:
        return base;
    }
  }

  function renderMavGrid(data) {
    const host = el("rrfsMavGrid");
    host.className = `mav-grid ${state.colorize ? "colorize" : ""}`;
    host.innerHTML = "";

    const headerDiv = document.createElement("div");
    headerDiv.className = "mav-header-line";
    headerDiv.textContent = ` ${data.icao.padEnd(4)}   ${data.model} GUIDANCE   ${data.cycle_label}`;
    host.appendChild(headerDiv);

    // Date row aligned on the exact same flex column grid as HR (adapts to Local Time toggle).
    const dtRow = document.createElement("div");
    dtRow.className = "mav-row mav-row-dt";
    const dtLbl = document.createElement("span");
    dtLbl.className = "mav-label";
    dtLbl.textContent = "DT";
    dtRow.appendChild(dtLbl);

    let prevDateKey = null;
    data.columns.forEach((col, i) => {
      const cell = document.createElement("span");
      cell.className = "mav-cell dt-cell";
      const d = new Date(col.valid_utc);
      const mon = state.localTime
        ? d.toLocaleString("en-US", { month: "short", timeZone: data.tz }).toUpperCase()
        : d.toLocaleString("en-US", { month: "short", timeZone: "UTC" }).toUpperCase();
      const day = state.localTime
        ? Number(new Intl.DateTimeFormat("en-US", { day: "numeric", timeZone: data.tz }).format(d))
        : d.getUTCDate();
      const dateKey = `${mon}-${day}`;
      if (dateKey !== prevDateKey) {
        const tag = document.createElement("span");
        tag.className = "dt-tag";
        tag.textContent = `/${mon} ${day}`;
        cell.textContent = "\u00a0";
        cell.appendChild(tag);
        prevDateKey = dateKey;
      } else {
        cell.textContent = "\u00a0";
      }
      cell.dataset.col = String(i);
      dtRow.appendChild(cell);
    });
    host.appendChild(dtRow);

    const rowDefs = [
      { key: "HR", label: "HR", cls: "mav-row-hr", fmt: (c) => state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : String(c.valid_hr).padStart(2, "0") },
      { key: "nx", label: data.nx_label || "N/X", cls: "mav-row-nx", fmt: (c) => c.nx ?? "" },
      { key: "TMP", label: "TMP", fmt: (c) => c.tmp_f ?? "" },
      { key: "DPT", label: "DPT", fmt: (c) => c.dpt_f ?? "" },
      { key: "CLD", label: "CLD", fmt: (c) => c.cld ?? "" },
      { key: "WDR", label: "WDR", fmt: (c) => c.wdr !== null && c.wdr !== undefined ? String(c.wdr).padStart(2, "0") : "" },
      { key: "WSP", label: "WSP", fmt: (c) => c.wsp_kt !== null && c.wsp_kt !== undefined ? String(c.wsp_kt).padStart(2, "0") : "" },
      { key: "P06", label: "P06", fmt: (c) => c.p06 ?? "" },
      { key: "P12", label: "P12", fmt: (c) => c.p12 ?? "" },
      { key: "Q06", label: "Q06", fmt: (c) => c.q06 ?? "" },
      { key: "Q12", label: "Q12", fmt: (c) => c.q12 ?? "" },
      { key: "T06", label: "T06", tstorm: true, fmt: (c) => c.t06 ?? "" },
      { key: "T12", label: "T12", tstorm: true, fmt: (c) => c.t12 ?? "" },
      { key: "POZ", label: "POZ", fmt: (c) => c.poz ?? "" },
      { key: "POS", label: "POS", fmt: (c) => c.pos ?? "" },
      { key: "TYP", label: "TYP", fmt: (c) => c.typ ?? "" },
      { key: "SNW", label: "SNW", fmt: (c) => c.snw ?? "" },
      { key: "CIG", label: "CIG", fmt: (c) => c.cig ?? "" },
      { key: "VIS", label: "VIS", fmt: (c) => c.vis ?? "" },
      { key: "OBV", label: "OBV", fmt: (c) => c.obv ?? "" },
    ];

    for (const def of rowDefs) {
      const rowDiv = document.createElement("div");
      rowDiv.className = `mav-row ${def.cls || ""}`;
      const lbl = document.createElement("span");
      lbl.className = "mav-label";
      lbl.textContent = def.label;
      rowDiv.appendChild(lbl);

      data.columns.forEach((col, i) => {
        const span = document.createElement("span");
        const val = String(def.fmt(col));
        span.className = `mav-cell ${def.tstorm ? "tstorm-cell" : ""} ${cellColorClass(def.key, col)}`;
        if (def.tstorm && val) {
          const inner = document.createElement("span");
          inner.className = "tstorm-val";
          inner.textContent = val;
          span.textContent = "\u00a0";
          span.appendChild(inner);
        } else {
          span.textContent = val;
        }
        span.addEventListener("mouseenter", () => {
          el("cellInspector").textContent = describeCell(def.key, col, data);
        });
        span.addEventListener("click", () => {
          if (state.selectedCell) state.selectedCell.classList.remove("selected");
          span.classList.add("selected");
          state.selectedCell = span;
          el("cellInspector").textContent = describeCell(def.key, col, data);
        });
        span.dataset.row = def.key;
        span.dataset.col = String(i);
        rowDiv.appendChild(span);
      });

      host.appendChild(rowDiv);
    }

    const stManifest = state.manifest.stations.find((s) => s.icao === data.icao);
    if (stManifest) {
      el("downloadTxtBtn").href = `${DATA_BASE}/${stManifest.txt_file}`;
      el("downloadJsonBtn").href = `${DATA_BASE}/${stManifest.json_file}`;
    }
  }

  function renderGfsComparison(data) {
    const sec = el("gfsSection");
    const gfs = data.gfs_mav;
    if (!state.compareGfs || !gfs || !gfs.raw_text) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    const sameCycle = gfs.cycle_utc === data.cycle_utc;
    el("gfsCycleLabel").textContent = `· ${fmtTime(gfs.cycle_utc, data.tz, false)}${sameCycle ? " (matched cycle)" : " (latest available)"}`;
    el("gfsRawPre").textContent = gfs.raw_text;

    const gfsByValid = new Map((gfs.columns || []).map((c) => [c.valid_utc, c]));
    const matched = data.columns.filter((c) => gfsByValid.has(c.valid_utc));
    const wrap = el("diffStripWrap");
    if (!matched.length) {
      wrap.innerHTML = "";
      return;
    }

    const fmtDelta = (a, b, unit = "") => {
      if (a === null || a === undefined || b === null || b === undefined) return `<td class="delta-zero">—</td>`;
      const d = a - b;
      const cls = d > 0 ? "delta-pos" : d < 0 ? "delta-neg" : "delta-zero";
      return `<td class="${cls}">${d > 0 ? "+" : ""}${d}${unit}</td>`;
    };

    const headCols = matched
      .map((c) => `<th>${state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : String(c.valid_hr).padStart(2, "0") + "Z"}</th>`)
      .join("");
    const tmpRow = matched.map((c) => fmtDelta(c.tmp_f, gfsByValid.get(c.valid_utc).tmp_f)).join("");
    const dptRow = matched.map((c) => fmtDelta(c.dpt_f, gfsByValid.get(c.valid_utc).dpt_f)).join("");
    const wspRow = matched.map((c) => fmtDelta(c.wsp_kt, gfsByValid.get(c.valid_utc).wsp_kt)).join("");
    const p06Row = matched.map((c) => fmtDelta(c.p06, gfsByValid.get(c.valid_utc).p06)).join("");

    wrap.innerHTML = `
      <table class="diff-table">
        <thead><tr><th>RRFS − GFS</th>${headCols}</tr></thead>
        <tbody>
          <tr><td>Δ TMP (°F)</td>${tmpRow}</tr>
          <tr><td>Δ DPT (°F)</td>${dptRow}</tr>
          <tr><td>Δ WSP (kt)</td>${wspRow}</tr>
          <tr><td>Δ P06 (%)</td>${p06Row}</tr>
        </tbody>
      </table>
    `;
  }

  function makeSvgFrame(host, width = 580, height = 220) {
    host.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
    host.appendChild(svg);
    return svg;
  }

  function renderTempChart(data) {
    const svg = makeSvgFrame(el("chartTemp"));
    const W = 580, H = 220, M = { t: 16, r: 16, b: 30, l: 42 };
    const cols = data.columns;
    const gfsMap = new Map((data.gfs_mav?.columns || []).map((c) => [c.valid_utc, c]));

    const allVals = [];
    for (const c of cols) {
      if (c.tmp_f !== null) allVals.push(c.tmp_f);
      if (c.dpt_f !== null) allVals.push(c.dpt_f);
      const gc = state.compareGfs ? gfsMap.get(c.valid_utc) : null;
      if (gc?.tmp_f !== null && gc?.tmp_f !== undefined) allVals.push(gc.tmp_f);
      if (gc?.dpt_f !== null && gc?.dpt_f !== undefined) allVals.push(gc.dpt_f);
    }
    if (!allVals.length) return;
    let yMin = Math.floor((Math.min(...allVals) - 4) / 5) * 5;
    let yMax = Math.ceil((Math.max(...allVals) + 4) / 5) * 5;
    if (yMax === yMin) yMax += 10;

    const x = (i) => M.l + (i / Math.max(1, cols.length - 1)) * (W - M.l - M.r);
    const y = (v) => M.t + ((yMax - v) / (yMax - yMin)) * (H - M.t - M.b);

    // Gridlines
    const step = yMax - yMin > 40 ? 10 : 5;
    for (let v = yMin; v <= yMax; v += step) {
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: v === 32 ? "#38bdf8" : "var(--border)", "stroke-width": v === 32 ? 1.2 : 1, "stroke-dasharray": v === 32 ? "4 3" : "none", opacity: v === 32 ? 0.7 : 0.6 }));
      svg.appendChild(svgEl("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 10, "font-family": "var(--mono)" }, `${v}°`));
    }
    if (yMin < 32 && yMax > 32) {
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y(32), y2: y(32), stroke: "#38bdf8", "stroke-width": 1.1, "stroke-dasharray": "4 3", opacity: 0.75 }));
    }

    const polyline = (getter, color, width = 2, dash = null) => {
      const pts = [];
      cols.forEach((c, i) => {
        const val = getter(c);
        if (val !== null && val !== undefined) pts.push(`${x(i).toFixed(1)},${y(val).toFixed(1)}`);
      });
      if (pts.length > 1) {
        const attrs = { fill: "none", stroke: color, "stroke-width": width, points: pts.join(" "), "stroke-linejoin": "round", "stroke-linecap": "round" };
        if (dash) attrs["stroke-dasharray"] = dash;
        svg.appendChild(svgEl("polyline", attrs));
      }
    };

    if (state.compareGfs) {
      polyline((c) => gfsMap.get(c.valid_utc)?.tmp_f, "var(--tmp)", 1.5, "4 4");
      polyline((c) => gfsMap.get(c.valid_utc)?.dpt_f, "var(--dpt)", 1.5, "4 4");
    }
    polyline((c) => c.tmp_f, "var(--tmp)", 2.3);
    polyline((c) => c.dpt_f, "var(--dpt)", 2.1);

    if (yMin < 32 && yMax > 32) {
      svg.appendChild(svgEl("rect", { x: W - M.r - 35, y: y(32) - 13, width: 33, height: 11, rx: 3, fill: "var(--bg-elev)", opacity: 0.92 }));
      svg.appendChild(svgEl("text", { x: W - M.r - 3, y: y(32) - 4, "text-anchor": "end", fill: "#38bdf8", "font-size": 9, "font-family": "var(--mono)" }, "32°F"));
    }

    cols.forEach((c, i) => {
      if (i % 3 === 0 || i === cols.length - 1) {
        const lbl = state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : `${String(c.valid_hr).padStart(2, "0")}Z`;
        svg.appendChild(svgEl("text", { x: x(i), y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--mono)" }, lbl));
      }
      const gc = gfsMap.get(c.valid_utc);
      const hit = svgEl("rect", { x: x(i) - 10, y: M.t, width: 20, height: H - M.t - M.b, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (e) => {
        const gfsTxt = gc && state.compareGfs ? `\nGFS  TMP ${gc.tmp_f ?? "—"}°F | DPT ${gc.dpt_f ?? "—"}°F` : "";
        showTooltip(e, `${fmtTime(c.valid_utc, data.tz, state.localTime)} (f${String(c.lead_hr).padStart(3, "0")})\nRRFS TMP ${c.tmp_f ?? "—"}°F | DPT ${c.dpt_f ?? "—"}°F${gfsTxt}`);
      });
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
      if (c.tmp_f !== null) svg.appendChild(svgEl("circle", { cx: x(i), cy: y(c.tmp_f), r: 2.3, fill: "var(--tmp)" }));
      if (c.dpt_f !== null) svg.appendChild(svgEl("circle", { cx: x(i), cy: y(c.dpt_f), r: 2.1, fill: "var(--dpt)" }));
    });
  }

  function renderWindChart(data) {
    const svg = makeSvgFrame(el("chartWind"));
    const W = 580, H = 220, M = { t: 24, r: 16, b: 30, l: 42 };
    const cols = data.columns;
    const gfsMap = new Map((data.gfs_mav?.columns || []).map((c) => [c.valid_utc, c]));

    let yMax = 20;
    for (const c of cols) {
      if (c.wsp_kt) yMax = Math.max(yMax, c.wsp_kt);
      if (c.ext?.gust_kt) yMax = Math.max(yMax, c.ext.gust_kt);
      if (state.compareGfs && gfsMap.get(c.valid_utc)?.wsp_kt) yMax = Math.max(yMax, gfsMap.get(c.valid_utc).wsp_kt);
    }
    yMax = Math.ceil((yMax + 4) / 5) * 5;
    const x = (i) => M.l + (i / Math.max(1, cols.length - 1)) * (W - M.l - M.r);
    const y = (v) => M.t + ((yMax - v) / yMax) * (H - M.t - M.b);

    for (let v = 0; v <= yMax; v += yMax > 30 ? 10 : 5) {
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--border)", opacity: 0.6 }));
      svg.appendChild(svgEl("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 10, "font-family": "var(--mono)" }, `${v}`));
    }

    const line = (getter, color, width, dash = null) => {
      const pts = [];
      cols.forEach((c, i) => {
        const val = getter(c);
        if (val !== null && val !== undefined) pts.push(`${x(i).toFixed(1)},${y(val).toFixed(1)}`);
      });
      if (pts.length > 1) {
        const attrs = { fill: "none", stroke: color, "stroke-width": width, points: pts.join(" ") };
        if (dash) attrs["stroke-dasharray"] = dash;
        svg.appendChild(svgEl("polyline", attrs));
      }
    };

    if (state.compareGfs) line((c) => gfsMap.get(c.valid_utc)?.wsp_kt, "var(--gfs)", 1.5, "4 4");
    line((c) => c.ext?.gust_kt, "var(--gust)", 1.5, "2 2");
    line((c) => c.wsp_kt, "var(--wsp)", 2.3);

    cols.forEach((c, i) => {
      // Direction arrows pointing *toward* wind travel ( meteorological FROM + 180° ).
      if (c.wsp_kt > 0 && c.ext?.wdir_deg !== null && c.ext?.wdir_deg !== undefined) {
        const rot = (c.ext.wdir_deg + 180) % 360;
        const g = svgEl("g", { transform: `translate(${x(i).toFixed(1)}, 12) rotate(${rot.toFixed(0)})` });
        g.appendChild(svgEl("path", { d: "M0,-5 L3.2,4 L0,2 L-3.2,4 Z", fill: "var(--wsp)", opacity: 0.85 }));
        svg.appendChild(g);
      }
      if (i % 3 === 0 || i === cols.length - 1) {
        const lbl = state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : `${String(c.valid_hr).padStart(2, "0")}Z`;
        svg.appendChild(svgEl("text", { x: x(i), y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--mono)" }, lbl));
      }
      const gc = gfsMap.get(c.valid_utc);
      const hit = svgEl("rect", { x: x(i) - 10, y: M.t - 16, width: 20, height: H - M.t - M.b + 16, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (e) => {
        const gfsTxt = gc && state.compareGfs ? `\nGFS  ${gc.wdr !== null ? String(gc.wdr).padStart(2, "0") + "0°" : "—"} @ ${gc.wsp_kt ?? "—"} kt` : "";
        showTooltip(e, `${fmtTime(c.valid_utc, data.tz, state.localTime)}\nRRFS ${c.wdr === 0 ? "CALM" : (c.ext?.wdir_deg ?? "—") + "°"} @ ${c.wsp_kt ?? "—"} kt (gust ${c.ext?.gust_kt ?? "—"})${gfsTxt}`);
      });
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
    });
  }

  function renderPrecipChart(data) {
    const svg = makeSvgFrame(el("chartPrecip"));
    const W = 580, H = 220, M = { t: 16, r: 40, b: 30, l: 42 };
    const gfsMap = new Map((data.gfs_mav?.columns || []).map((c) => [c.valid_utc, c]));
    const pts = data.columns.filter((c) => c.p06 !== null && c.p06 !== undefined);
    if (!pts.length) {
      svg.appendChild(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "var(--muted)", "font-size": 12 }, "No 6-hr precip periods"));
      return;
    }

    const qpfMax = Math.max(0.25, ...pts.map((c) => c.ext?.qpf06_in || 0));
    const slotW = (W - M.l - M.r) / pts.length;
    const yPop = (p) => M.t + ((100 - p) / 100) * (H - M.t - M.b);
    const yQpf = (q) => M.t + ((qpfMax - q) / qpfMax) * (H - M.t - M.b);

    for (const p of [0, 25, 50, 75, 100]) {
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: yPop(p), y2: yPop(p), stroke: "var(--border)", opacity: 0.6 }));
      svg.appendChild(svgEl("text", { x: M.l - 6, y: yPop(p) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--mono)" }, `${p}%`));
    }
    svg.appendChild(svgEl("text", { x: W - M.r + 6, y: M.t + 6, fill: "var(--qpf)", "font-size": 9.5, "font-family": "var(--mono)" }, `${qpfMax.toFixed(2)}"`));
    svg.appendChild(svgEl("text", { x: W - M.r + 6, y: H - M.b + 4, fill: "var(--qpf)", "font-size": 9.5, "font-family": "var(--mono)" }, `0.00"`));

    pts.forEach((c, i) => {
      const cx = M.l + i * slotW + slotW / 2;
      const bw = Math.min(18, slotW * (state.compareGfs ? 0.34 : 0.56));
      const rx = state.compareGfs ? cx - bw - 1 : cx - bw / 2;
      const barH = H - M.b - yPop(c.p06);
      svg.appendChild(svgEl("rect", { x: rx, y: yPop(c.p06), width: bw, height: Math.max(1, barH), rx: 2, fill: "var(--pop)", opacity: 0.85 }));

      const gc = gfsMap.get(c.valid_utc);
      if (state.compareGfs && gc?.p06 !== null && gc?.p06 !== undefined) {
        const gh = H - M.b - yPop(gc.p06);
        svg.appendChild(svgEl("rect", { x: cx + 1, y: yPop(gc.p06), width: bw, height: Math.max(1, gh), rx: 2, fill: "var(--gfs)", opacity: 0.65 }));
      }

      const q = c.ext?.qpf06_in || 0;
      if (q > 0) {
        svg.appendChild(svgEl("circle", { cx, cy: yQpf(q), r: 3.5, fill: "var(--qpf)", stroke: "var(--bg)", "stroke-width": 1.2 }));
      }
      const lbl = state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : `${String(c.valid_hr).padStart(2, "0")}Z`;
      svg.appendChild(svgEl("text", { x: cx, y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": 9.2, "font-family": "var(--mono)" }, lbl));

      const hit = svgEl("rect", { x: M.l + i * slotW, y: M.t, width: slotW, height: H - M.t - M.b, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (e) => {
        const gfsTxt = gc && state.compareGfs ? `\nGFS  P06 ${gc.p06 ?? "—"}% | Q06 cat ${gc.q06 ?? "—"}` : "";
        showTooltip(e, `6h ending ${fmtTime(c.valid_utc, data.tz, state.localTime)}\nRRFS P06* ${c.p06}% | QPF ${q.toFixed(2)}" (cat ${c.q06})\nTYP ${c.typ} (POS ${c.pos}%, POZ ${c.poz}%)${gfsTxt}`);
      });
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
    });
  }

  function renderAviationChart(data) {
    const svg = makeSvgFrame(el("chartAviation"));
    const W = 580, H = 220, M = { t: 28, r: 42, b: 30, l: 48 };
    const cols = data.columns;
    const x = (i) => M.l + (i / Math.max(1, cols.length - 1)) * (W - M.l - M.r);
    const slotW = (W - M.l - M.r) / Math.max(1, cols.length - 1);

    const fltColors = { VFR: "var(--vfr)", MVFR: "var(--mvfr)", IFR: "var(--ifr)", LIFR: "var(--lifr)" };

    // Top Flight Category ribbon
    cols.forEach((c, i) => {
      const cat = c.ext?.flt_cat || "VFR";
      const rx = Math.max(M.l, x(i) - slotW / 2);
      const rw = i === 0 || i === cols.length - 1 ? slotW / 2 : slotW;
      svg.appendChild(svgEl("rect", { x: rx, y: 6, width: Math.max(4, rw), height: 14, fill: fltColors[cat] || "var(--muted)", opacity: 0.9 }));
    });
    svg.appendChild(svgEl("text", { x: M.l - 6, y: 16, "text-anchor": "end", fill: "var(--muted)", "font-size": 9, "font-family": "var(--mono)" }, "CAT"));

    // Plot ceiling (log-like capped at 12,000 ft) & visibility (0-10 SM)
    const maxCeil = 12000;
    const yCeil = (ft) => M.t + ((maxCeil - Math.min(maxCeil, ft)) / maxCeil) * (H - M.t - M.b);
    const yVis = (sm) => M.t + ((10 - Math.min(10, sm)) / 10) * (H - M.t - M.b);

    for (const ft of [0, 1000, 3000, 6000, 12000]) {
      svg.appendChild(svgEl("line", { x1: M.l, x2: W - M.r, y1: yCeil(ft), y2: yCeil(ft), stroke: "var(--border)", opacity: ft === 1000 || ft === 3000 ? 0.9 : 0.5, "stroke-dasharray": ft === 1000 || ft === 3000 ? "3 3" : "none" }));
      svg.appendChild(svgEl("text", { x: M.l - 6, y: yCeil(ft) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 9.2, "font-family": "var(--mono)" }, ft === 12000 ? "12k+" : ft === 0 ? "0" : `${ft / 1000}k`));
    }
    svg.appendChild(svgEl("text", { x: W - M.r + 5, y: M.t + 6, fill: "#fbbf24", "font-size": 9, "font-family": "var(--mono)" }, "10SM"));
    svg.appendChild(svgEl("text", { x: W - M.r + 5, y: H - M.b + 4, fill: "#fbbf24", "font-size": 9, "font-family": "var(--mono)" }, "0SM"));

    const visPts = cols.map((c, i) => (c.ext?.vis_sm !== null && c.ext?.vis_sm !== undefined ? `${x(i).toFixed(1)},${yVis(c.ext.vis_sm).toFixed(1)}` : null)).filter(Boolean);
    if (visPts.length > 1) {
      svg.appendChild(svgEl("polyline", { fill: "none", stroke: "#fbbf24", "stroke-width": 1.6, "stroke-dasharray": "3 3", points: visPts.join(" ") }));
    }

    cols.forEach((c, i) => {
      const ceilFt = c.ext?.ceil_ft !== null && c.ext?.ceil_ft !== undefined ? c.ext.ceil_ft : maxCeil;
      const barTop = yCeil(ceilFt);
      svg.appendChild(svgEl("circle", { cx: x(i), cy: barTop, r: 3.4, fill: fltColors[c.ext?.flt_cat] || "var(--accent)", stroke: "var(--bg)", "stroke-width": 1 }));
      if (i % 3 === 0 || i === cols.length - 1) {
        const lbl = state.localTime ? fmtTime(c.valid_utc, data.tz, true, false) : `${String(c.valid_hr).padStart(2, "0")}Z`;
        svg.appendChild(svgEl("text", { x: x(i), y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--mono)" }, lbl));
      }
      const hit = svgEl("rect", { x: x(i) - 10, y: 6, width: 20, height: H - 36, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (e) => {
        const cTxt = c.ext?.ceil_ft !== null && c.ext?.ceil_ft !== undefined ? `${c.ext.ceil_ft.toLocaleString()} ft` : "UNL";
        showTooltip(e, `${fmtTime(c.valid_utc, data.tz, state.localTime)}\nFlight Cat: ${c.ext?.flt_cat}\nCIG ${c.cig} (${cTxt}) | VIS ${c.vis} (${c.ext?.vis_sm ?? "—"} SM)\nOBV: ${c.obv} | CLD: ${c.cld}`);
      });
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
    });
  }

  function renderAll(data) {
    renderTabs();
    renderSummary(data);
    renderMavGrid(data);
    renderGfsComparison(data);
    renderTempChart(data);
    renderWindChart(data);
    renderPrecipChart(data);
    renderAviationChart(data);
  }

  async function selectStation(icao) {
    state.activeIcao = icao;
    state.selectedCell = null;
    try {
      const data = await loadStation(icao);
      renderAll(data);
      el("loadingCard").classList.add("hidden");
      el("errorCard").classList.add("hidden");
      el("dashboard").classList.remove("hidden");
    } catch (err) {
      el("errorCard").textContent = err.message;
      el("errorCard").classList.remove("hidden");
      el("dashboard").classList.add("hidden");
    }
  }

  function bindControls() {
    el("themeToggle").addEventListener("click", () => {
      const html = document.documentElement;
      html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
    });
    el("colorizeToggle").addEventListener("change", (e) => {
      state.colorize = e.target.checked;
      if (state.activeIcao && state.stationCache[state.activeIcao]) renderMavGrid(state.stationCache[state.activeIcao]);
    });
    el("gfsCompareToggle").addEventListener("change", (e) => {
      state.compareGfs = e.target.checked;
      if (state.activeIcao && state.stationCache[state.activeIcao]) renderAll(state.stationCache[state.activeIcao]);
    });
    el("localTimeToggle").addEventListener("change", (e) => {
      state.localTime = e.target.checked;
      if (state.activeIcao && state.stationCache[state.activeIcao]) renderAll(state.stationCache[state.activeIcao]);
    });
    el("refreshMetarBtn")?.addEventListener("click", () => refreshAllLiveMetars(true));
    el("copyMavBtn").addEventListener("click", async () => {
      const d = state.stationCache[state.activeIcao];
      if (!d) return;
      await navigator.clipboard.writeText(d.raw_text);
      el("copyMavBtn").textContent = "Copied!";
      setTimeout(() => (el("copyMavBtn").textContent = "Copy MAV"), 1400);
    });
    el("copyGfsBtn").addEventListener("click", async () => {
      const d = state.stationCache[state.activeIcao];
      if (!d?.gfs_mav?.raw_text) return;
      await navigator.clipboard.writeText(d.gfs_mav.raw_text);
      el("copyGfsBtn").textContent = "Copied!";
      setTimeout(() => (el("copyGfsBtn").textContent = "Copy GFS MAV"), 1400);
    });
  }

  async function loadAndRenderVerification(manifest) {
    const sec = el("verificationSection");
    if (!manifest.verification_file) {
      sec.classList.add("hidden");
      return;
    }
    try {
      const resp = await fetch(`${DATA_BASE}/${manifest.verification_file}`, { cache: "no-store" });
      if (!resp.ok) {
        sec.classList.add("hidden");
        return;
      }
      const v = await resp.json();
      sec.classList.remove("hidden");
      el("verifSub").textContent = `· ${v.split}`;
      el("verifBadge").textContent = `Trained ${fmtTime(v.trained_utc, null, false)}`;

      const tierNames = ["rrfs_refs", "rrfs_only"].filter((t) => v.tiers && v.tiers[t]);
      const dsParts = tierNames.map((t) => {
        const ti = v.tiers[t];
        const dsList = Object.entries(ti.datasets || {}).map(([k, n]) => `${k}:${n}`).join(", ");
        return `${t} (n=${ti.n_total}, train=${ti.n_train}, test=${ti.n_test} · ${dsList})`;
      });
      el("verifDatasets").textContent = dsParts.join("  |  ");

      const host = el("verifContent");
      host.innerHTML = "";

      if (v.apples_to_apples && v.apples_to_apples.best_source_map) {
        const a = v.apples_to_apples;
        const aBlock = document.createElement("div");
        const aTitle = document.createElement("div");
        aTitle.className = "verif-tier-title";
        aTitle.textContent = `Active Per-Variable Best-Source Blend (Apples-to-Apples ops hold-out: n=${a.n_test}, ${a.test_cycles} cycles)`;
        aBlock.appendChild(aTitle);
        let aHtml = `<div class="verif-scroll"><table class="verif-table">
          <thead><tr><th>Variable</th><th>Selected Winner</th><th>rrfs_only</th><th>rrfs_refs</th><th>50/50 Blend</th><th>70/30 Blend</th><th>Direct / Raw</th></tr></thead><tbody>`;
        for (const [k, label] of [["tmp_f", "TMP (°F) RMSE"], ["dpt_f", "DPT (°F) RMSE"], ["wsp_kt", "WSP (kt) RMSE"]]) {
          const info = a.continuous?.[k];
          if (!info) continue;
          const sc = info.scores || {};
          aHtml += `<tr><td>${label}</td><td class="verif-improve">${info.winner}</td><td>${sc.rrfs_only ? sc.rrfs_only.rmse.toFixed(2) : "—"}</td><td>${sc.rrfs_refs ? sc.rrfs_refs.rmse.toFixed(2) : "—"}</td><td>—</td><td>—</td><td class="muted">${sc.raw_rrfs ? "Raw " + sc.raw_rrfs.rmse.toFixed(2) : "—"}</td></tr>`;
        }
        for (const [k, label] of [["pop6", "P06 Brier"], ["cld_ge_bk", "CLD≥BKN Brier"], ["cig_lt_3000", "CIG≤3000 Brier"], ["vis_le_5", "VIS≤5 Brier"], ["obv_any", "OBV Brier"]]) {
          const info = a.probabilities?.[k];
          if (!info) continue;
          const sc = info.scores || {};
          const rawTxt = sc.refs_eas_direct
            ? `REFS EAS ${sc.refs_eas_direct.brier.toFixed(4)} / DMO ${sc.raw_rrfs_proxy.brier.toFixed(4)}`
            : "—";
          aHtml += `<tr><td>${label}</td><td class="verif-improve">${info.winner}</td><td>${sc.rrfs_only ? sc.rrfs_only.brier.toFixed(4) : "—"}</td><td>${sc.rrfs_refs ? sc.rrfs_refs.brier.toFixed(4) : "—"}</td><td>${sc.blend_50_50 ? sc.blend_50_50.brier.toFixed(4) : "—"}</td><td>${sc.blend_70_30 ? sc.blend_70_30.brier.toFixed(4) : "—"}</td><td class="muted">${rawTxt}</td></tr>`;
        }
        aHtml += `</tbody></table></div>`;
        aBlock.innerHTML += aHtml;
        host.appendChild(aBlock);
      }

      for (const t of tierNames) {
        const ti = v.tiers[t];
        const block = document.createElement("div");
        const title = document.createElement("div");
        title.className = "verif-tier-title";
        title.textContent = t === "rrfs_refs"
          ? "Tier A: RRFS + REFS Ensemble Statistical MOS (used for f006–f060)"
          : "Tier B: RRFS-Only Multi-Season Statistical MOS (4 seasons · used for f066–f072 / fallback)";
        block.appendChild(title);

        let html = `<div class="verif-scroll"><table class="verif-table">
          <thead><tr><th>Continuous</th><th>n (test)</th><th>Raw MAE</th><th>MOS MAE</th><th>Raw RMSE</th><th>MOS RMSE</th><th>Raw Bias</th><th>MOS Bias</th></tr></thead><tbody>`;
        for (const [k, label] of [["tmp_f", "TMP (°F)"], ["dpt_f", "DPT (°F)"], ["wsp_kt", "WSP (kt)"]]) {
          const ov = ti.continuous?.[k]?.overall;
          if (!ov) continue;
          const r = ov.raw_rrfs, m = ov.mos;
          const rmseCls = m.rmse < r.rmse ? "verif-improve" : m.rmse > r.rmse ? "verif-worse" : "";
          const maeCls = m.mae < r.mae ? "verif-improve" : m.mae > r.mae ? "verif-worse" : "";
          html += `<tr><td>${label}</td><td>${m.n}</td><td>${r.mae.toFixed(2)}</td><td class="${maeCls}">${m.mae.toFixed(2)}</td><td>${r.rmse.toFixed(2)}</td><td class="${rmseCls}">${m.rmse.toFixed(2)}</td><td>${r.bias >= 0 ? "+" : ""}${r.bias.toFixed(2)}</td><td>${m.bias >= 0 ? "+" : ""}${m.bias.toFixed(2)}</td></tr>`;
        }
        html += `</tbody></table></div>`;

        html += `<div class="verif-scroll" style="margin-top:8px"><table class="verif-table">
          <thead><tr><th>Probability / Category</th><th>Status / n_pos</th><th>Base Rate</th><th>Brier</th><th>Skill (BSS)</th><th>AUC</th><th>Baseline Brier</th></tr></thead><tbody>`;
        for (const [k, label] of [
          ["pop6", "P06 (≥0.01\")"],
          ["cld_ge_bk", "CLD ≥ BKN"],
          ["cig_lt_3000", "CIG ≤ 3000 ft"],
          ["vis_le_5", "VIS ≤ 5 SM"],
          ["obv_any", "OBV (BR/FG/HZ)"],
          ["pos_cond", "POS (Snow | Precip)"],
          ["poz_cond", "POZ (FZRA/PL | Precip)"],
        ]) {
          const pv = ti.probabilities?.[k];
          if (!pv) continue;
          if (pv.status !== "trained" || !pv.mos) {
            html += `<tr><td>${label}</td><td class="muted">${pv.status} (n_pos=${pv.n_pos_train ?? 0})</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>`;
            continue;
          }
          const m = pv.mos;
          const bssCls = m.bss > 0 ? "verif-improve" : m.bss < 0 ? "verif-worse" : "";
          const baseTxt = pv.raw_refs_eas
            ? `REFS EAS ${pv.raw_refs_eas.brier.toFixed(4)} / DMO ${pv.raw_rrfs_proxy.brier.toFixed(4)}`
            : pv.raw_rrfs_proxy
            ? `DMO ${pv.raw_rrfs_proxy.brier.toFixed(4)}`
            : `Climo ${m.brier_climo.toFixed(4)}`;
          html += `<tr><td>${label}</td><td>${m.n_pos}/${m.n}</td><td>${(m.base_rate * 100).toFixed(1)}%</td><td>${m.brier.toFixed(4)}</td><td class="${bssCls}">${m.bss >= 0 ? "+" : ""}${m.bss.toFixed(3)}</td><td>${m.auc !== null ? m.auc.toFixed(3) : "—"}</td><td class="muted">${baseTxt}</td></tr>`;
        }
        html += `</tbody></table></div>`;
        block.innerHTML += html;
        host.appendChild(block);
      }
    } catch (err) {
      sec.classList.add("hidden");
    }
  }

  async function loadAndRenderLiveVerification() {
    const sec = el("liveVerifSection");
    if (!sec) return;
    try {
      const resp = await fetch(`${DATA_BASE}/live_verif_cumulative.json?t=${Date.now()}`, { cache: "no-store" });
      if (!resp.ok) {
        sec.classList.add("hidden");
        return;
      }
      const v = await resp.json();
      const matched = v.matched_apples_to_apples || v.three_way_matched;
      if (!matched || !Object.keys(matched).length) {
        sec.classList.add("hidden");
        return;
      }
      sec.classList.remove("hidden");
      const nWay = v.n_way || Object.keys(matched).length;
      const sample = Object.values(matched)[0];
      el("liveVerifSub").textContent = `· ${nWay}-Way Matched Apples-to-Apples (${v.window})`;
      el("liveVerifMeta").textContent = `${sample.n_cycles} cycles · ${sample.n_rows} matched station-hours per model · Obs: ${Object.entries(v.obs_source_counts || {}).map(([k, n]) => `${k}:${n}`).join(", ")}`;
      el("liveVerifBadge").textContent = `Updated ${fmtTime(v.generated_utc || v.end_utc, null, false)}`;

      const modelOrder = ["Raw RRFS DMO", "RRFS/REFS MOS", "GFS MOS (MAV)", "NBM (NBS)"].filter((m) => matched[m]);
      let html = `<div class="verif-scroll"><table class="verif-table">
        <thead><tr><th>Model</th><th>TMP RMSE / Bias</th><th>DPT RMSE / Bias</th><th>WSP RMSE / Bias</th><th>WDIR MAE</th><th>P06 Brier / AUC</th><th>CLD CSI / FB</th><th>CIG CSI / FB</th><th>VIS CSI / FB</th></tr></thead><tbody>`;
      for (const mname of modelOrder) {
        const d = matched[mname];
        const cls = mname === "RRFS/REFS MOS" ? " class=\"verif-improve\"" : "";
        const fmtR = (o) => o?.n > 0 ? `${o.rmse.toFixed(2)} (${o.bias >= 0 ? "+" : ""}${o.bias.toFixed(2)})` : "—";
        const fmtC = (o) => o?.n > 0 && o.csi !== null ? `${o.csi.toFixed(2)} / ${o.freq_bias.toFixed(2)}` : "—";
        const p06 = d.p06_prob?.n > 0 ? `${d.p06_prob.brier.toFixed(4)} / ${d.p06_prob.auc !== null ? d.p06_prob.auc.toFixed(3) : "—"}` : "—";
        const wd = d.wdir?.n > 0 ? `${d.wdir.mae_deg.toFixed(1)}°` : "—";
        html += `<tr><td${cls}>${mname}</td><td>${fmtR(d.tmp_f)}</td><td>${fmtR(d.dpt_f)}</td><td>${fmtR(d.wsp_kt)}</td><td>${wd}</td><td>${p06}</td><td>${fmtC(d.cld_bkn_cat)}</td><td>${fmtC(d.cig_mvfr_cat)}</td><td>${fmtC(d.vis_mvfr_cat)}</td></tr>`;
      }
      html += `</tbody></table></div>`;
      el("liveVerifContent").innerHTML = html;
    } catch (err) {
      sec.classList.add("hidden");
    }
  }

  async function init() {
    bindControls();
    try {
      const manifest = await loadManifest();
      state.manifest = manifest;
      el("cycleSubtitle").textContent = `${manifest.model} · Cycle ${manifest.cycle_label} · Source: ${manifest.rrfs_source.toUpperCase()} · Updated ${fmtTime(manifest.generated_utc, null, false)}`;
      if (manifest.source_mode && manifest.source_mode.endsWith("_mos")) {
        el("phaseBadge").textContent = "Trained MOS";
        el("phaseBadge").className = "badge badge-mos";
        el("phaseBadge").title = manifest.phase_label || "Trained Ridge + L2 Logistic MOS equations";
        const bt = el("bulletinTitle");
        if (bt) bt.innerHTML = `${manifest.model} Bulletin <span class="muted">(Exact 69-Col MAV Layout)</span>`;
      }
      if (manifest.refs_enabled) {
        el("refsBadge").textContent = "REFS: Active";
        el("refsBadge").className = "badge badge-mos";
      }
      if (manifest.archive_stats) {
        const s = manifest.archive_stats;
        el("archiveStats").textContent = `Live Archive: ${s.rrfs_cycles} cycle(s) · ${s.forecast_rows} forecast rows · ${s.metar_rows} METAR obs`;
      }
      if (!manifest.stations.length) throw new Error("No stations found in manifest.");
      await selectStation(manifest.stations[0].icao);
      await loadAndRenderVerification(manifest);
      await loadAndRenderLiveVerification();
      refreshAllLiveMetars(false);
      scheduleHourlyMetarUpdates();
    } catch (err) {
      el("loadingCard").classList.add("hidden");
      el("errorCard").textContent = err.message;
      el("errorCard").classList.remove("hidden");
    }
  }

  init();
})();
