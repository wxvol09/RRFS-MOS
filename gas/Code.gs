/**
 * Google Apps Script 6-hour emailer for RRFS/REFS MOS (East Tennessee).
 *
 * Reads lightweight static JSON/TXT bulletins published on GitHub Pages
 * (zero GRIB2 processing inside Apps Script!) and emails a clean HTML report
 * only when a newer model cycle is available.
 *
 * Setup:
 * 1. Update BASE_URL and RECIPIENT below.
 * 2. Run sendMosReport() once manually to grant MailApp & UrlFetchApp permissions.
 * 3. Add a Time-Driven trigger: sendMosReport -> Hour timer -> Every 6 hours.
 */

const CONFIG = {
  // Replace with your live GitHub Pages URL (no trailing slash).
  BASE_URL: "https://YOUR_USERNAME.github.io/YOUR_REPO/data",
  DASHBOARD_URL: "https://YOUR_USERNAME.github.io/YOUR_REPO/",
  // Comma-separated email recipient(s).
  RECIPIENT: "you@example.com",
  // Stations to highlight in the email summary + MAV block.
  STATIONS: ["KOQT", "KTYS", "KCSV"],
  // Set true to send even if cycle_utc matches the last emailed cycle (for testing).
  FORCE_SEND: false,
};

function sendMosReport() {
  const props = PropertiesService.getScriptProperties();
  const manifestResp = UrlFetchApp.fetch(`${CONFIG.BASE_URL}/index.json`, {
    muteHttpExceptions: true,
    headers: { "Cache-Control": "no-cache" },
  });
  if (manifestResp.getResponseCode() !== 200) {
    throw new Error(`Failed to fetch index.json: HTTP ${manifestResp.getResponseCode()}`);
  }
  const manifest = JSON.parse(manifestResp.getContentText());
  const cycleUtc = manifest.cycle_utc;

  if (!CONFIG.FORCE_SEND && props.getProperty("LAST_CYCLE_UTC") === cycleUtc) {
    Logger.log(`Cycle ${cycleUtc} already emailed; skipping duplicate.`);
    return;
  }

  const wanted = new Set(CONFIG.STATIONS.map((s) => s.toUpperCase()));
  const stationBlocks = [];
  const summaryRows = [];

  for (const st of manifest.stations || []) {
    if (!wanted.has(st.icao.toUpperCase())) continue;
    const stResp = UrlFetchApp.fetch(`${CONFIG.BASE_URL}/${st.json_file}`, { muteHttpExceptions: true });
    if (stResp.getResponseCode() !== 200) continue;
    const data = JSON.parse(stResp.getContentText());

    const obs = data.metar_latest;
    const obsTxt = obs
      ? `${obs.flt_cat || "—"} | ${obs.temp_f ?? "—"}°F / ${obs.dewp_f ?? "—"}°F | Wind ${
          obs.wspd_kt === 0 ? "CALM" : (obs.wdir ?? "—") + "°/" + (obs.wspd_kt ?? "—") + "kt"
        }`
      : "No recent METAR";

    summaryRows.push(
      `<tr>` +
        `<td style="padding:6px 10px;border-bottom:1px solid #e2e8f0;"><b>${escapeHtml(st.icao)}</b></td>` +
        `<td style="padding:6px 10px;border-bottom:1px solid #e2e8f0;">${escapeHtml(st.name)}</td>` +
        `<td style="padding:6px 10px;border-bottom:1px solid #e2e8f0;font-family:monospace;">${escapeHtml(obsTxt)}</td>` +
      `</tr>`
    );

    stationBlocks.push(
      `<pre style="background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:8px;` +
        `font-family:Consolas,Menlo,monospace;font-size:12px;line-height:1.45;overflow-x:auto;">` +
        `${escapeHtml(data.raw_text)}</pre>`
    );
  }

  const archiveStats = manifest.archive_stats
    ? `${manifest.archive_stats.rrfs_cycles} live cycles · ${manifest.archive_stats.forecast_rows} forecast rows · ${manifest.archive_stats.metar_rows} METAR obs`
    : "—";

  const subject = `${manifest.model} (${CONFIG.STATIONS.join("/")}) — ${manifest.cycle_label}`;
  const htmlBody = `
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:760px;color:#0f172a;">
      <h2 style="margin:0 0 4px;">${escapeHtml(manifest.model)} Guidance</h2>
      <p style="margin:0 0 14px;color:#475569;font-size:13px;">
        Cycle: <b>${escapeHtml(manifest.cycle_label)}</b> · Source: ${escapeHtml((manifest.rrfs_source || "").toUpperCase())}
        · <a href="${escapeHtml(CONFIG.DASHBOARD_URL)}">Open Interactive Dashboard</a>
      </p>
      <table style="border-collapse:collapse;width:100%;font-size:13px;margin-bottom:14px;">
        <thead>
          <tr style="background:#f1f5f9;text-align:left;">
            <th style="padding:6px 10px;">ICAO</th>
            <th style="padding:6px 10px;">Station</th>
            <th style="padding:6px 10px;">Latest METAR</th>
          </tr>
        </thead>
        <tbody>${summaryRows.join("")}</tbody>
      </table>
      ${stationBlocks.join("")}
      <p style="color:#64748b;font-size:11px;margin-top:12px;">
        Live archive: ${escapeHtml(archiveStats)}<br/>
        Model note: ${escapeHtml(manifest.phase_label || "")}
      </p>
    </div>
  `;

  MailApp.sendEmail({
    to: CONFIG.RECIPIENT,
    subject: subject,
    htmlBody: htmlBody,
    body: `Cycle ${manifest.cycle_label}\nDashboard: ${CONFIG.DASHBOARD_URL}\n\nOpen HTML view for formatted MAV tables.`,
  });

  props.setProperty("LAST_CYCLE_UTC", cycleUtc);
  Logger.log(`Sent MOS report email for cycle ${cycleUtc} to ${CONFIG.RECIPIENT}.`);
}

function testSendNow() {
  CONFIG.FORCE_SEND = true;
  sendMosReport();
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
