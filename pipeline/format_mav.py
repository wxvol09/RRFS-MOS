"""Exact 69-character NWS GFS MOS (MAV)-compatible text bulletin formatter.

Fixed-width line geometry (0-indexed characters, matching NCEP MDL `mdl_gfsmav.tCCz`):
  - Col 0       : leading space
  - Cols 1..3   : 3-char element label (e.g., `TMP`, `DPT`, `N/X`, `P06`)
  - Col 4       : separator space (except initial `DT` marker starts at col 4)
  - Cols 5..67  : 21 forecast columns, 3 chars each (`start = 5 + col_idx * 3`, right-aligned)
  - `T06`/`T12` : 5-char `pp/qq` pair right-aligned to the end of its column (`5 + col_idx*3 + 3`)
  - Col 68      : trailing padding so every line is exactly 69 characters wide

Troubleshooting:
  - If columns look misaligned in the dashboard, verify `valid_utc` is strictly ISO-8601
    `YYYY-MM-DDTHH:MM:SSZ` and `columns` contains the expected 21 MAV lead hours.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

LINE_WIDTH = 69


def _parse_iso_utc(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _pad_line(buf: list[str]) -> str:
    return "".join(buf).ljust(LINE_WIDTH)[:LINE_WIDTH]


def _blank_row(label: str) -> list[str]:
    buf = [" "] * LINE_WIDTH
    lbl = label.ljust(3)[:3]
    buf[1] = lbl[0]
    buf[2] = lbl[1]
    buf[3] = lbl[2]
    return buf


def _place_cell(buf: list[str], col_idx: int, value: str | None) -> None:
    """Right-align a 1-to-3-char value into forecast column `col_idx` (0..20)."""
    if value is None or value == "":
        return
    start = 5 + col_idx * 3
    text = f"{value:>3}"[-3:]
    for k, ch in enumerate(text):
        buf[start + k] = ch


def _place_tstorm(buf: list[str], col_idx: int, value: str | None) -> None:
    if not value:
        return
    # Right edge of column col_idx is 5 + col_idx*3 + 3 (matches official MDL T06/T12 alignment).
    col_end = 5 + col_idx * 3 + 3
    text = value[-5:].rjust(5)
    start = max(5, col_end - len(text))
    for k, ch in enumerate(text):
        buf[start + k] = ch


def _fmt_int(val: int | None, width_zero_pad: int = 0) -> str | None:
    if val is None:
        return None
    if width_zero_pad > 0:
        return f"{val:0{width_zero_pad}d}"
    return str(val)


def format_mav_text(station_data: dict[str, Any]) -> str:
    """Render one station forecast dict into an exact 69-col MAV bulletin."""
    icao = station_data["icao"]
    model_lbl = station_data.get("model", "RRFS DMO")
    cycle_dt = _parse_iso_utc(station_data["cycle_utc"])
    header = f" {icao:<4}   {model_lbl} GUIDANCE   {cycle_dt.strftime('%m/%d/%Y  %H00 UTC')}"
    header = header.ljust(LINE_WIDTH)[:LINE_WIDTH]

    cols = station_data["columns"]
    nx_label = station_data.get("nx_label", "N/X")

    dt_buf = _blank_row("DT")
    hr_buf = _blank_row("HR")
    nx_buf = _blank_row(nx_label)
    tmp_buf = _blank_row("TMP")
    dpt_buf = _blank_row("DPT")
    cld_buf = _blank_row("CLD")
    wdr_buf = _blank_row("WDR")
    wsp_buf = _blank_row("WSP")
    p06_buf = _blank_row("P06")
    p12_buf = _blank_row("P12")
    q06_buf = _blank_row("Q06")
    q12_buf = _blank_row("Q12")
    t06_buf = _blank_row("T06")
    t12_buf = _blank_row("T12")
    poz_buf = _blank_row("POZ")
    pos_buf = _blank_row("POS")
    typ_buf = _blank_row("TYP")
    snw_buf = _blank_row("SNW")
    cig_buf = _blank_row("CIG")
    vis_buf = _blank_row("VIS")
    obv_buf = _blank_row("OBV")

    prev_date = None
    for i, c in enumerate(cols):
        vdt = _parse_iso_utc(c["valid_utc"])
        cur_date = vdt.date()
        if cur_date != prev_date:
            # Exact MDL DT placement: '/DEC  23' at col 4 for first date, col 6 + i*3 thereafter.
            marker = f"/{vdt.strftime('%b').upper()}{vdt.day:>4}"
            start = 4 if i == 0 else (6 + i * 3)
            for k, ch in enumerate(marker):
                pos = start + k
                if pos < LINE_WIDTH:
                    dt_buf[pos] = ch
            prev_date = cur_date

        _place_cell(hr_buf, i, f"{vdt.hour:02d}")
        _place_cell(nx_buf, i, _fmt_int(c.get("nx")))
        _place_cell(tmp_buf, i, _fmt_int(c.get("tmp_f")))
        _place_cell(dpt_buf, i, _fmt_int(c.get("dpt_f")))
        _place_cell(cld_buf, i, c.get("cld"))
        _place_cell(wdr_buf, i, _fmt_int(c.get("wdr"), width_zero_pad=2))
        _place_cell(wsp_buf, i, _fmt_int(c.get("wsp_kt"), width_zero_pad=2))
        _place_cell(p06_buf, i, _fmt_int(c.get("p06")))
        _place_cell(p12_buf, i, _fmt_int(c.get("p12")))
        _place_cell(q06_buf, i, _fmt_int(c.get("q06")))
        _place_cell(q12_buf, i, _fmt_int(c.get("q12")))
        _place_tstorm(t06_buf, i, c.get("t06"))
        _place_tstorm(t12_buf, i, c.get("t12"))
        _place_cell(poz_buf, i, _fmt_int(c.get("poz")))
        _place_cell(pos_buf, i, _fmt_int(c.get("pos")))
        _place_cell(typ_buf, i, c.get("typ"))
        _place_cell(snw_buf, i, _fmt_int(c.get("snw")))
        _place_cell(cig_buf, i, _fmt_int(c.get("cig")))
        _place_cell(vis_buf, i, _fmt_int(c.get("vis")))
        _place_cell(obv_buf, i, c.get("obv"))

    lines = [
        header,
        _pad_line(dt_buf),
        _pad_line(hr_buf),
        _pad_line(nx_buf),
        _pad_line(tmp_buf),
        _pad_line(dpt_buf),
        _pad_line(cld_buf),
        _pad_line(wdr_buf),
        _pad_line(wsp_buf),
        _pad_line(p06_buf),
        _pad_line(p12_buf),
        _pad_line(q06_buf),
        _pad_line(q12_buf),
        _pad_line(t06_buf),
        _pad_line(t12_buf),
        _pad_line(poz_buf),
        _pad_line(pos_buf),
        _pad_line(typ_buf),
        _pad_line(snw_buf),
        _pad_line(cig_buf),
        _pad_line(vis_buf),
        _pad_line(obv_buf),
    ]
    return "\n".join(lines)
