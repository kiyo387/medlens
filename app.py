"""Medicine Strip Simplifier — polished, single-page senior-first Streamlit app."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
import re
import sys
from typing import Any

# pyrefly: ignore[missing-import]
import cv2
import numpy as np
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocr_engine import OCRLine, extract_ocr_lines_auto_rotate
from src.preprocess import PreprocessResult, crop_bbox, draw_ocr_overlay, edit_image_bytes, preprocess_image
from src.rule_parser import ParsedMedicine, build_daily_schedule, load_abbreviations, parse_ocr_lines
from src.strip_detector import StripDetection, detect_real_strip, search_medicine_suggestions
from src.tts_engine import SUPPORTED_LANGUAGES, build_full_schedule_script, split_tts_segments, synthesize_speech_mp3

_SLOT_PILL_STYLES = {
    "Morning": ("#FDF1E6", "#A4490B"),
    "Afternoon": ("#E8F4F2", "#0D5E56"),
    "Night": ("#EAF1F4", "#1A4D5C"),
    "Bedtime": ("#ECEEF0", "#2A3036"),
}

st.set_page_config(
    page_title="MedLens",
    page_icon="💊",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

          :root {
            --bg: #F6F4EE;
            --bg-stage: #F1EFE8;
            --card: #FFFFFF;
            --ink: #161A18;
            --muted: #4D5450;
            --teal: #0F6E65;
            --teal-hover: #0B5951;
            --teal-bg: #E9F3F1;
            --amber: #B4510C;
            --amber-bg: #FDF2EA;
            --amber-line: rgba(180, 81, 12, 0.25);
            --crimson: #B42318;
            --crimson-bg: #FEF2F1;
            --crimson-line: rgba(180, 35, 24, 0.25);
            --line: rgba(22, 26, 24, 0.09);
            --line-strong: rgba(22, 26, 24, 0.16);
            --shadow-card: 0 1px 2px rgba(22, 26, 24, 0.04), 0 10px 26px -10px rgba(22, 26, 24, 0.09);
            --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
            --radius-lg: 16px;
            --radius-md: 10px;
          }

          html, body, [data-testid="stAppViewContainer"] {
            background: var(--bg);
            color: var(--ink);
            font-family: 'Atkinson Hyperlegible', 'Segoe UI', system-ui, sans-serif;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
          }
          [data-testid="stHeader"] { background: transparent; }
          [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
          .block-container {
            max-width: 900px;
            padding-top: 1.15rem;
            padding-bottom: 3rem;
          }

          /* Top brand rule + masthead */
          .rx-topbar {
            height: 3px;
            width: 100%;
            background: linear-gradient(90deg, var(--teal) 0%, var(--teal) 24%, var(--line) 24%, var(--line) 100%);
            border-radius: 999px;
            margin-bottom: 1.15rem;
          }
          .rx-title {
            font-family: 'Plus Jakarta Sans', 'Atkinson Hyperlegible', system-ui, sans-serif;
            font-size: clamp(1.75rem, 3.2vw, 2.15rem);
            font-weight: 800;
            letter-spacing: -0.025em;
            line-height: 1.12;
            margin: 0;
            color: var(--ink);
            text-wrap: balance;
          }
          .rx-sub {
            font-size: 0.98rem;
            line-height: 1.45;
            color: var(--muted);
            margin: 0.35rem 0 0 0;
            text-wrap: pretty;
            max-width: 52ch;
          }

          /* Controls: tactile, explicit transitions (no transition: all) */
          .stButton > button, .stDownloadButton > button, [data-testid="stPopover"] > button {
            min-height: 46px;
            border-radius: var(--radius-md);
            font-family: 'Atkinson Hyperlegible', system-ui, sans-serif;
            font-weight: 700;
            font-size: 0.96rem;
            transition-property: transform, background-color, border-color, box-shadow, color;
            transition-duration: 150ms;
            transition-timing-function: var(--ease-out);
          }
          .stButton > button:active, .stDownloadButton > button:active, [data-testid="stPopover"] > button:active {
            transform: scale(0.975);
          }
          .stButton > button[kind="primary"] {
            background-color: var(--teal);
            border: 1px solid var(--teal);
            color: #FFFFFF;
            box-shadow: 0 1px 2px rgba(15, 110, 101, 0.22);
          }
          .stButton > button[kind="primary"]:hover {
            background-color: var(--teal-hover);
            border-color: var(--teal-hover);
          }
          .stDownloadButton > button, .stButton > button[kind="secondary"], [data-testid="stPopover"] > button {
            background: var(--card);
            border: 1px solid var(--line-strong);
            color: var(--ink);
          }
          .stDownloadButton > button:hover, .stButton > button[kind="secondary"]:hover, [data-testid="stPopover"] > button:hover {
            border-color: var(--teal);
            color: var(--teal);
            background: var(--teal-bg);
          }

          /* Compact file uploader */
          [data-testid="stFileUploaderDropzone"] {
            background: var(--card);
            border: 1.5px dashed var(--line-strong);
            border-radius: var(--radius-md);
            padding: 0.65rem 0.9rem;
            transition-property: border-color, background-color;
            transition-duration: 160ms;
            transition-timing-function: var(--ease-out);
          }
          [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--teal);
            background: var(--teal-bg);
          }

          /* Segmented language switcher */
          [data-testid="stButtonGroup"] {
            justify-content: flex-end;
          }
          [data-testid="stButtonGroup"] button {
            border-radius: 999px !important;
            font-weight: 700 !important;
            font-size: 0.9rem !important;
            min-height: 38px !important;
            padding: 0 0.9rem !important;
            transition-property: transform, background-color, border-color, color;
            transition-duration: 150ms;
            transition-timing-function: var(--ease-out);
          }
          [data-testid="stButtonGroup"] button:active {
            transform: scale(0.96);
          }

          /* Entrance animation (subtle, respectful of reduced motion) */
          @keyframes rxFadeUp {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
          }
          .rx-anim {
            animation: rxFadeUp 220ms var(--ease-out) both;
          }
          @media (prefers-reduced-motion: reduce) {
            .rx-anim { animation: none; }
            .stButton > button, .stDownloadButton > button { transition: none; }
          }

          /* Unified Real-Strip Identification Card */
          .rx-strip-shell {
            display: grid;
            grid-template-columns: 230px 1fr;
            gap: 1.35rem;
            align-items: center;
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: var(--radius-lg);
            padding: 1rem;
            box-shadow: var(--shadow-card);
            margin: 0.7rem 0 0.85rem 0;
          }
          .rx-strip-media {
            background: var(--bg-stage);
            border-radius: var(--radius-md);
            padding: 0.55rem;
            display: flex;
            align-items: center;
            justify-content: center;
            outline: 1px solid rgba(0, 0, 0, 0.06);
            outline-offset: -1px;
          }
          .rx-strip-media img {
            width: 100%;
            max-height: 155px;
            object-fit: contain;
            border-radius: 6px;
            outline: 1px solid rgba(0, 0, 0, 0.08);
            outline-offset: -1px;
          }
          .rx-strip-body {
            padding-right: 0.5rem;
          }
          .rx-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            color: var(--teal);
            background: var(--teal-bg);
            margin-bottom: 0.55rem;
          }
          .rx-pill.warn { color: var(--amber); background: var(--amber-bg); }
          .rx-pill.cat { color: var(--muted); background: var(--bg-stage); margin-left: 0.4rem; }
          .rx-strip-name {
            font-family: 'Plus Jakarta Sans', 'Atkinson Hyperlegible', system-ui, sans-serif;
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.18;
            margin: 0;
            color: var(--ink);
            text-wrap: balance;
          }
          .rx-strip-salt {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--teal);
            margin: 0.28rem 0 0 0;
          }
          .rx-strip-use {
            font-size: 0.94rem;
            line-height: 1.45;
            color: var(--ink);
            margin: 0.4rem 0 0 0;
            text-wrap: pretty;
          }
          .rx-strip-meta {
            font-size: 0.85rem;
            line-height: 1.42;
            color: var(--muted);
            margin: 0.35rem 0 0 0;
          }
          .rx-strip-hint {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--amber);
            margin: 0.3rem 0 0 0;
          }

          /* Primary Schedule Card */
          .rx-card {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: var(--radius-lg);
            padding: 1.45rem 1.65rem;
            box-shadow: var(--shadow-card);
            margin: 0.95rem 0 1rem 0;
          }
          .rx-card-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1.5px solid var(--line-strong);
            padding-bottom: 0.75rem;
            margin-bottom: 0.2rem;
          }
          .rx-card-head h2 {
            font-family: 'Plus Jakarta Sans', 'Atkinson Hyperlegible', system-ui, sans-serif;
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.015em;
            margin: 0;
            color: var(--ink);
          }
          .rx-count {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--teal);
            background: var(--teal-bg);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
          }
          .rx-row {
            display: grid;
            grid-template-columns: 185px 1fr;
            gap: 1.15rem;
            padding: 1.1rem 0;
            border-bottom: 1px solid var(--line);
            align-items: center;
          }
          .rx-row:last-child { border-bottom: none; padding-bottom: 0.25rem; }
          .rx-slot-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.48rem;
            font-weight: 700;
            font-size: 1rem;
            padding: 0.34rem 0.78rem;
            border-radius: 999px;
            line-height: 1.2;
          }
          .rx-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            flex-shrink: 0;
          }
          .rx-time {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
            color: var(--muted);
            margin-top: 0.32rem;
            margin-left: 0.35rem;
          }
          .rx-drug {
            font-size: 1.48rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            line-height: 1.25;
            margin: 0;
            color: var(--ink);
          }
          .rx-meal {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--teal);
            margin: 0.25rem 0 0 0;
          }
          .rx-meal.ac { color: var(--amber); }

          .rx-empty {
            background: var(--bg-stage);
            border: 1.5px dashed var(--line-strong);
            border-radius: var(--radius-md);
            padding: 1.25rem 1.35rem;
            margin: 0.9rem 0 0.2rem 0;
            color: var(--muted);
            font-size: 0.98rem;
            line-height: 1.45;
          }
          .rx-empty strong { color: var(--ink); }

          /* SOS Caution Card */
          .rx-sos {
            background: var(--amber-bg);
            border: 1px solid var(--amber-line);
            border-left: 5px solid var(--amber);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 0 0 1rem 0;
          }
          .rx-sos-h {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: var(--amber);
            margin-bottom: 0.35rem;
          }

          /* Safety Verification Cards */
          .rx-flag {
            border-radius: 12px;
            padding: 0.75rem 1rem;
            margin: 0.55rem 0 0.35rem 0;
            font-size: 0.96rem;
            font-variant-numeric: tabular-nums;
          }
          .rx-flag.review {
            background: var(--amber-bg);
            border: 1px solid var(--amber-line);
            border-left: 5px solid var(--amber);
          }
          .rx-flag.blocked {
            background: var(--crimson-bg);
            border: 1px solid var(--crimson-line);
            border-left: 5px solid var(--crimson);
          }

          /* Spoken transcript caption */
          .rx-transcript {
            background: var(--teal-bg);
            color: #0B4F48;
            border-radius: var(--radius-md);
            padding: 0.75rem 1rem;
            font-size: 0.95rem;
            line-height: 1.48;
            margin-top: 0.4rem;
          }

          /* Quiet expander framing */
          [data-testid="stExpander"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.72);
            margin-top: 0.6rem;
          }
          [data-testid="stExpander"] summary {
            font-weight: 700;
            color: var(--muted);
            font-size: 0.92rem;
          }

          @media (max-width: 680px) {
            .rx-strip-shell { grid-template-columns: 1fr; gap: 0.9rem; }
            .rx-row { grid-template-columns: 1fr; gap: 0.5rem; align-items: start; }
            .rx-time { margin-left: 0.2rem; }
            [data-testid="stButtonGroup"] { justify-content: flex-start; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _img_to_data_uri(img_rgb: np.ndarray, max_side: int = 560) -> str:
    pil = Image.fromarray(img_rgb).convert("RGB")
    pil.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@st.cache_data(show_spinner=False)
def _scan_image(image_bytes: bytes) -> tuple[PreprocessResult, list[OCRLine], int, list[ParsedMedicine], StripDetection | None]:
    prep = preprocess_image(image_bytes)
    lines, _, angle = extract_ocr_lines_auto_rotate(prep, engine="auto")
    parsed = parse_ocr_lines(lines)
    has_dosing_codes = sum(1 for m in parsed if m.frequency_code and m.match_score >= 70.0) >= 1
    strip_det = None if has_dosing_codes else detect_real_strip(prep.original_rgb, lines)
    return prep, lines, angle, parsed, strip_det


def _set_state(
    key: str,
    prep: PreprocessResult | None,
    lines: list[OCRLine],
    meds: list[ParsedMedicine],
    strip_det: StripDetection | None = None,
    angle: int = 0,
) -> None:
    st.session_state["source_key"] = key
    st.session_state["prep"] = prep
    st.session_state["ocr_lines"] = lines
    st.session_state["ocr_angle"] = angle
    st.session_state["medicines"] = meds
    st.session_state["strip_det"] = strip_det
    st.session_state["audio_bytes"] = None
    st.session_state["audio_error"] = None
    st.session_state["audio_lang"] = None


def _aligned_rgb(prep: PreprocessResult, angle: int):
    if angle == 90:
        return cv2.rotate(prep.resized_rgb, cv2.ROTATE_90_CLOCKWISE)
    if angle == 270:
        return cv2.rotate(prep.resized_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(prep.resized_rgb, cv2.ROTATE_180)
    return prep.resized_rgb


def _scan_and_store(scan_key: str, raw_bytes: bytes, spinner_text: str) -> bool:
    with st.spinner(spinner_text):
        try:
            prep, lines, angle, parsed, strip_det = _scan_image(raw_bytes)
        except ValueError as exc:
            st.error(str(exc))
            return False
        prev_confirmed = [
            m for m in st.session_state.get("medicines", []) if m.user_confirmed and m.category == "Real Strip"
        ]
        _set_state(scan_key, prep, lines, prev_confirmed if strip_det else parsed, strip_det, angle=angle)
    return True


def _run_scan_if_new(base_key: str, raw_bytes: bytes, spinner_text: str) -> None:
    if st.session_state.get("raw_source_key") != base_key:
        st.session_state["raw_source_key"] = base_key
        st.session_state["raw_image_bytes"] = raw_bytes
        st.session_state["ed_ver"] = st.session_state.get("ed_ver", 0) + 1
        _scan_and_store(base_key, raw_bytes, spinner_text)


def _render_image_editor() -> None:
    raw_bytes: bytes | None = st.session_state.get("raw_image_bytes")
    raw_key = str(st.session_state.get("raw_source_key") or "")
    if not raw_bytes or not raw_key:
        return

    with st.expander("Edit photo (rotate, crop, brightness)", expanded=False):
        ek = f"{raw_key}_{st.session_state.get('ed_ver', 0)}"
        c_prev, c_ctrl = st.columns([1.15, 1.0], gap="medium")
        with c_ctrl:
            rot_pick = st.segmented_control(
                "Rotate",
                options=[0, 90, 180, 270],
                format_func=lambda d: f"{d}°",
                default=0,
                key=f"ed_rot_{ek}",
            )
            rot = rot_pick if rot_pick is not None else 0
            cx = st.slider("Crop left / right (%)", 0, 100, (0, 100), key=f"ed_cx_{ek}")
            cy = st.slider("Crop top / bottom (%)", 0, 100, (0, 100), key=f"ed_cy_{ek}")
            b1, b2 = st.columns(2)
            br = float(b1.slider("Brightness", 0.5, 1.8, 1.0, 0.05, key=f"ed_br_{ek}"))
            ct = float(b2.slider("Contrast", 0.5, 1.8, 1.0, 0.05, key=f"ed_ct_{ek}"))

        unchanged = rot == 0 and cx == (0, 100) and cy == (0, 100) and abs(br - 1.0) <= 1e-3 and abs(ct - 1.0) <= 1e-3
        try:
            edited_bytes = (
                raw_bytes
                if unchanged
                else edit_image_bytes(raw_bytes, rotate_deg=rot, crop_x=cx, crop_y=cy, brightness=br, contrast=ct)
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        with c_prev:
            st.image(edited_bytes, caption="Edited preview", width="stretch")

        with c_ctrl:
            btn1, btn2 = st.columns([1.4, 0.8])
            if btn1.button("Apply & Re-scan", type="primary", key=f"ed_apply_{ek}", width="stretch"):
                if _scan_and_store(f"{raw_key}::edit::{hash(edited_bytes)}", edited_bytes, "Re-scanning edited photo..."):
                    st.toast("Re-scanned edited photo")
                    st.rerun()
            if btn2.button("Reset", key=f"ed_reset_{ek}", width="stretch"):
                st.session_state["ed_ver"] = st.session_state.get("ed_ver", 0) + 1
                _scan_and_store(raw_key, raw_bytes, "Restoring original photo...")
                st.rerun()


def _printable_html(schedule: dict[str, Any], lang: str) -> str:
    rows = []
    for slot in ["Morning", "Afternoon", "Night", "Bedtime", "SOS"]:
        entries = schedule["slots"].get(slot, [])
        if not entries:
            continue
        meta = schedule["slot_meta"][slot]
        items = "<br>".join(
            f"<strong>{html.escape(e['drug_name'])} {html.escape(e['strength'])}</strong> — "
            f"{html.escape(e['dose_count'])} · {html.escape(e[f'meal_text_{lang}'])}"
            for e in entries
        )
        bg = "#FDF2EA" if slot == "SOS" else "#FFFFFF"
        rows.append(
            f"<tr style='background:{bg};'>"
            f"<td style='padding:14px;font-size:20px;font-weight:700;border-bottom:1px solid #CCC;width:190px;vertical-align:top;'>"
            f"{html.escape(meta[f'label_{lang}'])}<div style='font-size:14px;color:#555;font-weight:400;'>{html.escape(meta['time'])}</div></td>"
            f"<td style='padding:14px;font-size:22px;line-height:1.45;border-bottom:1px solid #CCC;'>{items}</td></tr>"
        )
    return (
        f"<!DOCTYPE html><html lang='{lang}'><head><meta charset='utf-8'><title>MedLens — My Daily Medicines</title>"
        "<style>body{font-family:Arial,sans-serif;max-width:780px;margin:24px auto;padding:16px;color:#161A18;}"
        "h1{border-bottom:3px solid #0F6E65;padding-bottom:8px;}table{width:100%;border-collapse:collapse;}"
        "@media print{.no-print{display:none;}}</style></head><body>"
        "<button class='no-print' onclick='window.print()' style='padding:8px 16px;font-size:15px;margin-bottom:12px;'>Print</button>"
        "<h1>My Daily Medicines</h1>"
        "<p style='color:#4D5450;font-size:13px;'>Assistive formatting only. Always verify with your doctor or pharmacist.</p>"
        f"<table>{''.join(rows)}</table></body></html>"
    )


def _browser_speech_fallback(text: str, lang: str) -> None:
    import streamlit.components.v1 as components

    tag_map = {"en": "en-IN", "hi": "hi-IN", "mr": "mr-IN"}
    segs = [[seg, tag_map.get(seg_lang, "en-IN")] for seg, seg_lang in split_tts_segments(text, lang)]
    segs_attr = html.escape(json.dumps(segs), quote=True)
    components.html(
        f"""<button onclick="const segs={segs_attr};speechSynthesis.cancel();
        segs.forEach(([t,l])=>{{const u=new SpeechSynthesisUtterance(t);u.lang=l;u.rate=1.0;speechSynthesis.speak(u);}});"
        style="background:#fff;color:#0F6E65;border:1.5px solid #0F6E65;border-radius:10px;padding:8px 16px;font-weight:700;cursor:pointer;">
        Read aloud in browser</button>""",
        height=46,
    )


def _apply_suggestion(name_key: str, strength_key: str | None, name_val: str, strength_val: str) -> None:
    st.session_state[name_key] = name_val
    if strength_key and strength_val:
        st.session_state[strength_key] = strength_val


def _render_typeahead(query: str, name_key: str, strength_key: str | None, limit: int = 5) -> None:
    q = (query or "").strip()
    if len(q) < 2:
        return
    hits = search_medicine_suggestions(q, limit=limit)
    if not hits or any(h["name"].lower() == q.lower() for h in hits):
        return
    st.caption("Suggestions:")
    for i, h in enumerate(hits):
        label = f"{h['name']}  ·  {h['salt']}" if h["salt"] else h["name"]
        st.button(
            label,
            key=f"sug_{name_key}_{i}_{h['name']}",
            on_click=_apply_suggestion,
            args=(name_key, strength_key, h["name"], h["strength"]),
            width="stretch",
        )


def _render_strip_card(det: StripDetection, prep: PreprocessResult | None) -> None:
    media_html = (
        f'<div class="rx-strip-media"><img src="{_img_to_data_uri(prep.original_rgb)}" alt="Scanned medicine strip"></div>'
        if prep is not None
        else '<div class="rx-strip-media"></div>'
    )

    if not det.recognized:
        st.markdown(
            f'<div class="rx-strip-shell rx-anim">'
            f"{media_html}"
            f'<div class="rx-strip-body">'
            f'<span class="rx-pill warn">Accuracy below 70% — not guessed</span>'
            f'<p class="rx-strip-name">Could not recognize this medicine clearly</p>'
            f'<p class="rx-strip-use">To prevent dosing mistakes, we hide uncertain matches below 70% accuracy.</p>'
            f'<ul class="rx-strip-meta" style="margin:0.45rem 0 0 1.1rem;padding:0;">'
            f'<li><strong>Retake in better light:</strong> Lay the strip flat without flash glare and move closer to the printed name and mg strength.</li>'
            f'<li><strong>Scan the doctor\'s prescription instead:</strong> Printed paper prescriptions are much easier to read than reflective foil.</li>'
            f'<li><strong>Type the medicine manually below</strong> (or use <strong>Paste text</strong> at the top).</li>'
            f'<li><strong>Confirm with a pharmacist or caregiver</strong> if the foil print is faded or torn.</li>'
            f'</ul></div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Add this medicine manually instead", expanded=False):
            abbr = load_abbreviations()
            m1, m2 = st.columns([1.5, 1.0])
            final_name = (
                m1.text_input(
                    "Medicine name",
                    type="search",
                    live="200ms",
                    placeholder="Start typing, e.g. Calpol 650, Telma 40...",
                    key="man_drug_input",
                )
                or ""
            ).strip()
            custom_drug = (m2.text_input("Strength (optional)", placeholder="e.g. 500 mg", key="man_strength") or "").strip()
            _render_typeahead(final_name, "man_drug_input", "man_strength", limit=5)
            w1, w2, w3 = st.columns([1.3, 1.0, 1.1])
            when_opts = ["Morning", "Afternoon", "Night", "Bedtime", "Twice daily (Morning & Night)", "Only when needed (SOS)"]
            man_when = w1.selectbox("When do you take it?", options=when_opts, key="man_when")
            man_meal = w2.selectbox("Meal timing", options=["After meals", "Before meals"], key="man_meal")
            if w3.button("Add to Schedule", type="primary", disabled=(not final_name), key="man_add_btn", width="stretch"):
                when_map = {
                    "Morning": ("OD", ["Morning"]),
                    "Afternoon": ("0-1-0", ["Afternoon"]),
                    "Night": ("0-0-1", ["Night"]),
                    "Bedtime": ("HS", ["Bedtime"]),
                    "Twice daily (Morning & Night)": ("BD", ["Morning", "Night"]),
                    "Only when needed (SOS)": ("SOS", ["SOS"]),
                }
                f_code, slots = when_map[man_when]
                meal_code = "AC" if "Before" in man_meal else "PC"
                existing = [m for m in st.session_state.get("medicines", []) if m.user_confirmed]
                existing.append(
                    ParsedMedicine(
                        id=f"manual-{len(existing) + 1}",
                        raw_line=final_name,
                        drug_name=final_name,
                        raw_drug_candidate=final_name,
                        category="Manual Entry",
                        strength=custom_drug.strip(),
                        dosage_form="tablet",
                        dose_count="1 tablet",
                        frequency_code=f_code,
                        frequency_label=man_when,
                        meal_code=meal_code,
                        meal_label=abbr["meals"][meal_code]["label"],
                        slots=slots,
                        ocr_confidence=0.0,
                        match_score=100.0,
                        overall_confidence=100.0,
                        gate_status="verified",
                        user_confirmed=True,
                    )
                )
                st.session_state["medicines"] = existing
                st.session_state["audio_bytes"] = None
                st.session_state["audio_error"] = None
                st.toast(f"Added {final_name} to {man_when}")
                st.rerun()
        return

    badge_cls = "rx-pill warn" if det.needs_confirm else "rx-pill"
    badge = f"Accuracy: {det.confidence:.0f}%"
    cat_parts = [det.category, det.dosage_form]
    if det.manufacturer:
        short_mfg = re.sub(r"\s+(?:Pharmaceuticals?|Healthcare|Ltd|Pvt|Limited|India)\b.*$", "", det.manufacturer, flags=re.I).strip()
        if short_mfg:
            cat_parts.append(short_mfg)
    cat_chip = f'<span class="rx-pill cat">{html.escape(" · ".join(cat_parts))}</span>'
    uses_text = " · ".join(det.uses_list) if det.uses_list else det.uses
    se_html = (
        f'<p class="rx-strip-meta"><strong>Watch for:</strong> {html.escape(" · ".join(det.side_effects[:6]))}</p>'
        if det.side_effects
        else ""
    )
    hint_map = {
        "AC": "Usually taken before meals — follow your doctor's advice.",
        "PC": "Usually taken after meals — follow your doctor's advice.",
        "HS": "Usually taken at bedtime — follow your doctor's advice.",
    }
    hint_txt = hint_map.get(det.typical_meal_hint, "")
    hint_html = f'<p class="rx-strip-hint">{html.escape(hint_txt)}</p>' if hint_txt else ""
    st.markdown(
        f'<div class="rx-strip-shell rx-anim">'
        f"{media_html}"
        f'<div class="rx-strip-body">'
        f'<div><span class="{badge_cls}">{html.escape(badge)}</span>{cat_chip}</div>'
        f'<p class="rx-strip-name">{html.escape(det.brand_name)}</p>'
        f'<p class="rx-strip-salt">{html.escape(det.active_salt or "Verify active ingredient on strip")}</p>'
        f'<p class="rx-strip-use"><strong>Used for:</strong> {html.escape(uses_text)}</p>'
        f"{se_html}{hint_html}"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # One-tap close matches when an ambiguous scan has multiple strong candidates
    if det.needs_confirm and len(det.top_candidates) >= 2:
        alts = [c for c in det.top_candidates if c["brand_name"] != det.brand_name][:2]
        if alts:
            acols = st.columns([1.2] + [1.2] * len(alts), vertical_alignment="center")
            acols[0].caption("Not this one? Switch to:")
            for i, alt in enumerate(alts, start=1):
                if acols[i].button(alt["brand_name"], key=f"alt_{i}_{alt['brand_family']}", width="stretch"):
                    st.session_state["strip_det"] = StripDetection(
                        brand_name=alt["brand_name"],
                        brand_family=alt["brand_family"],
                        active_salt=alt["active_salt"],
                        strength=alt["strength"],
                        uses=alt["uses"],
                        uses_list=alt["uses_list"],
                        side_effects=alt["side_effects"],
                        manufacturer=alt.get("manufacturer", ""),
                        top_candidates=det.top_candidates,
                        confidence=alt["score"],
                        source="Selected match",
                        ocr_summary=det.ocr_summary,
                        ocr_score=alt["score"],
                        visual_top3=det.visual_top3,
                        needs_confirm=False,
                        category=det.category,
                        dosage_form="Capsule" if "capsule" in alt["brand_name"].lower() else "Tablet",
                        typical_meal_hint=det.typical_meal_hint,
                    )
                    st.rerun()

    abbr = load_abbreviations()
    q1, q2, q3 = st.columns([1.35, 1.0, 1.25], vertical_alignment="bottom")
    when_opts = ["Morning", "Afternoon", "Night", "Bedtime", "Twice daily (Morning & Night)", "Only when needed (SOS)"]
    default_when_idx = 3 if det.typical_meal_hint == "HS" else 0
    when = q1.selectbox(
        "When do you take it?",
        options=when_opts,
        index=default_when_idx,
        key=f"strip_when_{det.brand_family}",
    )
    default_meal_idx = 1 if det.typical_meal_hint == "AC" else 0
    meal = q2.selectbox(
        "Meal timing",
        options=["After meals", "Before meals"],
        index=default_meal_idx,
        key=f"strip_meal_{det.brand_family}",
    )
    if q3.button("Add to My Daily Schedule", type="primary", width="stretch"):
        when_map = {
            "Morning": ("OD", ["Morning"]),
            "Afternoon": ("0-1-0", ["Afternoon"]),
            "Night": ("0-0-1", ["Night"]),
            "Bedtime": ("HS", ["Bedtime"]),
            "Twice daily (Morning & Night)": ("BD", ["Morning", "Night"]),
            "Only when needed (SOS)": ("SOS", ["SOS"]),
        }
        f_code, slots = when_map[when]
        meal_code = "AC" if "Before" in meal else "PC"
        display_name = det.brand_name.replace(" Tablet", "").replace(" Capsule", "").strip()
        strength_num = det.strength.split()[0] if det.strength else ""
        shown_strength = "" if (strength_num and strength_num in display_name.split()) else det.strength
        form_low = det.dosage_form.lower()
        new_med = ParsedMedicine(
            id=f"strip-{len(st.session_state.get('medicines', [])) + 1}",
            raw_line=det.ocr_summary or det.brand_name,
            drug_name=display_name,
            raw_drug_candidate=det.brand_family,
            category="Real Strip",
            strength=shown_strength,
            dosage_form=form_low,
            dose_count=f"1 {form_low}",
            frequency_code=f_code,
            frequency_label=when,
            meal_code=meal_code,
            meal_label=abbr["meals"][meal_code]["label"],
            slots=slots,
            ocr_confidence=det.ocr_score,
            match_score=det.confidence,
            overall_confidence=det.confidence,
            gate_status="verified",
            user_confirmed=True,
        )
        existing = [m for m in st.session_state.get("medicines", []) if m.user_confirmed]
        dup = any(
            m.drug_name == new_med.drug_name and m.slots == new_med.slots and m.meal_code == new_med.meal_code
            for m in existing
        )
        if dup:
            st.info(f"**{det.brand_name}** is already in **{when}** ({meal}).")
        else:
            existing.append(new_med)
            st.session_state["medicines"] = existing
            st.session_state["audio_bytes"] = None
            st.session_state["audio_error"] = None
            st.toast(f"Added {det.brand_name} to {when}")


def _render_safety_check(medicines: list[ParsedMedicine], prep: PreprocessResult | None) -> None:
    flagged = [m for m in medicines if m.gate_status in {"review", "blocked"} and not m.user_confirmed]
    if not flagged:
        return

    complete_reviews = [
        m for m in flagged if m.gate_status == "review" and m.drug_name and m.strength and m.frequency_code
    ]
    h1, h2 = st.columns([2, 1], vertical_alignment="center")
    h1.markdown(f"**Check {len(flagged)} item(s) before adding to your schedule**")
    if len(complete_reviews) >= 2:
        if h2.button(f"Confirm all ({len(complete_reviews)})", type="primary", width="stretch"):
            for m in complete_reviews:
                m.user_confirmed = True
            st.rerun()

    abbr = load_abbreviations()
    freq_opts = ["OD", "BD", "TDS", "QID", "HS", "SOS"]
    meal_opts = {"AC": "Before meals", "PC": "After meals", "": "Not specified"}
    ocr_angle = st.session_state.get("ocr_angle", 0)

    for med in flagged:
        cls = "blocked" if med.gate_status == "blocked" else "review"
        label = "Needs check" if cls == "blocked" else "Confirm"
        summary = " · ".join(x for x in [med.drug_name, med.strength, med.frequency_code, med.meal_code] if x)
        st.markdown(
            f'<div class="rx-flag {cls} rx-anim"><strong>{label} ({med.overall_confidence:.0f}%):</strong> '
            f'{html.escape(summary or med.raw_line)}</div>',
            unsafe_allow_html=True,
        )
        c_img, c_btn1, c_btn2 = st.columns([2.4, 0.85, 0.65], vertical_alignment="center")
        with c_img:
            if prep is not None and med.bbox is not None:
                crop = crop_bbox(_aligned_rgb(prep, ocr_angle), med.bbox, pad=12)
                if crop is not None:
                    st.image(crop, width="stretch")
            else:
                st.caption(med.raw_line)
        if c_btn1.button(
            "Confirm",
            key=f"ok_{med.id}",
            type="primary" if cls == "review" else "secondary",
            disabled=(not med.frequency_code),
            width="stretch",
        ):
            med.user_confirmed = True
            st.rerun()
        if c_btn2.button("Skip", key=f"skip_{med.id}", width="stretch"):
            st.session_state["medicines"] = [m for m in st.session_state["medicines"] if m.id != med.id]
            st.rerun()

        with st.expander("Edit details", expanded=(cls == "blocked" or not med.frequency_code)):
            e1, e2, e3, e4 = st.columns([1.4, 0.9, 0.8, 1.0])
            new_drug = (
                e1.text_input(
                    "Medicine name",
                    value=med.drug_name,
                    type="search",
                    live="200ms",
                    placeholder="Start typing medicine...",
                    key=f"d_{med.id}",
                )
                or ""
            ).strip()
            new_str = e2.text_input("Dose", value=med.strength, placeholder="500 mg", key=f"s_{med.id}")
            f_idx = freq_opts.index(med.frequency_code) if med.frequency_code in freq_opts else 0
            new_freq = e3.selectbox("Times", freq_opts, index=f_idx, key=f"f_{med.id}")
            m_keys = list(meal_opts.keys())
            m_idx = m_keys.index(med.meal_code) if med.meal_code in m_keys else 2
            new_meal = e4.selectbox("Meal", m_keys, format_func=lambda k: meal_opts[k], index=m_idx, key=f"m_{med.id}")
            _render_typeahead(new_drug, f"d_{med.id}", f"s_{med.id}", limit=4)
            if st.button("Save & Confirm", key=f"save_{med.id}", disabled=(not new_drug)):
                med.drug_name = new_drug
                med.strength = new_str.strip()
                med.frequency_code = new_freq
                med.frequency_label = abbr["frequencies"][new_freq]["label"]
                med.slots = list(abbr["frequencies"][new_freq]["slots"])
                med.meal_code = new_meal
                med.meal_label = meal_opts[new_meal]
                med.user_confirmed = True
                st.rerun()


def main() -> None:
    _inject_styles()
    if "medicines" not in st.session_state:
        st.session_state["medicines"] = []

    st.markdown('<div class="rx-topbar"></div>', unsafe_allow_html=True)

    # Header + clean segmented language switcher
    hc1, hc2 = st.columns([1.55, 1.0], vertical_alignment="center")
    with hc1:
        st.markdown(
            '<h1 class="rx-title">MedLens</h1>'
            '<p class="rx-sub">Scan a medicine strip or prescription for a large-print daily schedule and spoken guide.</p>',
            unsafe_allow_html=True,
        )
    with hc2:
        picked = st.segmented_control(
            "Language",
            options=list(SUPPORTED_LANGUAGES.keys()),
            format_func=lambda k: SUPPORTED_LANGUAGES[k],
            default="en",
            label_visibility="collapsed",
        )
        lang = picked if picked in SUPPORTED_LANGUAGES else "en"

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Clean upload row + Take photo camera toggle + Paste text popover
    if "show_camera" not in st.session_state:
        st.session_state["show_camera"] = False

    up_col, cam_col, pop_col = st.columns([2.5, 0.85, 0.85], gap="small", vertical_alignment="bottom")
    with up_col:
        uploaded = st.file_uploader(
            "Upload strip or prescription photo",
            type=["png", "jpg", "jpeg", "webp"],
        )
    cam_label = "Hide camera" if st.session_state["show_camera"] else "Take photo"
    if cam_col.button(cam_label, width="stretch"):
        st.session_state["show_camera"] = not st.session_state["show_camera"]
        st.rerun()
    with pop_col.popover("Paste text", width="stretch"):
        txt = st.text_area(
            "Prescription text",
            value="Tab. Telmisartan 40mg OD AC | Tab. Metformin 500mg BD PC\nTab. Atorvastatin 10mg HS | Tab. Domperidone 10mg SOS",
            height=110,
            label_visibility="collapsed",
        )
        if st.button("Simplify Text", type="primary", width="stretch"):
            lines = [OCRLine(text=ln.strip(), confidence=98.0, bbox=(0, 0, 0, 0)) for ln in txt.splitlines() if ln.strip()]
            st.session_state["raw_source_key"] = None
            st.session_state["raw_image_bytes"] = None
            _set_state(f"text::{hash(txt)}", None, lines, parse_ocr_lines(lines), None)
            st.rerun()

    cam_photo = None
    if st.session_state["show_camera"]:
        cam_photo = st.camera_input("Point camera at the medicine strip or prescription")
        st.caption("Tip: On a phone over local Wi-Fi (HTTP), you can also tap Upload → Take Photo.")

    if cam_photo is not None:
        raw = cam_photo.getvalue()
        _run_scan_if_new(f"cam::{len(raw)}::{hash(raw)}", raw, "Scanning camera photo...")
    elif uploaded is not None:
        raw = uploaded.getvalue()
        _run_scan_if_new(f"upload::{uploaded.name}::{len(raw)}", raw, "Scanning medicine photo...")
    elif str(st.session_state.get("raw_source_key", "")).startswith(("upload::", "cam::")):
        st.session_state["raw_source_key"] = None
        st.session_state["raw_image_bytes"] = None
        st.session_state["source_key"] = None
        st.session_state["prep"] = None
        st.session_state["ocr_lines"] = []
        st.session_state["strip_det"] = None

    _render_image_editor()

    medicines: list[ParsedMedicine] = st.session_state.get("medicines", [])
    prep: PreprocessResult | None = st.session_state.get("prep")
    strip_det: StripDetection | None = st.session_state.get("strip_det")

    if strip_det is not None:
        _render_strip_card(strip_det, prep)
    else:
        _render_safety_check(medicines, prep)

    # Re-read state so newly added strip medicines appear immediately on the same turn
    medicines = st.session_state.get("medicines", [])
    schedule = build_daily_schedule(medicines)
    lang_name = SUPPORTED_LANGUAGES[lang]

    rows_html = []
    for slot in ["Morning", "Afternoon", "Night", "Bedtime"]:
        entries = schedule["slots"].get(slot, [])
        if not entries:
            continue
        meta = schedule["slot_meta"][slot]
        pill_bg, pill_fg = _SLOT_PILL_STYLES[slot]
        drugs = " + ".join(
            f"{html.escape(e['drug_name'])}{' ' + html.escape(e['strength']) if e['strength'] else ''}"
            for e in entries
        )
        meals = " · ".join(f"{html.escape(e['dose_count'])} — {html.escape(e[f'meal_text_{lang}'])}" for e in entries)
        meal_cls = "rx-meal ac" if any(e["meal_code"] == "AC" for e in entries) else "rx-meal"
        rows_html.append(
            f'<div class="rx-row">'
            f'<div><span class="rx-slot-pill" style="background:{pill_bg};color:{pill_fg};">'
            f'<span class="rx-dot" style="background:{meta["dot_color"]};"></span>'
            f'{html.escape(meta[f"label_{lang}"])}</span>'
            f'<div class="rx-time">{html.escape(meta["time"])}</div></div>'
            f'<div><p class="rx-drug">{drugs}</p><p class="{meal_cls}">{meals}</p></div></div>'
        )

    if rows_html:
        body_html = "".join(rows_html)
    else:
        has_flagged = any(m.gate_status in {"review", "blocked"} and not m.user_confirmed for m in medicines)
        if strip_det is not None:
            hint = "Pick a time above and tap <strong>Add to My Daily Schedule</strong> to build your daily guide."
        elif has_flagged:
            hint = "Confirm any flagged item(s) above to display your daily schedule here."
        else:
            hint = "Upload a medicine strip or prescription photo above to create your large-print schedule and voice guide."
        body_html = f'<div class="rx-empty">{hint}</div>'

    st.markdown(
        f'<div class="rx-card rx-anim">'
        f'<div class="rx-card-head"><h2>My daily medicines</h2>'
        f'<span class="rx-count">{schedule["verified_count"]} ready</span></div>'
        f"{body_html}</div>",
        unsafe_allow_html=True,
    )

    sos = schedule["slots"].get("SOS", [])
    if sos:
        sos_txt = " &nbsp;·&nbsp; ".join(
            f"<strong>{html.escape(e['drug_name'])} {html.escape(e['strength'])}</strong> ({html.escape(e['dose_count'])})"
            for e in sos
        )
        st.markdown(
            f'<div class="rx-sos rx-anim"><div class="rx-sos-h">SOS — Only When Needed (Do not take daily)</div>'
            f'<div style="font-size:1.15rem;">{sos_txt}</div></div>',
            unsafe_allow_html=True,
        )

    # Clear cached audio if user switched voice language
    if st.session_state.get("audio_lang") and st.session_state.get("audio_lang") != lang:
        st.session_state["audio_bytes"] = None
        st.session_state["audio_error"] = None
        st.session_state["audio_lang"] = None

    # Show action buttons only when at least 1 medicine is ready
    if schedule["verified_count"] > 0:
        full_script = build_full_schedule_script(schedule, lang=lang)
        a1, a2, a3 = st.columns([1.45, 1.05, 0.52])
        if a1.button(f"Read Schedule Aloud ({lang_name})", type="primary", width="stretch"):
            with st.spinner("Creating audio..."):
                audio_bytes, err = synthesize_speech_mp3(full_script, lang=lang, slow=False)
            st.session_state["audio_bytes"] = audio_bytes
            st.session_state["audio_error"] = err
            st.session_state["audio_lang"] = lang
        a2.download_button(
            "Download Printable Card",
            data=_printable_html(schedule, lang=lang),
            file_name="daily_medicine_schedule.html",
            mime="text/html",
            width="stretch",
        )
        if a3.button("Clear", width="stretch"):
            st.session_state["medicines"] = []
            st.session_state["audio_bytes"] = None
            st.session_state["audio_error"] = None
            st.rerun()

        if st.session_state.get("audio_bytes"):
            st.audio(st.session_state["audio_bytes"], format="audio/mp3")
            st.markdown(f'<div class="rx-transcript">“{html.escape(full_script)}”</div>', unsafe_allow_html=True)
        elif st.session_state.get("audio_error"):
            st.warning(st.session_state["audio_error"])
            _browser_speech_fallback(full_script, lang)

    with st.expander("Scan details & safety note"):
        st.markdown(
            """
- **Safety note:** This tool formats printed prescriptions and medicine strips into larger text and spoken audio. It never prescribes, changes dosages, or replaces your doctor or pharmacist.
- **Double-check doses:** Always compare any highlighted medicine with the original strip or prescription before taking it. Take **SOS** medicines only when needed, not every day.
- **Tips for clearer scans:** Lay the strip or paper flat in bright, even light without flash glare, and hold the camera straight above the text.
            """.strip()
        )
        if prep is not None:
            oc1, oc2 = st.columns(2)
            oc1.image(prep.original_rgb, caption="Original photo", width="stretch")
            aligned = _aligned_rgb(prep, st.session_state.get("ocr_angle", 0))
            oc2.image(draw_ocr_overlay(aligned, st.session_state.get("ocr_lines", [])), caption="Detected text", width="stretch")


if __name__ == "__main__":
    main()
