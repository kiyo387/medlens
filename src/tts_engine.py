"""Stage 05 — Regional voice guide generation (EN / HI / MR) via gTTS."""

from __future__ import annotations

import io
from functools import lru_cache
import re
from typing import Any

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "हिंदी",
    "mr": "मराठी",
}


def _spoken_strength(strength: str, lang: str) -> str:
    if not strength:
        return ""
    if lang == "hi":
        return (
            strength.replace("mg", "मिलीग्राम")
            .replace("mcg", "माइक्रोग्राम")
            .replace("ml", "मिलीलीटर")
            .replace("IU", "आई यू")
        )
    if lang == "mr":
        return (
            strength.replace("mg", "मिलिग्रॅम")
            .replace("mcg", "मायक्रोग्रॅम")
            .replace("ml", "मिलिलिटर")
            .replace("IU", "आय यू")
        )
    return (
        strength.replace("mg", "milligrams")
        .replace("mcg", "micrograms")
        .replace("ml", "milliliters")
    )


_HI_TIMES = {
    "7:30 am": "साढ़े सात बजे",
    "1:30 pm": "डेढ़ बजे",
    "8:30 pm": "साढ़े आठ बजे",
    "10:00 pm": "दस बजे",
}

_MR_TIMES = {
    "7:30 am": "साडेसात वाजता",
    "1:30 pm": "दीड वाजता",
    "8:30 pm": "साडेआठ वाजता",
    "10:00 pm": "दहा वाजता",
}


def _spoken_time(time_str: str, lang: str) -> str:
    key = time_str.strip().lower()
    if lang == "hi":
        if key in _HI_TIMES:
            return _HI_TIMES[key]
        return key.replace(":30", " बजकर तीस मिनट").replace(":00", "").replace("am", "बजे").replace("pm", "बजे").strip()
    if lang == "mr":
        if key in _MR_TIMES:
            return _MR_TIMES[key]
        return key.replace(":30", " वाजून तीस मिनिटे").replace(":00", "").replace("am", "वाजता").replace("pm", "वाजता").strip()
    return time_str


def _spoken_count(dose_count: str, lang: str) -> str:
    m = re.match(r"^([\d/.½]+)\s*(tablet|capsule|syrup|sachet|injection)?", dose_count.strip(), re.I)
    qty = m.group(1) if m else "1"
    form = (m.group(2) or "tablet").lower() if m else "tablet"
    if lang == "hi":
        qty_word = {"1": "एक", "2": "दो", "3": "तीन", "1/2": "आधी", "½": "आधी"}.get(qty, qty)
        unit = "कैप्सूल" if "cap" in form else "गोली"
        return f"{qty_word} {unit}"
    if lang == "mr":
        qty_word = {"1": "एक", "2": "दोन", "3": "तीन", "1/2": "अर्धी", "½": "अर्धी"}.get(qty, qty)
        unit = "कॅप्सूल" if "cap" in form else "गोळी"
        return f"{qty_word} {unit}"
    return f"{qty} {form}" if qty in {"1", "1/2", "½"} else f"{qty} {form}s"


def build_slot_script(
    slot_name: str,
    entries: list[dict[str, Any]],
    slot_meta: dict[str, Any],
    lang: str = "en",
) -> str:
    """Create a clear, senior-friendly spoken sentence for one daily time slot."""
    if not entries:
        return ""

    if lang == "hi":
        header = (
            "सावधानी। जरूरत पड़ने पर ली जाने वाली दवाएं। रोज़ न लें।"
            if slot_name == "SOS"
            else f"{slot_meta['label_hi']}, {_spoken_time(slot_meta['time'], 'hi')}।"
        )
        parts = []
        for e in entries:
            s = _spoken_strength(e.get("strength", ""), "hi")
            cnt = _spoken_count(e.get("dose_count", "1 tablet"), "hi")
            name_part = f"{e['drug_name']} {s}".strip()
            meal = (
                {"AC": "खाने से पहले", "PC": "खाने के बाद"}.get(e.get("meal_code", ""), "")
                if slot_name == "SOS"
                else e.get("meal_text_hi", "")
            )
            parts.append(f"{meal} {name_part} की {cnt} लें".strip())
        return f"{header} " + "। ".join(parts) + "।"

    if lang == "mr":
        header = (
            "लक्ष द्या. ही औषधे फक्त गरज असेल तेव्हाच घ्या. रोज घेऊ नका."
            if slot_name == "SOS"
            else f"{slot_meta['label_mr']}, {_spoken_time(slot_meta['time'], 'mr')}."
        )
        parts = []
        for e in entries:
            s = _spoken_strength(e.get("strength", ""), "mr")
            cnt = _spoken_count(e.get("dose_count", "1 tablet"), "mr")
            name_part = f"{e['drug_name']} {s}".strip()
            if slot_name == "SOS":
                meal = {"AC": "जेवणाआधी", "PC": "जेवणानंतर"}.get(e.get("meal_code", ""), "")
            else:
                meal = e.get("meal_text_mr", "")
                if meal == slot_meta["label_mr"]:
                    meal = ""
            parts.append(f"{meal} {name_part} ची {cnt} घ्या".strip())
        return f"{header} " + ". ".join(parts) + "."

    # English default
    header = (
        "Caution. Only when needed medicines. Do not take these every day."
        if slot_name == "SOS"
        else f"{slot_meta['label_en']}, {slot_meta['time']}."
    )
    parts = []
    for e in entries:
        s = _spoken_strength(e.get("strength", ""), "en")
        cnt = _spoken_count(e.get("dose_count", "1 tablet"), "en")
        meal = e.get("meal_text_en", "").lower()
        name_part = f"{e['drug_name']} {s}".strip()
        parts.append(f"Take {cnt} of {name_part}, {meal}")
    return f"{header} " + ". ".join(parts) + "."


def build_full_schedule_script(schedule: dict[str, Any], lang: str = "en") -> str:
    """Combine all populated time slots into a single spoken daily readout."""
    lines = []
    for slot_name in ["Morning", "Afternoon", "Night", "Bedtime", "SOS"]:
        entries = schedule["slots"].get(slot_name, [])
        if entries:
            lines.append(build_slot_script(slot_name, entries, schedule["slot_meta"][slot_name], lang=lang))
    if not lines:
        if lang == "hi":
            return "अभी कोई सत्यापित दवा अनुसूची में नहीं है। कृपया पहले दवाओं की जांच और पुष्टि करें।"
        if lang == "mr":
            return "अजून कोणतीही औषधे यादीत नाहीत. कृपया आधी औषधे तपासून कन्फर्म करा."
        return "No verified medicines are in the schedule yet. Please review and confirm any flagged items first."
    return " ".join(lines)


_EN_DRUG_SPAN_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9\-+'/]*(?:\s+(?:[A-Za-z][A-Za-z0-9\-+'/]*|\d+(?:[./]\d+)?(?![0-9./])(?!\s*(?:मिलिग्रॅम|मायक्रोग्रॅम|मिलिलिटर|मिलीग्राम|माइक्रोग्राम|मिलीलीटर|आय यू|आई यू))))*)"
)


def split_tts_segments(text: str, lang: str) -> list[tuple[str, str]]:
    """Split HI/MR text so Latin medicine names are spoken with an English voice."""
    clean = text.strip()
    if not clean:
        return []
    if lang not in {"hi", "mr"}:
        return [(clean, "en")]
    segments: list[tuple[str, str]] = []
    for chunk in _EN_DRUG_SPAN_RE.split(clean):
        seg = chunk.strip()
        if not seg or not re.search(r"[A-Za-z0-9\u0900-\u097F]", seg):
            continue
        seg_lang = "en" if _EN_DRUG_SPAN_RE.fullmatch(seg) else lang
        segments.append((seg, seg_lang))
    return segments


@lru_cache(maxsize=64)
def _cached_gtts(text: str, lang: str, slow: bool) -> bytes:
    # pyrefly: ignore[missing-import]
    from gtts import gTTS

    buf = io.BytesIO()
    for seg_text, seg_lang in split_tts_segments(text, lang):
        tld = "co.in" if seg_lang == "en" and lang != "en" else "com"
        gTTS(text=seg_text, lang=seg_lang, tld=tld, slow=slow).write_to_fp(buf)
    return buf.getvalue()


def synthesize_speech_mp3(
    text: str,
    lang: str = "en",
    slow: bool = False,
) -> tuple[bytes | None, str | None]:
    """Synthesize MP3 audio bytes via gTTS. Returns (audio_bytes, error_message)."""
    clean_text = text.strip()
    if not clean_text:
        return None, "No schedule text available to read aloud."
    if lang not in SUPPORTED_LANGUAGES:
        lang = "en"
    try:
        audio_bytes = _cached_gtts(clean_text, lang, slow)
        return audio_bytes, None
    except Exception as exc:
        return None, f"Audio synthesis unavailable ({exc}). Use the offline browser speech button below."
