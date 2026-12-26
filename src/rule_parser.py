"""Stage 04b — Deterministic regex parser, 3-tier confidence gate, and schedule builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Literal

from src.drug_matcher import match_drug_name

ABBR_PATH = Path(__file__).resolve().parent.parent / "data" / "abbreviations.json"

GateStatus = Literal["verified", "review", "blocked"]

UNITLESS_ALLOWED_DRUGS = {"calcium d3", "multivitamin", "b-complex", "omega 3", "ispaghula husk"}

_FORM_WORDS = {
    "tab": "tablet",
    "tabs": "tablet",
    "tablet": "tablet",
    "tablets": "tablet",
    "cap": "capsule",
    "caps": "capsule",
    "capsule": "capsule",
    "capsules": "capsule",
    "syp": "syrup",
    "syrup": "syrup",
    "inj": "injection",
    "injection": "injection",
    "sachet": "sachet",
    "drop": "drops",
    "drops": "drops",
}

_UNIT_MAP = {
    "mg": "mg",
    "mq": "mg",
    "rnq": "mg",
    "m9": "mg",
    "mcg": "mcg",
    "ug": "mcg",
    "g": "g",
    "gm": "g",
    "ml": "ml",
    "iu": "IU",
    "%": "%",
}

_NON_MED_PATTERN = re.compile(
    r"^(?:dispense|mfg|exp|expiry|batch|b\.?\s*no|mrp|lot|rx\s*only|rx$|patient|name\s*:|age\s*:|"
    r"date\s*:|dr\.?\s+|clinic|hospital|pharmacy|phone|tel|address|signature|advice\s*:|follow\s*up|"
    r"outpatient|cardiac|blister|foil|printed|outer\s+carton|varied\s+lighting)",
    re.IGNORECASE,
)

# Inline form prefixes used to split concatenated prescription lines.
_FORM_SPLIT_RE = re.compile(
    r"(?=(?:\b(?:Tab|Cap|Syp|Inj)\.?\s+))",
    re.IGNORECASE,
)

# Protected strength regex — handles strict OCR glyph confusions (O→0 in 20Omg, S→5 in Smg, I/l→1 in Img) ONLY when attached to a unit.
_STRENGTH_RE = re.compile(
    r"(?<![A-Za-z0-9])([0-9OoSsIl](?:[0-9OoSsIl.]|\s*[+/]\s*[0-9OoSsIl.])*)\s*(mg|mq|rnq|m9|mcg|ug|gm|g|ml|iu|%)(?![A-Za-z])",
    re.IGNORECASE,
)

_DOSE_COUNT_RE = re.compile(
    r"\b(1/2|½|\d+(?:\.\d+)?)\s*(tab|tabs|tablet|tablets|cap|caps|capsule|capsules)\b",
    re.IGNORECASE,
)

_NUMERIC_FREQ_RE = re.compile(
    r"(?<![\d/])([012O])[\s\-]+([012O])[\s\-]+([012O])(?:[\s\-]+([012O]))?(?![\d/])",
    re.IGNORECASE,
)

_FORM_PREFIX_RE = re.compile(
    r"^\s*(?:tab|tabs|tablet|cap|caps|capsule|syp|syrup|inj|injection|t|c)\.?\s+",
    re.IGNORECASE,
)

_UNITLESS_STRENGTH_RE = re.compile(
    r"(?<![A-Za-z0-9\-/])(\d+(?:\.\d+)?)\s*(?:sr|er|xr|mr|dr|dt|md|pr|cr)?(?![A-Za-z0-9\-/])",
    re.IGNORECASE,
)

_DURATION_TAIL_RE = re.compile(
    r"\b(?:x|for)\s*\d+\s*(?:d|day|days|wk|wks|week|weeks|mo|month|months)\b",
    re.IGNORECASE,
)

_LEADING_NUM_RE = re.compile(r"^(?:rx[\s.:]*|\d+[.)]\s*)", re.IGNORECASE)


@lru_cache(maxsize=1)
def load_abbreviations() -> dict[str, Any]:
    with ABBR_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class ParsedMedicine:
    id: str
    raw_line: str
    drug_name: str
    raw_drug_candidate: str
    category: str
    strength: str
    dosage_form: str
    dose_count: str
    frequency_code: str
    frequency_label: str
    meal_code: str
    meal_label: str
    slots: list[str]
    ocr_confidence: float
    match_score: float
    overall_confidence: float
    gate_status: GateStatus
    review_reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    bbox: tuple[int, int, int, int] | None = None
    user_confirmed: bool = False

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "drug": self.drug_name,
            "dose": self.strength or "Not specified",
            "form": self.dosage_form,
            "dose_count": self.dose_count,
            "freq": self.frequency_code or "Not specified",
            "freq_label": self.frequency_label,
            "meal": self.meal_code or "Not specified",
            "meal_label": self.meal_label,
            "slots": self.slots,
            "ocr_confidence": self.ocr_confidence,
            "match_score": self.match_score,
            "confidence": self.overall_confidence,
            "status": "confirmed" if self.user_confirmed else self.gate_status,
            "raw_line": self.raw_line,
        }


def split_raw_segments(raw_text: str) -> list[str]:
    """Split a multi-medicine OCR line into individual medicine clauses, dropping metadata."""
    cleaned = raw_text.replace("¦", "|").replace("│", "|")
    segments: list[str] = []
    for chunk in re.split(r"[|;\n]+", cleaned):
        chunk = chunk.strip(" .,-")
        if not chunk:
            continue
        # Further split when a single row contains two form prefixes like 'Tab. A ... Tab. B ...'
        subchunks = [s.strip(" .,-") for s in _FORM_SPLIT_RE.split(chunk) if s.strip(" .,-")]
        for sub in subchunks:
            if len(sub) < 4:
                continue
            if _NON_MED_PATTERN.search(sub):
                continue
            segments.append(sub)
    return segments


def _extract_strength(text: str) -> tuple[str, str]:
    """Extract numeric strength (unit & glyph-level O/S/I/l OCR typos only); return (strength, remaining_text)."""
    m = _STRENGTH_RE.search(text)
    if not m:
        # Handle Indian Rx shorthand without explicit 'mg' (e.g. 'Telma 40 OD', 'Augmentin 625 BD', 'Glycomet 500 SR')
        for mu in _UNITLESS_STRENGTH_RE.finditer(text):
            val_str = mu.group(1)
            try:
                val = float(val_str)
            except ValueError:
                continue
            if 1.0 <= val <= 1500.0 and val_str not in {"0", "1", "2"}:
                rem = (text[: mu.start()] + " " + text[mu.end() :]).strip()
                return f"{val_str} mg", rem
        return "", text
    raw_num = re.sub(r"\s+", "", m.group(1))
    # Require at least one real digit or exact single-char OCR digit alias ('S'->5, 'I'/'l'->1) before unit.
    if not re.search(r"\d", raw_num) and raw_num not in {"S", "s", "I", "l"}:
        return "", text
    number_part = (
        raw_num.replace("O", "0")
        .replace("o", "0")
        .replace("S", "5")
        .replace("s", "5")
        .replace("I", "1")
        .replace("l", "1")
    )
    unit_norm = _UNIT_MAP.get(m.group(2).lower(), m.group(2))
    strength = f"{number_part} {unit_norm}"
    remaining = (text[: m.start()] + " " + text[m.end() :]).strip()
    return strength, remaining


def _extract_form(text: str) -> tuple[str, str]:
    m = _FORM_PREFIX_RE.match(text)
    if not m:
        return "", text
    token = m.group(0).strip().rstrip(".").lower()
    form = _FORM_WORDS.get(token, "")
    return form, text[m.end() :].strip()


def _extract_dose_count(text: str, default_form: str) -> tuple[str, str]:
    m = _DOSE_COUNT_RE.search(text)
    if m:
        qty = m.group(1)
        form = _FORM_WORDS.get(m.group(2).lower(), default_form)
        if qty in {"1", "1.0"}:
            return f"1 {form}", (text[: m.start()] + " " + text[m.end() :]).strip()
        # Safety guard: ignore pack quantities (e.g. 'Dispense 30 tabs', > 4 per single dose)
        try:
            if qty not in {"1/2", "½"} and float(qty) > 4:
                return f"1 {default_form}", text
        except ValueError:
            pass
        return f"{qty} {form}s", (text[: m.start()] + " " + text[m.end() :]).strip()
    return f"1 {default_form}", text


def _extract_frequency(text: str, abbr: dict[str, Any]) -> tuple[str, str, list[str], str]:
    """Deterministically detect frequency code, label, daily slots, and stripped text."""
    # 1. Numeric dosing notation (e.g. 1-0-1, 0-1-0, 1-1-1, 0-0-1, 1-0-0-1)
    m_num = _NUMERIC_FREQ_RE.search(text)
    if m_num:
        parts = [p.replace("O", "0").replace("o", "0") for p in m_num.groups() if p is not None]
        pattern = "-".join(parts)
        num_map = abbr["numeric_patterns"]
        if pattern in num_map:
            info = num_map[pattern]
            rem = (text[: m_num.start()] + " " + text[m_num.end() :]).strip()
            return info["code"], info["label"], list(info["slots"]), rem
        # Fallback for valid custom 3- or 4-slot binary strings
        slot_names = ["Morning", "Afternoon", "Night", "Bedtime"]
        slots = [slot_names[i] for i, p in enumerate(parts) if p != "0" and i < 4]
        if slots:
            rem = (text[: m_num.start()] + " " + text[m_num.end() :]).strip()
            return pattern, f"Custom ({pattern})", slots, rem

    # 2. Multi-word English phrases first (longest match wins)
    phrases: list[tuple[str, str, str, list[str]]] = []
    for code, info in abbr["frequencies"].items():
        for alias in info["aliases"]:
            if " " in alias:
                phrases.append((alias, code, info["label"], list(info["slots"])))
    phrases.sort(key=lambda x: len(x[0]), reverse=True)
    for alias, code, label, slots in phrases:
        pat = re.compile(r"\b" + re.escape(alias) + r"\b", re.IGNORECASE)
        m = pat.search(text)
        if m:
            rem = (text[: m.start()] + " " + text[m.end() :]).strip()
            return code, label, slots, rem

    # 3. Single-token Latin clinical shorthand (OD, BD, TDS, QID, HS, SOS)
    for code, info in abbr["frequencies"].items():
        for alias in info["aliases"]:
            if " " in alias or "-" in alias or "/" in alias:
                continue
            pat = re.compile(r"(?<![A-Za-z])" + re.escape(alias) + r"(?![A-Za-z])", re.IGNORECASE)
            m = pat.search(text)
            if m:
                rem = (text[: m.start()] + " " + text[m.end() :]).strip()
                return code, info["label"], list(info["slots"]), rem

    return "", "Not specified", [], text


def _extract_meal(text: str, abbr: dict[str, Any]) -> tuple[str, str, str]:
    """Deterministically detect AC (before meals) or PC (after meals)."""
    # Longest multi-word aliases first
    all_aliases: list[tuple[str, str, str]] = []
    for code, info in abbr["meals"].items():
        for alias in info["aliases"]:
            all_aliases.append((alias, code, info["label"]))
    all_aliases.sort(key=lambda x: len(x[0]), reverse=True)

    for alias, code, label in all_aliases:
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(alias) + r"(?![A-Za-z])", re.IGNORECASE)
        m = pat.search(text)
        if m:
            rem = (text[: m.start()] + " " + text[m.end() :]).strip()
            return code, label, rem
    return "", "Not specified", text


def parse_medicine_segment(
    segment: str,
    ocr_confidence: float = 100.0,
    bbox: tuple[int, int, int, int] | None = None,
    item_id: str = "med-1",
) -> ParsedMedicine | None:
    """Parse one medicine clause into a validated ParsedMedicine with 3-tier safety gating."""
    abbr = load_abbreviations()
    work = _LEADING_NUM_RE.sub("", segment.strip()).strip()
    work = _DURATION_TAIL_RE.sub(" ", work).strip()

    explicit_form, work = _extract_form(work)
    freq_code, freq_label, slots, work = _extract_frequency(work, abbr)
    meal_code, meal_label, work = _extract_meal(work, abbr)
    dose_count, work = _extract_dose_count(work, explicit_form or "tablet")
    strength, work = _extract_strength(work)

    # Strip stray punctuation and noise tokens left after extraction.
    work = re.sub(r"\b(daily|per|day|for|days|weeks|months|take|oral|po|stat|each)\b", " ", work, flags=re.I)
    work = re.sub(r"[^A-Za-z0-9\s\-+]", " ", work)
    candidate = re.sub(r"\s+", " ", work).strip()

    # Ignore pure noise fragments that have neither drug letters nor strength nor frequency.
    if not candidate or (len(candidate) < 3 and not strength):
        return None
    if not re.search(r"[A-Za-z]{2,}", candidate):
        return None

    # Ignore leftover header lines that didn't match any drug, strength, or frequency.
    match = match_drug_name(candidate)
    if not strength and not freq_code and match.score < 70.0:
        return None

    final_form = explicit_form or match.default_form or "tablet"
    if not _DOSE_COUNT_RE.search(segment):
        dose_count = f"1 {final_form}"

    ocr_conf = round(max(0.0, min(100.0, float(ocr_confidence))), 1)
    overall = round(min(ocr_conf, match.score), 1)

    reasons: list[str] = []
    if ocr_conf < 65.0:
        reasons.append(f"Low OCR readability ({ocr_conf:.0f}%)")
    elif ocr_conf < 85.0:
        reasons.append(f"Moderate OCR readability ({ocr_conf:.0f}%)")

    if match.score < 65.0:
        reasons.append(f"Unmatched drug name ({match.score:.0f}% CSV similarity)")
    elif match.score < 85.0:
        reasons.append(f"Fuzzy drug match needs confirmation ({match.score:.0f}%)")

    if not freq_code:
        reasons.append("Frequency missing — select OD/BD/TDS/HS/SOS")

    needs_strength = match.canonical_name.lower() not in UNITLESS_ALLOWED_DRUGS
    if not strength and needs_strength:
        reasons.append("Strength missing — verify mg/mcg on original strip")

    if ocr_conf < 65.0 or match.score < 65.0:
        gate_status: GateStatus = "blocked"
    elif overall < 85.0 or not freq_code or (not strength and needs_strength):
        gate_status = "review"
    else:
        gate_status = "verified"

    return ParsedMedicine(
        id=item_id,
        raw_line=segment,
        drug_name=match.canonical_name if match.score >= 65.0 else (match.repaired_input or candidate),
        raw_drug_candidate=candidate,
        category=match.category if match.score >= 65.0 else "Unverified",
        strength=strength,
        dosage_form=final_form,
        dose_count=dose_count,
        frequency_code=freq_code,
        frequency_label=freq_label,
        meal_code=meal_code,
        meal_label=meal_label,
        slots=slots,
        ocr_confidence=ocr_conf,
        match_score=match.score,
        overall_confidence=overall,
        gate_status=gate_status,
        review_reasons=reasons,
        suggestions=match.top_suggestions,
        bbox=bbox,
        user_confirmed=False,
    )


def parse_ocr_lines(lines: list[Any]) -> list[ParsedMedicine]:
    """Parse a list of OCRLine objects (or raw strings) into ParsedMedicine records."""
    parsed: list[ParsedMedicine] = []
    idx = 1
    for line in lines:
        if isinstance(line, str):
            text, conf, bbox = line, 100.0, None
        else:
            text = str(getattr(line, "text", ""))
            conf = float(getattr(line, "confidence", 100.0))
            bbox = getattr(line, "bbox", None)
        for seg in split_raw_segments(text):
            item = parse_medicine_segment(seg, ocr_confidence=conf, bbox=bbox, item_id=f"med-{idx}")
            if item is not None:
                parsed.append(item)
                idx += 1
    return parsed


def build_daily_schedule(items: list[ParsedMedicine], include_unconfirmed: bool = False) -> dict[str, Any]:
    """Group verified (or caregiver-confirmed) medicines into Morning / Afternoon / Night / Bedtime / SOS."""
    abbr = load_abbreviations()
    slot_order = ["Morning", "Afternoon", "Night", "Bedtime", "SOS"]
    schedule: dict[str, list[dict[str, Any]]] = {slot: [] for slot in slot_order}

    for item in items:
        if not include_unconfirmed and item.gate_status != "verified" and not item.user_confirmed:
            continue
        target_slots = item.slots
        if not target_slots:
            continue
        for slot in target_slots:
            if slot not in schedule:
                continue
            slot_meta = abbr["slots"][slot]
            meal_key = f"meal_{item.meal_code}" if item.meal_code in {"AC", "PC"} else "meal_default"
            schedule[slot].append(
                {
                    "id": item.id,
                    "drug_name": item.drug_name,
                    "strength": item.strength,
                    "dosage_form": item.dosage_form,
                    "dose_count": item.dose_count,
                    "frequency_code": item.frequency_code,
                    "meal_code": item.meal_code,
                    "meal_text_en": slot_meta[meal_key],
                    "meal_text_hi": slot_meta[f"{meal_key}_hi"],
                    "meal_text_mr": slot_meta[f"{meal_key}_mr"],
                    "status": "confirmed" if item.user_confirmed else item.gate_status,
                }
            )

    return {
        "slots": schedule,
        "slot_meta": abbr["slots"],
        "verified_count": sum(1 for it in items if it.gate_status == "verified" or it.user_confirmed),
        "review_count": sum(1 for it in items if it.gate_status == "review" and not it.user_confirmed),
        "blocked_count": sum(1 for it in items if it.gate_status == "blocked" and not it.user_confirmed),
        "medicines": [asdict(it) for it in items],
        "export_json": [it.to_export_dict() for it in items],
    }
