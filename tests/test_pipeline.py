"""Automated unit & integration tests for the Prescription & Medicine Strip Simplifier."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drug_matcher import load_medicines, match_drug_name, repair_drug_token
from src.ocr_engine import extract_ocr_lines
from src.preprocess import edit_image_bytes, preprocess_image
from src.rule_parser import build_daily_schedule, parse_medicine_segment, parse_ocr_lines
from src.tts_engine import build_full_schedule_script, build_slot_script, split_tts_segments


def test_drug_csv_exact_counts():
    meds = load_medicines()
    assert len(meds) == 150, f"Expected 150 drugs, got {len(meds)}"
    names = [m.drug_name for m in meds]
    assert len(names) == len(set(names)), "Duplicate drug_name found in CSV"
    counts = Counter(m.category for m in meds)
    assert counts == {
        "BP / Cardiac": 34,
        "Diabetes": 28,
        "Pain / Fever": 26,
        "Gastric": 22,
        "Antibiotic": 22,
        "Vitamins": 18,
    }, f"Category counts mismatch: {counts}"


def test_ocr_typo_repair_and_fuzzy_match():
    assert repair_drug_token("Metf0rmin").lower() == "metformin"
    assert repair_drug_token("Te1misartan").lower() == "telmisartan"
    assert repair_drug_token("At0rvastatin").lower() == "atorvastatin"
    assert repair_drug_token("D3") == "D3"
    assert repair_drug_token("500") == "500"

    m = match_drug_name("Metf0rmin")
    assert m.canonical_name == "Metformin"
    assert m.score >= 95.0

    m_unit = parse_medicine_segment("Tab. Metf0rmin 500mq BD PC", ocr_confidence=95.0)
    assert m_unit is not None
    assert m_unit.drug_name == "Metformin"
    assert m_unit.strength == "500 mg"


def test_numeric_dosage_never_altered():
    p5 = parse_medicine_segment("Tab. Amlodipine 5mg OD PC", ocr_confidence=96.0)
    p40 = parse_medicine_segment("Tab. Telmisartan 40mg OD AC", ocr_confidence=96.0)
    assert p5 is not None and p5.strength == "5 mg"
    assert p40 is not None and p40.strength == "40 mg"

    # Strict OCR glyph aliases (O->0, S->5, I/l->1) ONLY when attached to a valid unit.
    p200 = parse_medicine_segment("Tab. Cefixime 20Omg 1-0-1 PC", ocr_confidence=95.0)
    ps5 = parse_medicine_segment("Tab. Ramipril Smg OD PC", ocr_confidence=95.0)
    pi1 = parse_medicine_segment("Tab. Glimepiride Img 0-0-1 AC", ocr_confidence=95.0)
    assert p200 is not None and p200.strength == "200 mg"
    assert ps5 is not None and ps5.strength == "5 mg"
    assert pi1 is not None and pi1.strength == "1 mg"


def test_all_abbreviations_and_numeric_patterns():
    cases = [
        ("Tab. Telmisartan 40mg OD AC", "OD", "AC", ["Morning"]),
        ("Tab. Metformin 500mg BD PC", "BD", "PC", ["Morning", "Night"]),
        ("Tab. Paracetamol 650mg TDS PC", "TDS", "PC", ["Morning", "Afternoon", "Night"]),
        ("Tab. Paracetamol 500mg QID PC", "QID", "PC", ["Morning", "Afternoon", "Night", "Bedtime"]),
        ("Tab. Atorvastatin 10mg HS", "HS", "", ["Bedtime"]),
        ("Tab. Domperidone 10mg SOS", "SOS", "", ["SOS"]),
        ("Tab. Calcium D3 0-1-0 PC", "0-1-0", "PC", ["Afternoon"]),
        ("Tab. Glimepiride 1mg 0-0-1 AC", "0-0-1", "AC", ["Night"]),
        ("Tab. Metformin 500mg 1-0-1 PC", "BD", "PC", ["Morning", "Night"]),
    ]
    for raw, exp_freq, exp_meal, exp_slots in cases:
        item = parse_medicine_segment(raw, ocr_confidence=95.0)
        assert item is not None, f"Failed to parse: {raw}"
        assert item.frequency_code == exp_freq, f"{raw}: got {item.frequency_code}, want {exp_freq}"
        assert item.meal_code == exp_meal, f"{raw}: got {item.meal_code}, want {exp_meal}"
        assert item.slots == exp_slots, f"{raw}: got {item.slots}, want {exp_slots}"


def test_slide1_line_split_and_metadata_stripping():
    lines = [
        "OUTPATIENT PRESCRIPTION · WITH SOS MEDICINE",
        "Tab. Telmisartan 40mg OD AC | Tab. Metformin 500mg BD PC",
        "Tab. Atorvastatin 10mg HS | Dispense 30 tabs | Mfg 04/26",
        "Tab. Atorvastatin 10mg HS Dispense 30 tabs",
    ]
    parsed = parse_ocr_lines(lines)
    assert [p.drug_name for p in parsed] == ["Telmisartan", "Metformin", "Atorvastatin", "Atorvastatin"]
    assert parsed[-1].dose_count == "1 tablet", f"Got pack qty instead of single dose: {parsed[-1].dose_count}"


def test_three_tier_confidence_gate_and_schedule_isolation():
    raw_items = [
        parse_medicine_segment("Tab. Telmisartan 40mg OD AC", ocr_confidence=95.0, item_id="m1"),
        parse_medicine_segment("Tab. Metformin 500mg BD PC", ocr_confidence=76.0, item_id="m2"),
        parse_medicine_segment("Tab. Xyzzymab 25mg BD PC", ocr_confidence=90.0, item_id="m3"),
    ]
    assert all(x is not None for x in raw_items)
    items = [x for x in raw_items if x is not None]
    assert items[0].gate_status == "verified"
    assert items[1].gate_status == "review"
    assert items[2].gate_status == "blocked"

    sched = build_daily_schedule(items)
    assert sched["verified_count"] == 1
    assert sched["review_count"] == 1
    assert sched["blocked_count"] == 1
    assert [e["drug_name"] for e in sched["slots"]["Morning"]] == ["Telmisartan"]

    # Caregiver confirms review item -> immediately included in schedule
    items[1].user_confirmed = True
    sched2 = build_daily_schedule(items)
    assert [e["drug_name"] for e in sched2["slots"]["Morning"]] == ["Telmisartan", "Metformin"]


def test_sos_isolated_from_daily_slots():
    items = parse_ocr_lines(["Tab. Pantoprazole 40mg OD AC", "Tab. Domperidone 10mg SOS"])
    sched = build_daily_schedule(items)
    daily_drugs = [
        e["drug_name"]
        for slot in ["Morning", "Afternoon", "Night", "Bedtime"]
        for e in sched["slots"][slot]
    ]
    assert "Domperidone" not in daily_drugs
    assert [e["drug_name"] for e in sched["slots"]["SOS"]] == ["Domperidone"]


def test_multilingual_tts_scripts():
    items = parse_ocr_lines(["Tab. Telmisartan 40mg OD AC", "Tab. Domperidone 10mg SOS"])
    sched = build_daily_schedule(items)
    en = build_full_schedule_script(sched, lang="en")
    hi = build_full_schedule_script(sched, lang="hi")
    mr = build_full_schedule_script(sched, lang="mr")
    assert "Telmisartan" in en and "before breakfast" in en.lower()
    assert "Do not take these every day" in en
    assert "सुबह" in hi and "साढ़े सात बजे" in hi and "7:30" not in hi and "नाश्ते से पहले" in hi and "रोज़ न लें" in hi
    assert "सकाळी" in mr and "साडेसात वाजता" in mr and "7:30" not in mr and "नाश्त्याआधी" in mr and "रोज घेऊ नका" in mr
    slot_txt = build_slot_script("Morning", sched["slots"]["Morning"], sched["slot_meta"]["Morning"], "en")
    assert "Telmisartan" in slot_txt


def test_tts_keeps_medicine_names_english():
    segs = split_tts_segments("नाश्त्याआधी Telmisartan 40 मिलिग्रॅम ची एक गोळी घ्या.", "mr")
    assert ("Telmisartan", "en") in segs
    assert any(l == "mr" and "40 मिलिग्रॅम" in t for t, l in segs)
    assert ("Pan-D PR", "en") in split_tts_segments("नाश्त्याआधी Pan-D PR ची एक गोळी घ्या.", "mr")
    assert ("Telma 40", "en") in split_tts_segments("नाश्त्याआधी Telma 40 ची एक गोळी घ्या.", "mr")
    assert ("Calcium D3", "en") in split_tts_segments("दुपारच्या जेवणानंतर Calcium D3 ची एक गोळी घ्या.", "mr")
    assert split_tts_segments("Morning, 7:30 am. Take 1 tablet of Telmisartan 40 mg.", "en") == [
        ("Morning, 7:30 am. Take 1 tablet of Telmisartan 40 mg.", "en")
    ]


def test_end_to_end_sample_images():
    s1 = ROOT / "samples" / "01_slide1_strip_shorthand.png"
    s2 = ROOT / "samples" / "02_slide4_daily_rx.png"
    assert s1.exists() and s2.exists()

    lines1, _ = extract_ocr_lines(preprocess_image(s1.read_bytes()))
    parsed1 = parse_ocr_lines(lines1)
    names1 = {p.drug_name for p in parsed1}
    assert {"Telmisartan", "Metformin", "Atorvastatin"}.issubset(names1), f"Got {names1}"

    lines2, _ = extract_ocr_lines(preprocess_image(s2.read_bytes()))
    parsed2 = parse_ocr_lines(lines2)
    names2 = {p.drug_name for p in parsed2}
    assert {"Telmisartan", "Pantoprazole", "Metformin", "Calcium D3", "Glimepiride", "Atorvastatin"}.issubset(
        names2
    ), f"Got {names2}"


def test_edit_image_bytes():
    import io
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (200, 100), (100, 100, 100)).save(buf, format="PNG")
    raw = buf.getvalue()

    rot = Image.open(io.BytesIO(edit_image_bytes(raw, rotate_deg=90)))
    assert rot.size == (100, 200)

    cropped = Image.open(io.BytesIO(edit_image_bytes(raw, crop_x=(25, 75), crop_y=(20, 80))))
    assert cropped.size == (100, 60)

    safe_fallback = Image.open(io.BytesIO(edit_image_bytes(raw, crop_x=(50, 50))))
    assert safe_fallback.size == (200, 100)

    bright = Image.open(io.BytesIO(edit_image_bytes(raw, brightness=1.5)))
    assert float(np.array(bright).mean()) > float(np.array(Image.open(io.BytesIO(raw))).mean())
