"""Tests for expanded real Indian medicine strip dataset, trained vision model, and hybrid detector."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocr_engine import OCRLine, extract_ocr_lines_auto_rotate
from src.preprocess import preprocess_image
from src.strip_detector import detect_real_strip, match_strip_from_ocr, predict_strip_visual, search_medicine_suggestions


def test_real_dataset_zero_leakage():
    splits_path = ROOT / "dataset" / "splits.json"
    assert splits_path.exists(), "dataset/splits.json missing"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_hashes = {x["hash"] for x in splits["train"]}
    val_hashes = {x["hash"] for x in splits["val"]}
    assert not (train_hashes & val_hashes), "Train/val hash leakage detected!"
    assert splits["stats"]["n_classes"] >= 80
    assert splits["stats"]["total_unique_images"] >= 600


def test_trained_strip_model_loads_and_predicts():
    model_path = ROOT / "models" / "strip_classifier.pt"
    assert model_path.exists(), "models/strip_classifier.pt missing"
    sample = ROOT / "samples" / "real_glycomet_500.png"
    prep = preprocess_image(sample.read_bytes())
    preds = predict_strip_visual(prep.original_rgb, top_k=3)
    assert len(preds) == 3
    assert all(0.0 <= p["confidence_pct"] <= 100.0 for p in preds)


def test_hybrid_detect_iconic_real_strips_and_metadata():
    expected = [
        ("real_telma_40.png", "telmisartan", True),
        ("real_glycomet_500.png", "metformin", True),
        ("real_ecosprin_75.png", "aspirin", False),
        ("real_augmentin_625.png", "amoxycillin", False),
        ("real_amaryl_1.png", "glimepiride", False),
        ("real_pan_40.png", "pantoprazole", False),
        ("real_azithral_500.png", "azithromycin", False),
    ]
    for fname, salt_substr, check_rich_meta in expected:
        p = ROOT / "samples" / fname
        assert p.exists(), f"Missing sample: {fname}"
        prep = preprocess_image(p.read_bytes())
        lines, _, _ = extract_ocr_lines_auto_rotate(prep)
        det = detect_real_strip(prep.original_rgb, lines)
        hay = f"{det.brand_name} {det.active_salt}".lower()
        assert salt_substr in hay, f"{fname}: got {det.brand_name} / {det.active_salt} ({det.source}, {det.confidence}%)"
        if check_rich_meta:
            assert det.uses_list, f"{fname}: missing uses_list"
            assert det.side_effects, f"{fname}: missing side_effects"
            assert det.category != "Medicine", f"{fname}: expected specific category, got {det.category}"


def test_otc_brand_and_salt_fallback():
    cases = [
        ("Calpol 650 PARACETAMOL TABLETS IP 650 mg", "paracetamol"),
        ("Dolo 650 Tablets", "paracetamol"),
        ("PIaACZIAMoL TABLETS IP 650 mg", "paracetamol"),
    ]
    for raw_text, expected in cases:
        hit = match_strip_from_ocr([OCRLine(text=raw_text, confidence=55.0, bbox=(0, 0, 100, 30))])
        assert hit is not None, f"No match for: {raw_text}"
        hay = f"{hit['brand_name']} {hit['active_salt']}".lower()
        assert expected in hay, f"Got {hit['brand_name']} / {hit['active_salt']} for {raw_text}"
        assert len(hit["side_effects"]) >= 2, f"Expected real side effects for {raw_text}, got {hit['side_effects']}"
        assert "no common side effects" not in " ".join(hit["side_effects"]).lower()

    # Ensure real Amaryl 1mg side effects are properly listed with parenthetical label
    amaryl = match_strip_from_ocr([OCRLine(text="Amaryl 1mg Tablet", confidence=95.0, bbox=(0, 0, 100, 30))])
    assert amaryl is not None and len(amaryl["side_effects"]) >= 4, f"Got {amaryl}"
    assert any("hypoglycemia" in s.lower() and "(" in s for s in amaryl["side_effects"]), amaryl["side_effects"]

    # Ensure hyphenated combo brand PAN-D matches Pantoprazole + Domperidone
    pand = match_strip_from_ocr([OCRLine(text="PAN-D PANTOPRAZOLE DOMPERIDONE CAPSULES ALKEM", confidence=90.0, bbox=(0, 0, 100, 30))])
    assert pand is not None, "No match for PAN-D"
    assert "pan-d" in pand["brand_name"].lower(), pand
    assert "pantoprazole" in pand["active_salt"].lower() and "domperidone" in pand["active_salt"].lower(), pand


def test_below_70_never_guesses_medicine_name():
    import numpy as np

    blank = np.full((300, 300, 3), 240, dtype=np.uint8)
    weak_lines = [OCRLine(text="xzq 99 blurry?", confidence=25.0, bbox=(0, 0, 100, 30))]
    det = detect_real_strip(blank, weak_lines)
    assert det.recognized is False
    assert det.brand_name == ""
    assert det.confidence < 70.0


def test_medicine_typeahead_suggestions():
    cal = search_medicine_suggestions("calp", limit=5)
    assert any("calpol" in s["name"].lower() for s in cal), cal
    tel = search_medicine_suggestions("telm 40", limit=5)
    assert any("telma 40" in s["name"].lower() and s["strength"] == "40 mg" for s in tel), tel
    assert search_medicine_suggestions("a") == []
