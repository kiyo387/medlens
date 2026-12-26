"""Generate realistic printed prescription, blister strip, and carton test images + ground truth."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
BENCH_DIR = ROOT / "eval" / "benchmark_images"

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
]


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    prefs = []
    if mono:
        prefs = [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf"]
    elif bold:
        prefs = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
    else:
        prefs = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    for p in prefs + FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _render_card(
    lines: list[str],
    title: str = "",
    style: str = "rx",
    width: int = 1280,
    font_size: int = 34,
    seed: int = 42,
) -> Image.Image:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    line_gap = int(font_size * 1.95)
    top_pad = 130 if title else 75
    height = max(360, top_pad + len(lines) * line_gap + 80)

    if style == "foil":
        # Metallic silver-gray blister foil gradient with subtle brushed noise.
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        grad = 198 + 26 * np.sin(xx * 3.1 + yy * 1.4) + 12 * np.cos(yy * 5.2)
        noise = np_rng.normal(0, 3.2, (height, width))
        base = np.clip(grad + noise, 155, 240).astype(np.uint8)
        arr = np.stack([base, base, np.clip(base - 2, 0, 255)], axis=-1)
        img = Image.fromarray(arr, mode="RGB")
        text_color = (24, 28, 32)
        accent_color = (15, 110, 101)
    elif style == "carton":
        img = Image.new("RGB", (width, height), (252, 250, 244))
        draw_bg = ImageDraw.Draw(img)
        draw_bg.rectangle([0, 0, width, 24], fill=(15, 110, 101))
        draw_bg.rectangle([28, 42, width - 28, height - 28], outline=(200, 198, 188), width=3)
        text_color = (20, 24, 24)
        accent_color = (15, 110, 101)
    elif style == "glare":
        img = Image.new("RGB", (width, height), (235, 232, 224))
        text_color = (34, 34, 36)
        accent_color = (184, 83, 14)
    else:
        img = Image.new("RGB", (width, height), (252, 252, 250))
        text_color = (20, 24, 24)
        accent_color = (15, 110, 101)

    draw = ImageDraw.Draw(img)
    y_cursor = 52
    if title:
        f_title = _load_font(26, bold=True, mono=(style == "rx"))
        draw.text((64, y_cursor), title, fill=accent_color, font=f_title)
        draw.line([(64, y_cursor + 44), (width - 64, y_cursor + 44)], fill=(208, 212, 210), width=2)
        y_cursor += 78

    font = _load_font(font_size, bold=(style == "foil"), mono=(style == "rx" and len(lines) <= 4))
    for ln in lines:
        draw.text((64, y_cursor), ln, fill=text_color, font=font)
        y_cursor += line_gap

    if style == "glare":
        # Add realistic uneven lighting gradient + soft blur to trigger human-in-the-loop review on tough words.
        arr = np.array(img, dtype=np.float32)
        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        spot = 38.0 * np.exp(-((xx - 0.72) ** 2 + (yy - 0.45) ** 2) / 0.08)
        shade = -22.0 * np.exp(-((xx - 0.15) ** 2 + (yy - 0.65) ** 2) / 0.18)
        arr = np.clip(arr + spot[..., None] + shade[..., None], 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.8))
    elif style == "foil":
        # Very light blur simulating phone camera focus over flat foil
        arr = np.array(img)
        if rng.random() > 0.5:
            arr = cv2.GaussianBlur(arr, (3, 3), 0.4)
        img = Image.fromarray(arr, mode="RGB")

    return img


def generate_demo_samples() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    demos: list[dict[str, Any]] = [
        {
            "filename": "01_slide1_strip_shorthand.png",
            "label": "Slide 1 — Printed Strip Shorthand",
            "description": "Exact Slide 1 blister-strip example with Latin codes and metadata.",
            "style": "rx",
            "title": "PRINTED BLISTER STRIP · CLINICAL SHORTHAND",
            "lines": [
                "Tab. Telmisartan 40mg OD AC | Tab. Metformin 500mg BD PC",
                "Tab. Atorvastatin 10mg HS | Dispense 30 tabs | Mfg 04/26",
            ],
            "font_size": 30,
        },
        {
            "filename": "02_slide4_daily_rx.png",
            "label": "Slide 4 — Full 4-Slot Senior Rx",
            "description": "Six chronic medicines spanning Morning, Afternoon, Night, and Bedtime.",
            "style": "rx",
            "title": "CLINIC PRESCRIPTION · DAILY REGIMEN",
            "lines": [
                "Tab. Telmisartan 40mg OD AC",
                "Tab. Pantoprazole 40mg OD AC",
                "Tab. Metformin 500mg BD PC",
                "Tab. Calcium D3 0-1-0 PC",
                "Tab. Glimepiride 1mg 0-0-1 AC",
                "Tab. Atorvastatin 10mg HS",
            ],
            "font_size": 34,
        },
        {
            "filename": "03_flat_blister_foil.png",
            "label": "Flat Metallic Blister Foil",
            "description": "Brushed silver foil simulation with glare reduction preprocessing.",
            "style": "foil",
            "title": "CARDIAC BLISTER FOIL PRINT",
            "lines": [
                "Tab. Ecosprin 75mg OD PC",
                "Tab. Amlodipine 5mg OD PC",
                "Tab. Rosuvastatin 10mg HS",
            ],
            "font_size": 36,
        },
        {
            "filename": "04_sos_safety_rx.png",
            "label": "SOS Safety Isolation Rx",
            "description": "Separates Domperidone SOS rescue tablets from daily routine medicines.",
            "style": "carton",
            "title": "OUTPATIENT PRESCRIPTION · WITH SOS MEDICINE",
            "lines": [
                "Tab. Pantoprazole 40mg OD AC",
                "Tab. Paracetamol 650mg TDS PC",
                "Tab. Domperidone 10mg SOS",
            ],
            "font_size": 35,
        },
        {
            "filename": "05_low_light_glare_review.png",
            "label": "Glare & Low-Confidence Review Gate",
            "description": "Triggers the Human-in-the-Loop verification prompt with cropped strip view.",
            "style": "glare",
            "title": "VARIED LIGHTING STRIP · OCR REPAIR DEMO",
            "lines": [
                "Tab. Metf0rmin 500mg BD PC",
                "Tab. Glimepiride 1mg OD AC",
                "Tab. Xyzzymab 25mg BD PC",
            ],
            "font_size": 34,
        },
        {
            "filename": "06_outer_carton_label.png",
            "label": "Outer Carton Label (1-0-1 Notation)",
            "description": "Numeric dosing patterns parsed deterministically into time slots.",
            "style": "carton",
            "title": "PHARMACY OUTER CARTON LABEL",
            "lines": [
                "Cap. Omeprazole 20mg 1-0-0 AC",
                "Tab. Azithromycin 500mg 1-0-0 PC",
                "Tab. Paracetamol 500mg 1-1-1 PC",
            ],
            "font_size": 34,
        },
    ]

    manifest = []
    for i, item in enumerate(demos):
        img = _render_card(
            lines=item["lines"],
            title=item["title"],
            style=item["style"],
            font_size=item["font_size"],
            seed=100 + i,
        )
        out_path = SAMPLES_DIR / item["filename"]
        img.save(out_path)
        manifest.append(
            {
                "filename": item["filename"],
                "label": item["label"],
                "description": item["description"],
                "source_style": item["style"],
                "expected_lines": item["lines"],
            }
        )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def generate_benchmark_set() -> None:
    """Create a 24-image benchmark set matching Slide 6 source mix (Rx 40%, Foil 30%, Carton 18%, Varied 12%)."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    for old in BENCH_DIR.glob("*.png"):
        old.unlink()

    # Exact category distribution: 10 Rx (~42%), 7 Foil (~29%), 4 Carton (~17%), 3 Varied (~12%) = 24 images
    cases = [
        # --- Printed clinic Rx (10) ---
        ("rx", [{"drug": "Telmisartan", "strength": "40 mg", "freq": "OD", "meal": "AC", "line": "Tab. Telmisartan 40mg OD AC"}]),
        ("rx", [{"drug": "Metformin", "strength": "500 mg", "freq": "BD", "meal": "PC", "line": "Tab. Metformin 500mg BD PC"}]),
        ("rx", [{"drug": "Atorvastatin", "strength": "10 mg", "freq": "HS", "meal": "", "line": "Tab. Atorvastatin 10mg HS"}]),
        ("rx", [
            {"drug": "Pantoprazole", "strength": "40 mg", "freq": "OD", "meal": "AC", "line": "Tab. Pantoprazole 40mg OD AC"},
            {"drug": "Glimepiride", "strength": "1 mg", "freq": "OD", "meal": "AC", "line": "Tab. Glimepiride 1mg OD AC"},
        ]),
        ("rx", [
            {"drug": "Amlodipine", "strength": "5 mg", "freq": "OD", "meal": "PC", "line": "Tab. Amlodipine 5mg OD PC"},
            {"drug": "Ecosprin", "strength": "75 mg", "freq": "OD", "meal": "PC", "line": "Tab. Ecosprin 75mg OD PC"},
        ]),
        ("rx", [{"drug": "Paracetamol", "strength": "650 mg", "freq": "TDS", "meal": "PC", "line": "Tab. Paracetamol 650mg TDS PC"}]),
        ("rx", [{"drug": "Domperidone", "strength": "10 mg", "freq": "SOS", "meal": "", "line": "Tab. Domperidone 10mg SOS"}]),
        ("rx", [
            {"drug": "Losartan", "strength": "50 mg", "freq": "OD", "meal": "PC", "line": "Tab. Losartan 50mg OD PC"},
            {"drug": "Rosuvastatin", "strength": "20 mg", "freq": "HS", "meal": "", "line": "Tab. Rosuvastatin 20mg HS"},
        ]),
        ("rx", [{"drug": "Omeprazole", "strength": "20 mg", "freq": "OD", "meal": "AC", "line": "Cap. Omeprazole 20mg OD AC"}]),
        ("rx", [{"drug": "Clopidogrel", "strength": "75 mg", "freq": "OD", "meal": "PC", "line": "Tab. Clopidogrel 75mg OD PC"}]),
        # --- Flat blister foil (7) ---
        ("foil", [{"drug": "Telmisartan", "strength": "40 mg", "freq": "OD", "meal": "AC", "line": "Tab. Telmisartan 40mg OD AC"}]),
        ("foil", [{"drug": "Metformin", "strength": "500 mg", "freq": "BD", "meal": "PC", "line": "Tab. Metformin 500mg BD PC"}]),
        ("foil", [{"drug": "Atenolol", "strength": "50 mg", "freq": "OD", "meal": "PC", "line": "Tab. Atenolol 50mg OD PC"}]),
        ("foil", [{"drug": "Ramipril", "strength": "5 mg", "freq": "OD", "meal": "PC", "line": "Tab. Ramipril 5mg OD PC"}]),
        ("foil", [{"drug": "Gliclazide", "strength": "60 mg", "freq": "OD", "meal": "AC", "line": "Tab. Gliclazide 60mg OD AC"}]),
        ("foil", [{"drug": "Sitagliptin", "strength": "100 mg", "freq": "OD", "meal": "PC", "line": "Tab. Sitagliptin 100mg OD PC"}]),
        ("foil", [{"drug": "Rabeprazole", "strength": "20 mg", "freq": "OD", "meal": "AC", "line": "Tab. Rabeprazole 20mg OD AC"}]),
        # --- Outer carton / label (4) ---
        ("carton", [{"drug": "Azithromycin", "strength": "500 mg", "freq": "OD", "meal": "PC", "line": "Tab. Azithromycin 500mg 1-0-0 PC"}]),
        ("carton", [{"drug": "Cefixime", "strength": "200 mg", "freq": "BD", "meal": "PC", "line": "Tab. Cefixime 200mg 1-0-1 PC"}]),
        ("carton", [{"drug": "Amoxicillin", "strength": "500 mg", "freq": "TDS", "meal": "PC", "line": "Cap. Amoxicillin 500mg 1-1-1 PC"}]),
        ("carton", [{"drug": "Vitamin C", "strength": "500 mg", "freq": "OD", "meal": "PC", "line": "Tab. Vitamin C 500mg OD PC"}]),
        # --- Varied lighting shot (3) ---
        ("glare", [{"drug": "Metformin", "strength": "500 mg", "freq": "BD", "meal": "PC", "line": "Tab. Metf0rmin 500mg BD PC"}]),
        ("glare", [{"drug": "Atorvastatin", "strength": "10 mg", "freq": "HS", "meal": "", "line": "Tab. At0rvastatin 10mg HS"}]),
        ("glare", [{"drug": "Pantoprazole", "strength": "40 mg", "freq": "OD", "meal": "AC", "line": "Tab. Pantoprazole 40mg OD AC"}]),
    ]

    gt = []
    for idx, (style, meds) in enumerate(cases, start=1):
        fname = f"bench_{idx:02d}_{style}.png"
        lines = [m["line"] for m in meds]
        title = {
            "rx": "CLINIC PRESCRIPTION",
            "foil": "BLISTER STRIP PRINT",
            "carton": "PHARMACY OUTER CARTON",
            "glare": "VARIED LIGHTING CAPTURE",
        }[style]
        img = _render_card(lines=lines, title=title, style=style, font_size=36, seed=500 + idx)
        img.save(BENCH_DIR / fname)
        # Canonical text uses true drug spelling (for measuring raw OCR vs post-CSV repair)
        canonical_lines = [
            m["line"].replace("Metf0rmin", "Metformin").replace("At0rvastatin", "Atorvastatin")
            for m in meds
        ]
        gt.append(
            {
                "filename": fname,
                "source_type": style,
                "raw_rendered_lines": lines,
                "expected_text": " ".join(canonical_lines),
                "expected_drugs": [
                    {
                        "drug": m["drug"],
                        "strength": m["strength"],
                        "freq": m["freq"],
                        "meal": m["meal"],
                    }
                    for m in meds
                ],
            }
        )

    (ROOT / "eval" / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    generate_demo_samples()
    generate_benchmark_set()
    print(f"Generated demo samples in {SAMPLES_DIR} and 24 benchmark images in {BENCH_DIR}.")
