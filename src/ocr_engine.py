"""Stage 03 — Printed-text OCR via RapidOCR (PP-OCRv4 ONNX) with EasyOCR fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import statistics
from typing import Any

import cv2
import numpy as np

from src.preprocess import PreprocessResult


@dataclass
class OCRLine:
    text: str
    confidence: float  # 0.0 – 100.0
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in resized image coordinates
    tokens: list[dict[str, Any]] = field(default_factory=list)


@lru_cache(maxsize=1)
def get_rapidocr_engine() -> Any:
    """Load and cache the PP-OCRv4 RapidOCR ONNX engine once."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def get_easyocr_reader() -> Any:
    """Load and cache the English EasyOCR reader with safe GPU fallback."""
    import easyocr

    use_gpu = False
    try:
        import torch

        use_gpu = torch.cuda.is_available()
    except Exception:
        use_gpu = False

    if use_gpu:
        try:
            return easyocr.Reader(["en"], gpu=True, verbose=False)
        except Exception:
            pass
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _poly_to_rect(poly: list[list[float]]) -> tuple[int, int, int, int]:
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    return round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))


def group_detections_into_lines(raw_results: list[tuple]) -> list[OCRLine]:
    """Merge word/phrase boxes on the same visual row into ordered OCRLine items."""
    items: list[dict[str, Any]] = []
    for entry in raw_results:
        if len(entry) < 3:
            continue
        poly, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text:
            continue
        x1, y1, x2, y2 = _poly_to_rect(poly)
        items.append(
            {
                "text": text,
                "confidence": max(0.0, min(100.0, conf * 100.0)),
                "bbox": (x1, y1, x2, y2),
                "y_mid": (y1 + y2) / 2.0,
                "height": max(1, y2 - y1),
            }
        )

    if not items:
        return []

    median_h = statistics.median(it["height"] for it in items)
    row_threshold = max(12.0, 0.65 * median_h)

    items.sort(key=lambda it: (it["y_mid"], it["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    for it in items:
        if not rows:
            rows.append([it])
            continue
        current_y = statistics.mean(tok["y_mid"] for tok in rows[-1])
        if abs(it["y_mid"] - current_y) <= row_threshold:
            rows[-1].append(it)
        else:
            rows.append([it])

    lines: list[OCRLine] = []
    for row in rows:
        row.sort(key=lambda tok: tok["bbox"][0])
        merged_text = " ".join(tok["text"] for tok in row)
        alnum_tokens = [tok for tok in row if any(ch.isalnum() for ch in tok["text"])]
        if alnum_tokens:
            total_len = sum(len(tok["text"]) for tok in alnum_tokens)
            weighted_mean = sum(tok["confidence"] * len(tok["text"]) for tok in alnum_tokens) / max(total_len, 1)
            long_confs = [tok["confidence"] for tok in alnum_tokens if len(tok["text"]) >= 4]
            min_long_conf = min(long_confs) if long_confs else weighted_mean
            line_conf = round(0.75 * weighted_mean + 0.25 * min_long_conf, 1)
        else:
            confs = [tok["confidence"] for tok in row]
            line_conf = round(statistics.mean(confs), 1)
        x1 = min(tok["bbox"][0] for tok in row)
        y1 = min(tok["bbox"][1] for tok in row)
        x2 = max(tok["bbox"][2] for tok in row)
        y2 = max(tok["bbox"][3] for tok in row)
        lines.append(
            OCRLine(
                text=merged_text,
                confidence=line_conf,
                bbox=(x1, y1, x2, y2),
                tokens=[
                    {"text": tok["text"], "confidence": round(tok["confidence"], 1), "bbox": tok["bbox"]}
                    for tok in row
                ],
            )
        )
    return lines


def _run_rapidocr(image: np.ndarray) -> list[OCRLine]:
    engine = get_rapidocr_engine()
    if image.ndim == 2:
        inp = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        inp = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    raw, _ = engine(inp)
    if not raw:
        return []
    formatted = [(item[0], item[1], float(item[2])) for item in raw]
    return group_detections_into_lines(formatted)


def _run_easyocr(image: np.ndarray) -> list[OCRLine]:
    reader = get_easyocr_reader()
    raw = reader.readtext(
        image,
        detail=1,
        paragraph=False,
        contrast_ths=0.1,
        adjust_contrast=0.5,
        text_threshold=0.6,
        low_text=0.35,
        width_ths=0.7,
    )
    return group_detections_into_lines(raw)


def _score_lines(lines: list[OCRLine]) -> float:
    if not lines:
        return 0.0
    word_chars = sum(
        len(tok)
        for ln in lines
        for tok in ln.text.split()
        if len(tok) >= 3 and any(c.isalpha() for c in tok)
    )
    avg_conf = statistics.mean(ln.confidence for ln in lines)
    return avg_conf * (1.0 if word_chars >= 8 else 0.25) + min(word_chars, 160) * 0.6


def _word_char_count(lines: list[OCRLine]) -> int:
    return sum(
        len(tok)
        for ln in lines
        for tok in ln.text.split()
        if len(tok) >= 3 and any(c.isalpha() for c in tok)
    )


def extract_ocr_lines(prep: PreprocessResult, engine: str = "auto") -> tuple[list[OCRLine], str]:
    """Run printed-text OCR; returns (lines, engine_used_note)."""
    if engine == "easyocr":
        lines_enh = _run_easyocr(prep.enhanced_gray)
        avg_enh = statistics.mean(ln.confidence for ln in lines_enh) if lines_enh else 0.0
        if not lines_enh or avg_enh < 70.0:
            best_lines, best_score = lines_enh, _score_lines(lines_enh)
            for alt_img in (prep.resized_rgb, 255 - prep.enhanced_gray):
                cand = _run_easyocr(alt_img)
                sc = _score_lines(cand)
                if sc > best_score:
                    best_lines, best_score = cand, sc
            return best_lines, "easyocr"
        return lines_enh, "easyocr"

    # Primary high-accuracy mode: RapidOCR (PP-OCRv4 ONNX)
    try:
        lines_rgb = _run_rapidocr(prep.resized_rgb)
        best_lines, best_score = lines_rgb, _score_lines(lines_rgb)
        avg_rgb = statistics.mean(ln.confidence for ln in lines_rgb) if lines_rgb else 0.0

        # Also test CLAHE-enhanced & inverted grayscale (white-on-dark foil) when initial pass is weak
        if not lines_rgb or avg_rgb < 80.0 or _word_char_count(lines_rgb) < 20:
            for alt_img in (prep.enhanced_gray, 255 - prep.enhanced_gray):
                cand = _run_rapidocr(alt_img)
                sc = _score_lines(cand)
                if sc > best_score:
                    best_lines, best_score = cand, sc

        # Last-resort fallback to EasyOCR if PP-OCRv4 still found very little readable text
        if _word_char_count(best_lines) < 12:
            easy_lines = _run_easyocr(prep.resized_rgb)
            if _score_lines(easy_lines) > best_score:
                return easy_lines, "easyocr (fallback)"
        return best_lines, "rapidocr-ppocrv4"
    except Exception:
        # Graceful fallback if ONNX runtime is unavailable
        lines_enh = _run_easyocr(prep.enhanced_gray)
        return lines_enh, "easyocr (fallback)"


def extract_ocr_lines_auto_rotate(prep: PreprocessResult, engine: str = "auto") -> tuple[list[OCRLine], str, int]:
    """Run OCR upright; if text is sparse or weak, test 90°, 270°, and 180° rotated orientations."""
    lines, note = extract_ocr_lines(prep, engine=engine)
    word_chars = _word_char_count(lines)
    avg_conf = statistics.mean(ln.confidence for ln in lines) if lines else 0.0
    if word_chars >= 14 and avg_conf >= 55.0:
        return lines, note, 0

    use_rapid = note.startswith("rapidocr")
    runner = _run_rapidocr if use_rapid else _run_easyocr
    base_img = prep.resized_rgb if use_rapid else prep.enhanced_gray

    best_lines, best_angle, best_score = lines, 0, _score_lines(lines)
    for angle, code in [
        (90, cv2.ROTATE_90_CLOCKWISE),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        (180, cv2.ROTATE_180),
    ]:
        rot_img = cv2.rotate(base_img, code)
        cand = runner(rot_img)
        sc = _score_lines(cand)
        if sc > best_score:
            best_lines, best_angle, best_score = cand, angle, sc
    return best_lines, note, best_angle
