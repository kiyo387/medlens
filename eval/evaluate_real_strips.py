"""Evaluate Visual-only, Real-Strip OCR-only, and Hybrid Fusion on unseen real strip photos."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocr_engine import extract_ocr_lines_auto_rotate
from src.preprocess import preprocess_image
from src.strip_detector import detect_real_strip, match_strip_from_ocr, predict_strip_visual


def run_eval() -> dict:
    splits = json.loads((ROOT / "dataset" / "splits.json").read_text(encoding="utf-8"))
    val_items = splits["val"]
    t0 = time.perf_counter()

    vis_top1 = vis_top3 = ocr_top1 = hyb_top1 = 0
    rows = []

    for item in val_items:
        img_bytes = (ROOT / item["path"]).read_bytes()
        prep = preprocess_image(img_bytes)
        true_brand = item["brand_family"].upper()

        # Visual-only
        vis = predict_strip_visual(prep.original_rgb, top_k=3)
        v_brands = [v["brand_family"].upper() for v in vis]
        v1 = bool(v_brands and v_brands[0] == true_brand)
        v3 = true_brand in v_brands
        vis_top1 += int(v1)
        vis_top3 += int(v3)

        # OCR-only
        ocr_lines, _, _ = extract_ocr_lines_auto_rotate(prep)
        ocr_hit = match_strip_from_ocr(ocr_lines)
        o_brand = ocr_hit["brand_family"].upper() if ocr_hit else ""
        o1 = o_brand == true_brand
        ocr_top1 += int(o1)

        # Hybrid fusion
        det = detect_real_strip(prep.original_rgb, ocr_lines)
        h1 = det.brand_family.upper() == true_brand
        hyb_top1 += int(h1)

        rows.append({
            "file": item["path"],
            "true_brand": true_brand,
            "visual_pred": v_brands[0] if v_brands else "",
            "visual_conf": vis[0]["confidence_pct"] if vis else 0.0,
            "ocr_pred": o_brand,
            "ocr_score": ocr_hit["score"] if ocr_hit else 0.0,
            "hybrid_pred": det.brand_family.upper(),
            "hybrid_source": det.source,
            "hybrid_conf": det.confidence,
            "correct_hybrid": h1,
        })

    n = max(len(val_items), 1)
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "n_unseen_real_strips": len(val_items),
        "n_classes": len(splits["classes"]),
        "elapsed_seconds": elapsed,
        "visual_only_top1_pct": round(100.0 * vis_top1 / n, 1),
        "visual_only_top3_pct": round(100.0 * vis_top3 / n, 1),
        "ocr_only_top1_pct": round(100.0 * ocr_top1 / n, 1),
        "hybrid_fusion_top1_pct": round(100.0 * hyb_top1 / n, 1),
        "details": rows,
    }
    out_path = ROOT / "eval" / "real_strip_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== REAL INDIAN STRIP BENCHMARK (n = {len(val_items)} unseen photos, {len(splits['classes'])} classes) ===")
    print(f"Visual Model Only (EfficientNet-B0) : Top-1 = {summary['visual_only_top1_pct']}% | Top-3 = {summary['visual_only_top3_pct']}%")
    print(f"OCR + 7.9k Catalog Only             : Top-1 = {summary['ocr_only_top1_pct']}%")
    print(f"Hybrid Fusion (OCR + Vision Model)  : Top-1 = {summary['hybrid_fusion_top1_pct']}%")
    print(f"Elapsed: {elapsed}s -> {out_path}")
    return summary


if __name__ == "__main__":
    run_eval()
