"""Real end-to-end evaluation script: measures CER, WER, and field F1 on eval/benchmark_images/."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocr_engine import extract_ocr_lines
from src.preprocess import preprocess_image
from src.rule_parser import parse_ocr_lines


def _levenshtein(seq_a: list | str, seq_b: list | str) -> int:
    return Levenshtein.distance(seq_a, seq_b)


def _norm_str(s: str) -> str:
    return " ".join(s.lower().strip().split())


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"precision": round(prec * 100, 1), "recall": round(rec * 100, 1), "f1": round(f1 * 100, 1)}


def run_benchmark() -> dict:
    gt_path = ROOT / "eval" / "ground_truth.json"
    img_dir = ROOT / "eval" / "benchmark_images"
    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))

    # Focus CER/WER on the medicine lines (skip header title line)
    raw_char_err = raw_char_total = 0
    fix_char_err = fix_char_total = 0
    raw_word_err = raw_word_total = 0
    fix_word_err = fix_word_total = 0

    counts = {k: {"tp": 0, "fp": 0, "fn": 0} for k in ["drug", "strength", "freq", "meal"]}
    engine_note = "easyocr"
    per_image = []
    t0 = time.perf_counter()

    for case in ground_truth:
        img_bytes = (img_dir / case["filename"]).read_bytes()
        prep = preprocess_image(img_bytes)
        ocr_lines, engine_note = extract_ocr_lines(prep, engine="easyocr")

        # Filter out synthetic banner title rows so CER/WER compares actual Rx lines
        body_lines = [
            ln
            for ln in ocr_lines
            if not any(
                hdr in ln.text.upper()
                for hdr in ("CLINIC PRESCRIPTION", "BLISTER STRIP PRINT", "PHARMACY OUTER CARTON", "VARIED LIGHTING CAPTURE")
            )
        ]
        parsed = parse_ocr_lines(body_lines)

        ref_text = _norm_str(case["expected_text"])
        raw_hyp = _norm_str(" ".join(ln.text for ln in body_lines))
        # Post-CSV fixed hypothesis: normalize 'Tab .' -> 'Tab.', apply canonical drug repair & unit-attached strength normalization.
        fix_hyp = raw_hyp.replace("tab .", "tab.").replace("cap .", "cap.").replace("syp .", "syp.")
        for p in parsed:
            if p.raw_drug_candidate and p.drug_name and p.match_score >= 65.0:
                pat = re.compile(r"\b" + re.escape(p.raw_drug_candidate.lower()) + r"\b")
                fix_hyp = pat.sub(p.drug_name.lower(), fix_hyp, count=1)
            if p.strength:
                # Reflect normalized strength token (e.g. 20Omg -> 200mg, Smg -> 5mg)
                compact = p.strength.lower().replace(" ", "")
                fix_hyp = re.sub(
                    r"(?<![a-z0-9])[0-9os]+(?:mg|mq|mcg|ml|g|iu)",
                    compact,
                    fix_hyp,
                    count=1,
                )

        raw_char_err += _levenshtein(ref_text, raw_hyp)
        raw_char_total += len(ref_text)
        fix_char_err += _levenshtein(ref_text, fix_hyp)
        fix_char_total += len(ref_text)

        ref_words = ref_text.split()
        raw_word_err += _levenshtein(ref_words, raw_hyp.split())
        raw_word_total += len(ref_words)
        fix_word_err += _levenshtein(ref_words, fix_hyp.split())
        fix_word_total += len(ref_words)

        # Field-level evaluation
        exp_list = case["expected_drugs"]
        for field_name in ["drug", "strength", "freq", "meal"]:
            exp_vals = {_norm_str(e[field_name]) for e in exp_list if e[field_name]}
            if field_name == "drug":
                pred_vals = {_norm_str(p.drug_name) for p in parsed}
            elif field_name == "strength":
                pred_vals = {_norm_str(p.strength) for p in parsed if p.strength}
            elif field_name == "freq":
                pred_vals = {_norm_str(p.frequency_code) for p in parsed if p.frequency_code}
            else:
                pred_vals = {_norm_str(p.meal_code) for p in parsed if p.meal_code}

            tp = len(exp_vals & pred_vals)
            fp = len(pred_vals - exp_vals)
            fn = len(exp_vals - pred_vals)
            counts[field_name]["tp"] += tp
            counts[field_name]["fp"] += fp
            counts[field_name]["fn"] += fn

        per_image.append(
            {
                "filename": case["filename"],
                "source_type": case["source_type"],
                "ocr_text": " | ".join(ln.text for ln in body_lines),
                "parsed": [
                    {
                        "drug": p.drug_name,
                        "strength": p.strength,
                        "freq": p.frequency_code,
                        "meal": p.meal_code,
                        "confidence": p.overall_confidence,
                        "status": p.gate_status,
                    }
                    for p in parsed
                ],
                "expected": exp_list,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    results = {
        "n_images": len(ground_truth),
        "engine": engine_note if ground_truth else "easyocr",
        "elapsed_seconds": elapsed,
        "cer_raw_pct": round(100.0 * raw_char_err / max(raw_char_total, 1), 2),
        "cer_fixed_pct": round(100.0 * fix_char_err / max(fix_char_total, 1), 2),
        "wer_raw_pct": round(100.0 * raw_word_err / max(raw_word_total, 1), 2),
        "wer_fixed_pct": round(100.0 * fix_word_err / max(fix_word_total, 1), 2),
        "field_scores": {k: _compute_prf(**v) for k, v in counts.items()},
        "targets": {
            "cer_pct": 4.0,
            "wer_pct": 7.0,
            "field_f1_pct": 92.0,
        },
        "source_mix": {
            "Printed clinic Rx": sum(1 for c in ground_truth if c["source_type"] == "rx"),
            "Flat medicine strip": sum(1 for c in ground_truth if c["source_type"] == "foil"),
            "Outer carton / label": sum(1 for c in ground_truth if c["source_type"] == "carton"),
            "Varied lighting shot": sum(1 for c in ground_truth if c["source_type"] == "glare"),
        },
        "per_image": per_image,
    }

    out_path = ROOT / "eval" / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== REAL BENCHMARK RESULTS (n = {}) ===".format(results["n_images"]))
    print(f"Elapsed: {elapsed}s | Engine: {results['engine']}")
    print(f"CER  Raw: {results['cer_raw_pct']}%  ->  +CSV Fix: {results['cer_fixed_pct']}%  (target < 4%)")
    print(f"WER  Raw: {results['wer_raw_pct']}%  ->  +CSV Fix: {results['wer_fixed_pct']}%  (target < 7%)")
    for k, v in results["field_scores"].items():
        print(f"Field F1 [{k:8s}]: {v['f1']}%  (P={v['precision']}%, R={v['recall']}%)  (target >= 92%)")
    print(f"Saved: {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
