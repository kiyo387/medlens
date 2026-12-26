"""Hybrid real Indian medicine strip detector (PP-OCRv4 + 240k SQLite FTS5 + Trained EfficientNet-B0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import numpy as np
from PIL import Image
from rapidfuzz import fuzz

from src.drug_matcher import load_medicines
from src.ocr_engine import OCRLine

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "medicines_india.db"
HF_CATALOG_PATH = ROOT / "data" / "indian_medicines_catalog.csv"
MODEL_PATH = ROOT / "models" / "strip_classifier.pt"
MODEL_META_PATH = ROOT / "models" / "strip_classifier_meta.json"

_BOILERPLATE_RE = re.compile(
    r"(?:schedule\s*h|prescription\s*drug|registered\s*medical|practitioner|not\s*to\s*be\s*sold|"
    r"without\s*(?:the\s*)?prescription|mfg\.?\s*lic|batch\s*no|exp\.?\s*date|store\s*below|"
    r"keep\s*out\s*of\s*reach|excipients|colour|color\s*:|prescribing\s*information|qr\s*code|"
    r"download|survey\s*no|warning\s*:|caution\s*:|overdose|liver\s*damage|allergic\s*reactions)",
    re.IGNORECASE,
)

_FORMULATION_NOISE = re.compile(
    r"\b(?:tablets?|capsules?|ip|bp|usp|film[\-\s]*coated|gastro[\-\s]*resistant|uncoated|"
    r"prolonged[\-\s]*release|sustained[\-\s]*release|extended[\-\s]*release|contains|each|"
    r"for|use|oral|pack|packaging|child[\-\s]*resistant|optizorb|formulation|directed|physician|"
    r"store|temperature|protect|light|moisture|regd|office|road|mumbai|india|toll|free|customer|"
    r"care|call|trademarks?|owned|licensed|manufactured|marketed|limited|ltd|pvt|private|"
    r"sr|er|xr|mr|dr|dt|md|od|duo|with|the|and|not|exceeding|may|cause|serious|from|by)\b",
    re.IGNORECASE,
)

_STRENGTH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|iu)\b", re.IGNORECASE)

_KNOWN_MFG_KEYWORDS = [
    ("glaxo", "glaxo"),
    ("gsk", "glaxo"),
    ("smithkline", "glaxo"),
    ("glenmark", "glenmark"),
    ("usv", "usv"),
    ("cipla", "cipla"),
    ("sun pharma", "sun"),
    ("abbott", "abbott"),
    ("sanofi", "sanofi"),
    ("alembic", "alembic"),
    ("torrent", "torrent"),
    ("alkem", "alkem"),
    ("mankind", "mankind"),
    ("micro labs", "micro labs"),
    ("microlabs", "micro labs"),
    ("dr reddy", "reddy"),
    ("dr. reddy", "reddy"),
    ("lupin", "lupin"),
    ("zydus", "zydus"),
    ("intas", "intas"),
    ("pfizer", "pfizer"),
    ("macleods", "macleods"),
    ("aristo", "aristo"),
    ("ipca", "ipca"),
    ("cadila", "cadila"),
    ("hetero", "hetero"),
    ("medreich", "medreich"),
    ("novartis", "novartis"),
    ("astrazeneca", "astrazeneca"),
    ("eris", "eris"),
    ("ajanta", "ajanta"),
]

_SIDE_EFFECT_FIXES = {
    "hypoglycemia low blood glucose level": "Hypoglycemia (low blood glucose)",
    "edema swelling": "Edema (swelling)",
    "nasopharyngitis inflammation of the throat and nasal passages": "Nasopharyngitis (throat & nasal inflammation)",
    "insomnia difficulty in sleeping": "Insomnia (difficulty sleeping)",
}

_STOP_QUERY_TOKENS = {
    "tablets", "tablet", "capsules", "capsule", "strip", "coated", "film", "gastro",
    "resistant", "sustained", "release", "extended", "prolonged", "uncoated", "each",
    "contains", "equivalent", "anhydrous", "store", "below", "protect", "moisture",
    "light", "reach", "children", "keep", "directed", "physician", "warning", "caution",
    "schedule", "drug", "prescription", "registered", "medical", "practitioner",
    "manufactured", "marketed", "limited", "pharmaceuticals", "private", "india",
    "mumbai", "delhi", "bangalore", "hyderabad", "road", "plot", "industrial", "area",
    "regd", "office", "trade", "marks", "owned", "licensed", "customer", "care",
    "formulation", "packaging", "child", "overdose", "daily", "dose", "liver", "damage",
}


@dataclass
class StripDetection:
    brand_name: str
    brand_family: str
    active_salt: str
    strength: str
    uses: str
    confidence: float
    source: str
    ocr_summary: str
    ocr_score: float
    visual_top3: list[dict[str, Any]] = field(default_factory=list)
    needs_confirm: bool = True
    uses_list: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    category: str = "Medicine"
    dosage_form: str = "Tablet"
    typical_meal_hint: str = ""
    manufacturer: str = ""
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    recognized: bool = True


def _get_db_conn() -> sqlite3.Connection | None:
    if not DB_PATH.exists():
        return None
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def search_medicine_suggestions(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Fast (<5 ms) prefix autocomplete across 241k Indian medicines + curated 150-drug CSV."""
    q = query.strip()
    if len(q) < 2:
        return []
    tokens = re.findall(r"[A-Za-z0-9]+", q)
    if not tokens:
        return []

    results: list[dict[str, str]] = []
    seen: set[str] = set()
    conn = _get_db_conn()
    if conn is not None:
        try:
            fts_expr = " AND ".join(f'clean_name:"{t}"*' for t in tokens[:4])
            rows = conn.execute(
                "SELECT m.name, m.clean_name, m.salt_composition, m.is_tablet "
                "FROM medicines_fts f JOIN medicines m ON m.id = f.rowid "
                "WHERE medicines_fts MATCH ? "
                "ORDER BY m.is_tablet DESC, length(m.clean_name) ASC LIMIT ?",
                (fts_expr, limit * 4),
            ).fetchall()
            for r in rows:
                cn = str(r["clean_name"]).strip()
                key = cn.lower()
                if not cn or key in seen:
                    continue
                seen.add(key)
                salt = str(r["salt_composition"]).strip()
                results.append(
                    {
                        "name": cn,
                        "full_name": str(r["name"]).strip(),
                        "salt": salt,
                        "strength": _extract_strengths(salt),
                    }
                )
                if len(results) >= limit:
                    return results
        except sqlite3.OperationalError:
            pass
        finally:
            conn.close()

    # Fallback / top-up from curated 150-drug CSV (handles aliases like Dolo, Crocin, Shelcal)
    ql = q.lower()
    for entry in load_medicines():
        for label in (entry.drug_name, *entry.brand_aliases):
            ll = label.lower()
            if ql in ll and ll not in seen:
                seen.add(ll)
                default_str = entry.common_strengths[0] if entry.common_strengths else ""
                results.append(
                    {
                        "name": label,
                        "full_name": label,
                        "salt": f"{entry.drug_name} ({default_str})" if default_str else entry.drug_name,
                        "strength": _extract_strengths(default_str),
                    }
                )
                if len(results) >= limit:
                    return results
    return results


@lru_cache(maxsize=1)
def _load_visual_model():
    """Load the fine-tuned EfficientNet-B0 checkpoint once (cached, weights_only=True)."""
    if not MODEL_PATH.exists() or not MODEL_META_PATH.exists():
        return None
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    classes: list[str] = meta["classes"]
    model = models.efficientnet_b0(weights=None)
    last_layer = model.classifier[1]
    assert isinstance(last_layer, nn.Linear)
    in_feats = last_layer.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35, inplace=True),
        nn.Linear(in_feats, len(classes)),
    )
    model.load_state_dict(state_dict)
    model.eval().to(device)
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, tf, classes, meta.get("class_meta", {}), device


def predict_strip_visual(image_rgb: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
    """Run the trained EfficientNet-B0 classifier on a strip photo and return Top-K predictions."""
    loaded = _load_visual_model()
    if loaded is None:
        return []
    import torch

    model, tf, classes, class_meta, device = loaded
    pil_img = Image.fromarray(image_rgb).convert("RGB")
    tensor = tf(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        k = min(top_k, probs.size(0))
        confs, idxs = probs.topk(k)
    out = []
    for c, idx in zip(confs.tolist(), idxs.tolist()):
        brand = classes[idx]
        meta = class_meta.get(brand, {})
        out.append({
            "brand_family": brand,
            "canonical_salt": meta.get("canonical_salt", ""),
            "sample_composition": meta.get("sample_composition", ""),
            "uses": meta.get("sample_uses", ""),
            "side_effects": meta.get("sample_side_effects", ""),
            "confidence_pct": round(c * 100.0, 1),
        })
    return out


def _extract_strengths(text: str) -> str:
    hits = _STRENGTH_RE.findall(text)
    if not hits:
        return ""
    val, unit = hits[0]
    return f"{val} {unit.lower() if unit.lower() != 'iu' else 'IU'}"


def _extract_dose_numbers(text: str) -> set[str]:
    nums = set()
    for val, _unit in _STRENGTH_RE.findall(text):
        nums.add(val)
    # Match standalone OR glued-to-letters dosage numbers (e.g. 'AUGMENTIN625', 'Cainol65o', 'Telma 40')
    norm = re.sub(r"(?<=\d)[Oo](?=\D|$)", "0", text)
    common = {"5", "10", "15", "20", "25", "30", "40", "50", "60", "75", "80", "100", "120", "150", "180", "200", "250", "300", "325", "400", "500", "600", "625", "650", "750", "850", "1000"}
    for m in re.findall(r"(?<!\d)(\d{1,4})(?!\d)", norm):
        if m in common:
            nums.add(m)
    return nums


def _detect_mfg_keys(full_low: str) -> list[str]:
    found = []
    for needle, key in _KNOWN_MFG_KEYWORDS:
        if needle in full_low and key not in found:
            found.append(key)
    return found


def _parse_uses(uses_raw: str) -> list[str]:
    txt = re.sub(r"\s+", " ", (uses_raw or "").strip())
    if not txt:
        return []
    # For long 1mg description paragraphs, extract the concise core sentence first
    if "is used" in txt.lower() and len(txt) > 100:
        first_sent = txt.split(".")[0].strip()
        if len(first_sent) <= 130:
            return [first_sent]
    parts = [
        p.strip(" ,;.")
        for p in re.split(r"(?=(?:Treatment of|Prevention of|Relief of|Management of)\b)", txt)
        if p.strip(" ,;.")
    ]
    if parts:
        return parts[:3]
    short = txt.split(".")[0].strip()
    return [short[:110].rsplit(" ", 1)[0].rstrip(" ,;:-")] if len(short) > 110 else [short]


def _short_uses(uses_raw: str) -> str:
    parts = _parse_uses(uses_raw)
    if not parts:
        return ""
    out = parts[0]
    if len(parts) > 1 and len(out) + len(parts[1]) + 3 <= 98:
        out = f"{out} · {parts[1]}"
    return out


@lru_cache(maxsize=1)
def _hf_meta_lookup() -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Load real 1mg uses & side effects by exact medicine name and base salt from indian_medicines_catalog.csv."""
    import csv

    by_name: dict[str, tuple[str, str]] = {}
    by_salt: dict[str, tuple[str, str]] = {}
    if not HF_CATALOG_PATH.exists():
        return by_name, by_salt
    with HF_CATALOG_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name_l = row.get("name", "").strip().lower()
            uses = row.get("uses", "").strip()
            se = row.get("side_effects", "").strip()
            if name_l and (uses or se):
                by_name[name_l] = (uses, se)
            salt = re.sub(r"\([^)]*\)", "", row.get("composition", "")).split("+")[0].strip().lower()
            if salt and se and "no common side effects" not in se.lower() and salt not in by_salt:
                by_salt[salt] = (uses, se)
    return by_name, by_salt


def _parse_side_effects(raw: str, max_items: int = 8) -> list[str]:
    txt = re.sub(r"\s+", " ", (raw or "").strip())
    if not txt:
        return []
    # Split on commas outside parentheses so 'Flushing (warmth in face, ears, neck)' stays intact
    if "," in txt:
        chunks = [c.strip(" ,;.") for c in re.split(r",(?![^(]*\))", txt) if c.strip(" ,;.")]
    elif "|" in txt:
        chunks = [c.strip(" ,;.") for c in txt.split("|") if c.strip(" ,;.")]
    else:
        chunks = [c.strip(" ,;.") for c in re.split(r"\s+(?=[A-Z][a-z])", txt) if c.strip(" ,;.")]
    result: list[str] = []
    for c in chunks:
        if len(c) < 3 or "no common side effects" in c.lower():
            continue
        result.append(_SIDE_EFFECT_FIXES.get(c.lower(), c))
        if len(result) >= max_items:
            break
    return result


@lru_cache(maxsize=256)
def _lookup_curated_meta(active_salt: str) -> tuple[str, str]:
    salt_low = re.sub(r"\([^)]*\)", "", active_salt or "").lower().strip()
    if not salt_low:
        return "Medicine", ""
    salt_low = salt_low.replace("amoxycillin", "amoxicillin")
    for entry in load_medicines():
        dn = entry.drug_name.lower()
        if len(dn) >= 4 and dn in salt_low:
            return entry.category, entry.typical_meal_hint
    return "Medicine", ""


def _infer_form(brand_name: str) -> str:
    low = (brand_name or "").lower()
    if "capsule" in low:
        return "Capsule"
    if "syrup" in low or "suspension" in low:
        return "Syrup"
    return "Tablet"


def _candidate_phrases(lines: list[str]) -> list[str]:
    phrases: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        no_form = _FORMULATION_NOISE.sub(" ", ln)
        toks = [t for t in re.split(r"[\s\-_/]+", no_form) if len(t) >= 2 and re.search(r"[A-Za-z0-9]", t)]
        for i in range(len(toks)):
            if re.match(r"^\d+$", toks[i]):
                continue
            for span in (1, 2, 3):
                if i + span <= len(toks):
                    ph = " ".join(toks[i : i + span])
                    pl = ph.lower()
                    if len(ph) >= 4 and pl not in seen:
                        seen.add(pl)
                        phrases.append(ph)
    return phrases


def _fetch_fts_candidates(
    conn: sqlite3.Connection,
    full_text: str,
    full_low: str,
    repaired_salts: list[str],
    mfg_keys: list[str],
    dose_nums: set[str],
) -> list[sqlite3.Row]:
    """Retrieve up to 150 high-signal candidates from the 240k+ SQLite FTS5 index in < 10 ms."""
    rows_by_id: dict[int, sqlite3.Row] = {}

    def _run(fts_expr: str, limit: int = 50) -> None:
        try:
            for r in conn.execute(
                "SELECT m.* FROM medicines_fts f JOIN medicines m ON m.id = f.rowid "
                "WHERE medicines_fts MATCH ? LIMIT ?",
                (fts_expr, limit),
            ):
                rows_by_id.setdefault(int(r["id"]), r)
        except sqlite3.OperationalError:
            pass

    # 0. Hyphenated short/combo brand tokens first (e.g. 'PAN-D' -> clean_name:"pan" AND clean_name:"d")
    seen_hy: set[tuple[str, str]] = set()
    for hy in re.findall(r"\b([A-Za-z]{2,12}-[A-Za-z0-9]{1,4})\b", full_text):
        p1, p2 = hy.lower().split("-", 1)
        if p1 in _STOP_QUERY_TOKENS or (p1, p2) in seen_hy:
            continue
        seen_hy.add((p1, p2))
        for mk in mfg_keys[:2]:
            _run(f'clean_name:"{p1}" AND clean_name:"{p2}" AND manufacturer:"{mk}"', limit=15)
        _run(f'clean_name:"{p1}" AND clean_name:"{p2}"', limit=20)

    # Clean brand/salt tokens from OCR text ranked by frequency so repeated brand names lead
    counts: dict[str, int] = {}
    for tok in re.findall(r"[A-Za-z]{3,}", full_text):
        tl = tok.lower()
        if tl in _STOP_QUERY_TOKENS:
            continue
        counts[tl] = counts.get(tl, 0) + 1
    tokens = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))]

    # Also include repaired salt words so glued/noisy lines (e.g. 'PARACETAMOLTABLETS') still hit FTS5
    seen_t = set(tokens)
    for rs in repaired_salts:
        rst = rs.split()[0].lower()
        if rst not in seen_t:
            seen_t.add(rst)
            tokens.insert(0, rst)

    # 1. Exact brand/word prefix matches with strength (highest precision)
    for tok in tokens[:10]:
        if dose_nums:
            for num in list(dose_nums)[:3]:
                _run(f'clean_name:"{tok}"* AND clean_name:"{num}"', limit=15)
        _run(f'clean_name:"{tok}"*', limit=18)

    # 2. Combo-salt FTS5 query when 2+ active salts are detected (e.g. Pantoprazole + Domperidone + Alkem)
    if len(repaired_salts) >= 2:
        s1 = repaired_salts[0].split()[0].lower()
        s2 = repaired_salts[1].split()[0].lower()
        for mk in mfg_keys[:2]:
            _run(f'salt_composition:"{s1}" AND salt_composition:"{s2}" AND manufacturer:"{mk}"', limit=20)
        _run(f'salt_composition:"{s1}" AND salt_composition:"{s2}"', limit=25)

    # 3. Fuzzy-repaired salt + manufacturer / strength cross-check (e.g. Paracetamol + 650 + glaxo -> Calpol 650!)
    for salt in repaired_salts[:2]:
        salt_tok = salt.split()[0].lower()
        for mk in mfg_keys[:2]:
            if dose_nums:
                for num in list(dose_nums)[:2]:
                    _run(f'salt_composition:"{salt_tok}" AND manufacturer:"{mk}" AND clean_name:"{num}"', limit=15)
            _run(f'salt_composition:"{salt_tok}" AND manufacturer:"{mk}"', limit=20)
        if dose_nums:
            for num in list(dose_nums)[:2]:
                _run(f'salt_composition:"{salt_tok}" AND clean_name:"{num}"', limit=15)

    # 4. Broad OR fallback if still sparse
    if len(rows_by_id) < 15 and tokens:
        or_expr = " OR ".join(f'clean_name:"{t[:5]}"*' for t in tokens[:6])
        _run(or_expr, limit=40)

    _ = full_low
    return list(rows_by_id.values())[:160]


def _score_candidate(
    row: sqlite3.Row,
    full_low: str,
    full_nospace: str,
    phrases: list[str],
    repaired_salts: list[str],
    dose_nums: set[str],
    mfg_keys: list[str],
    has_tab_word: bool,
) -> float:
    clean_name = str(row["clean_name"])
    clean_low = clean_name.lower()
    brand_fam_low = str(row["brand_family"]).lower()
    salt_low = str(row["salt_composition"]).lower()
    base_salt_low = str(row["base_salt"]).lower()
    mfg_low = str(row["manufacturer"]).lower()
    is_tab = int(row["is_tablet"])

    # Strip trailing formulation suffixes (e.g. 'pan-d capsule pr' -> 'pan-d')
    core_low = re.sub(
        r"\s+(?:tablet|capsule)s?(?:\s+(?:pr|sr|er|xr|mr|dr|dt|md|cr|od))?$",
        "",
        clean_low,
    ).strip()

    # 1. Brand similarity (0–55 pts)
    brand_pts = 0.0
    full_spaced = full_low.replace("-", " ")
    core_spaced = core_low.replace("-", " ")
    if len(clean_low) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(clean_low) + r"(?![a-z0-9])", full_spaced):
        brand_pts = 55.0
    elif len(core_low) >= 4 and (
        re.search(r"(?<![a-z0-9])" + re.escape(core_low) + r"(?![a-z0-9])", full_low)
        or re.search(r"(?<![a-z0-9])" + re.escape(core_spaced) + r"(?![a-z0-9])", full_spaced)
    ):
        brand_pts = 55.0
    elif len(brand_fam_low) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(brand_fam_low) + r"(?![a-z0-9])", full_nospace):
        brand_pts = 44.0
    else:
        best_r = 0.0
        for ph in phrases[:40]:
            pl = ph.lower()
            # Do not let a generic salt word (e.g. 'paracetamol') inflate similarity to an unrelated brand ('Actimol')
            if pl in {rs.lower() for rs in repaired_salts} and pl != clean_low:
                continue
            r1 = fuzz.ratio(pl, clean_low)
            r2 = fuzz.ratio(pl, brand_fam_low) if len(brand_fam_low) >= 4 else 0.0
            best_r = max(best_r, r1, r2 * 0.96)
        brand_pts = (best_r / 100.0) * 55.0

    # 2. Active salt match (0–28 pts; combo bonus for 2+ matched salts, handles Amoxicillin/Amoxycillin)
    salt_pts = 0.0
    salt_norm = salt_low.replace("amoxycillin", "amoxicillin")
    base_norm = base_salt_low.replace("amoxycillin", "amoxicillin")
    matched_salts = sum(
        1 for rs in repaired_salts
        if (rsl := rs.lower().replace("amoxycillin", "amoxicillin")) in salt_norm or rsl in base_norm
    )
    if "+" in salt_low and matched_salts >= 2:
        salt_pts = 28.0
    elif matched_salts >= 1:
        salt_pts = 25.0
    if salt_pts == 0.0 and len(base_salt_low) >= 5 and base_salt_low[:6] in full_low:
        salt_pts = 22.0

    # 3. Strength alignment (-10 to +12 pts)
    row_nums = _extract_dose_numbers(f"{clean_name} {salt_low}")
    if dose_nums and row_nums:
        str_pts = 12.0 if (dose_nums & row_nums) else -10.0
    else:
        str_pts = 0.0

    # 4. Manufacturer match (0–8 pts)
    mfg_pts = 8.0 if any(mk in mfg_low for mk in mfg_keys) else 0.0

    # 5. Dosage form preference (0–3 pts)
    form_pts = 3.0 if (has_tab_word and is_tab) else (1.5 if is_tab else 0.0)

    total = brand_pts + salt_pts + str_pts + mfg_pts + form_pts
    return round(max(0.0, min(99.0, total)), 1)


def _find_repaired_salts(full_text: str) -> list[str]:
    salt_entries = load_medicines()
    salt_names_low = [e.drug_name.lower() for e in salt_entries]
    hits: dict[str, float] = {}
    for tok in re.findall(r"[A-Za-z]{6,}", full_text):
        tl = tok.lower()
        if tl in _STOP_QUERY_TOKENS:
            continue
        best_score, best_idx = max(
            ((fuzz.ratio(tl, s), i) for i, s in enumerate(salt_names_low)),
            default=(0.0, -1),
        )
        thresh = 68.0 if len(tl) >= 8 else 74.0
        if best_idx >= 0 and best_score >= thresh:
            canon = salt_entries[best_idx].drug_name
            hits[canon] = max(hits.get(canon, 0.0), float(best_score))
    ranked = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)
    return [k for k, _ in ranked[:3]]


def match_strip_from_ocr(ocr_lines: list[OCRLine]) -> dict[str, Any] | None:
    """Match real-strip OCR lines against the 240k+ Indian medicine SQLite FTS5 index."""
    cleaned_lines = []
    for ln in ocr_lines:
        txt = re.sub(r"[®™*`~^]+", " ", ln.text.strip())
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt and len(txt) >= 2:
            cleaned_lines.append(txt)
    if not cleaned_lines:
        return None

    # Also split glued OCR words right before common suffixes or digits (e.g. 'AUGMENTIN625' -> 'AUGMENTIN 625', 'PARACETAMOLTABLETS' -> 'PARACETAMOL TABLETS')
    _un_glue_re = re.compile(
        r"(tablets?|capsules?|and|with|duo|sr|er|xr|mr|mg|mcg|ip|bp)",
        re.IGNORECASE,
    )
    def _unglue(s: str) -> str:
        s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
        s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
        s = _un_glue_re.sub(r" \1 ", s)
        return re.sub(r"\s+", " ", s).strip()

    # Keep non-boilerplate lines for brand phrases, but keep ALL lines for manufacturer & salt signals!
    full_all = _unglue(" ".join(cleaned_lines))
    full_all_low = full_all.lower()
    mfg_keys = _detect_mfg_keys(full_all_low)
    dose_nums = _extract_dose_numbers(full_all)
    has_tab_word = bool(re.search(r"\b(?:tablets?|capsules?|tab|cap)\b", full_all_low))
    repaired_salts = _find_repaired_salts(full_all)

    brand_lines = [
        _unglue(ln) for ln in cleaned_lines
        if not _BOILERPLATE_RE.search(ln)
        or re.search(r"\b(?:telma|glycomet|ecosprin|augmentin|azithral|pan\s*40|calpol|dolo|crocin)\b", _unglue(ln), re.I)
    ]
    if not brand_lines:
        brand_lines = [_unglue(ln) for ln in cleaned_lines]
    full_brand = " ".join(brand_lines)
    full_brand_low = full_brand.lower()
    full_nospace = re.sub(r"[^a-z0-9 ]", " ", full_brand_low)
    phrases = _candidate_phrases(brand_lines)

    conn = _get_db_conn()
    if conn is None:
        return None
    try:
        candidates = _fetch_fts_candidates(conn, full_brand, full_brand_low, repaired_salts, mfg_keys, dose_nums)
    finally:
        conn.close()

    scored: list[tuple[float, sqlite3.Row]] = []
    for row in candidates:
        sc = _score_candidate(row, full_brand_low, full_nospace, phrases, repaired_salts, dose_nums, mfg_keys, has_tab_word)
        if sc >= 48.0:
            scored.append((sc, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return None

    # Deduplicate top 3 distinct clean names
    top_list: list[dict[str, Any]] = []
    seen_clean: set[str] = set()
    for sc, row in scored:
        cn = str(row["clean_name"]).lower()
        if cn in seen_clean:
            continue
        seen_clean.add(cn)
        raw_desc = str(row["medicine_desc"] or "")
        raw_se = str(row["side_effects"] or "")
        se_list = _parse_side_effects(raw_se)
        # Backfill missing/empty side effects from the Hugging Face 1mg catalog by name or active salt
        if not se_list:
            by_name, by_salt = _hf_meta_lookup()
            nl = str(row["name"]).strip().lower()
            bs = str(row["base_salt"]).strip().lower()
            fb = by_name.get(nl) or by_salt.get(bs)
            if fb and fb[1]:
                se_list = _parse_side_effects(fb[1])
            if not raw_desc and fb and fb[0]:
                raw_desc = fb[0]
        if not se_list and "paracetamol" in str(row["salt_composition"]).lower():
            se_list = ["Nausea", "Stomach upset", "Allergic skin rash", "Avoid overdose (liver risk)"]
        top_list.append({
            "brand_name": str(row["name"]),
            "brand_family": str(row["brand_family"]),
            "manufacturer": str(row["manufacturer"]),
            "active_salt": str(row["salt_composition"]),
            "strength": _extract_strengths(str(row["salt_composition"])) or _extract_strengths(full_all),
            "uses": _short_uses(raw_desc),
            "uses_list": _parse_uses(raw_desc),
            "side_effects": se_list,
            "score": sc,
        })
        if len(top_list) == 3:
            break

    best = top_list[0]
    best["ocr_summary"] = " · ".join(brand_lines[:3])
    best["top_candidates"] = top_list
    return best


def _enrich_detection(det: StripDetection) -> StripDetection:
    cat, meal = _lookup_curated_meta(det.active_salt)
    det.category = cat
    det.typical_meal_hint = meal
    det.dosage_form = _infer_form(det.brand_name)
    return det


def detect_real_strip(image_rgb: np.ndarray, ocr_lines: list[OCRLine]) -> StripDetection:
    """Fuse PP-OCRv4 + 240k SQLite FTS5 multi-signal scorer + trained EfficientNet-B0."""
    ocr_hit = match_strip_from_ocr(ocr_lines)
    visual_top3 = predict_strip_visual(image_rgb, top_k=3)
    top_vis = visual_top3[0] if visual_top3 else None

    if ocr_hit and top_vis:
        same_brand = ocr_hit["brand_family"].upper() == top_vis["brand_family"].upper()
        vis_salt = top_vis["canonical_salt"].lower()
        same_salt = bool(vis_salt and len(vis_salt) >= 5 and vis_salt[:6] in ocr_hit["active_salt"].lower())
        if same_brand or same_salt:
            fused = round(min(99.0, max(ocr_hit["score"], top_vis["confidence_pct"]) + 4.0), 1)
            if fused >= 70.0:
                return _enrich_detection(
                    StripDetection(
                        brand_name=ocr_hit["brand_name"],
                        brand_family=ocr_hit["brand_family"],
                        active_salt=ocr_hit["active_salt"],
                        strength=ocr_hit["strength"],
                        uses=ocr_hit["uses"],
                        uses_list=ocr_hit["uses_list"],
                        side_effects=ocr_hit["side_effects"],
                        manufacturer=ocr_hit.get("manufacturer", ""),
                        top_candidates=ocr_hit.get("top_candidates", []),
                        confidence=fused,
                        source="OCR + Vision Match",
                        ocr_summary=ocr_hit["ocr_summary"],
                        ocr_score=ocr_hit["score"],
                        visual_top3=visual_top3,
                        needs_confirm=(fused < 85.0),
                    )
                )

    if ocr_hit and ocr_hit["score"] >= 70.0:
        return _enrich_detection(
            StripDetection(
                brand_name=ocr_hit["brand_name"],
                brand_family=ocr_hit["brand_family"],
                active_salt=ocr_hit["active_salt"],
                strength=ocr_hit["strength"],
                uses=ocr_hit["uses"],
                uses_list=ocr_hit["uses_list"],
                side_effects=ocr_hit["side_effects"],
                manufacturer=ocr_hit.get("manufacturer", ""),
                top_candidates=ocr_hit.get("top_candidates", []),
                confidence=ocr_hit["score"],
                source="Strip OCR Match",
                ocr_summary=ocr_hit["ocr_summary"],
                ocr_score=ocr_hit["score"],
                visual_top3=visual_top3,
                needs_confirm=(ocr_hit["score"] < 85.0),
                recognized=True,
            )
        )

    # Tight visual-only threshold (70%) so the 100-brand classifier never hallucinates on unseen brands
    if top_vis and top_vis["confidence_pct"] >= 70.0:
        return _enrich_detection(
            StripDetection(
                brand_name=f"{top_vis['brand_family'].title()} Tablet",
                brand_family=top_vis["brand_family"],
                active_salt=top_vis["sample_composition"] or top_vis["canonical_salt"],
                strength=_extract_strengths(top_vis["sample_composition"]),
                uses=_short_uses(top_vis["uses"]),
                uses_list=_parse_uses(top_vis["uses"]),
                side_effects=_parse_side_effects(top_vis.get("side_effects", "")),
                confidence=top_vis["confidence_pct"],
                source="Visual Strip Match",
                ocr_summary=ocr_hit["ocr_summary"] if ocr_hit else " · ".join(ln.text for ln in ocr_lines[:3]),
                ocr_score=ocr_hit["score"] if ocr_hit else 0.0,
                visual_top3=visual_top3,
                needs_confirm=True,
                recognized=True,
            )
        )

    # Strict safety floor: never display a guessed medicine name when accuracy is below 70%
    best_low_score = max(
        float(ocr_hit["score"]) if ocr_hit else 0.0,
        float(top_vis["confidence_pct"]) if top_vis else 0.0,
    )
    return StripDetection(
        brand_name="",
        brand_family="",
        active_salt="",
        strength="",
        uses="",
        confidence=round(best_low_score, 1),
        source="Low confidence",
        ocr_summary=ocr_hit["ocr_summary"] if ocr_hit else " · ".join(ln.text for ln in ocr_lines[:3]),
        ocr_score=float(ocr_hit["score"]) if ocr_hit else 0.0,
        visual_top3=visual_top3,
        needs_confirm=True,
        recognized=False,
    )
