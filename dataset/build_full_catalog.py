"""Build a fast local SQLite FTS5 index of 240k+ Indian medicines from junioralive/Indian-Medicine-Dataset."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import re
import sqlite3

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "medicines_india.db"
HF_CATALOG_PATH = DATA_DIR / "indian_medicines_catalog.csv"

SOURCE_URL = (
    "https://raw.githubusercontent.com/junioralive/Indian-Medicine-Dataset/main/DATA/updated_indian_medicine_data.csv"
)

_CURATED_EXTRAS = [
    (
        "Calpol 650 Tablet",
        "Glaxo SmithKline Pharmaceuticals Ltd",
        "strip of 15 tablets",
        "Paracetamol (650mg)",
        "Pain relief and fever reduction.",
        "Nausea, Stomach upset, Allergic skin rash, Avoid overdose (liver risk)",
    ),
    (
        "Dolo 650 Tablet",
        "Micro Labs Ltd",
        "strip of 15 tablets",
        "Paracetamol (650mg)",
        "Pain relief and fever reduction.",
        "Nausea, Stomach upset, Allergic skin rash, Avoid overdose (liver risk)",
    ),
    (
        "Crocin 650 Tablet",
        "Glaxo SmithKline Consumer Healthcare",
        "strip of 15 tablets",
        "Paracetamol (650mg)",
        "Pain relief and fever reduction.",
        "Nausea, Stomach upset, Allergic skin rash, Avoid overdose (liver risk)",
    ),
    (
        "Shelcal 500 Tablet",
        "Torrent Pharmaceuticals Ltd",
        "strip of 15 tablets",
        "Calcium (500mg) + Vitamin D3 (250IU)",
        "Treatment of calcium and Vitamin D3 deficiency for bone strength.",
        "Constipation, Bloating, Mild stomach upset",
    ),
]


def _clean_name(name: str) -> str:
    return re.sub(
        r"\s+(?:tablet|capsule|syrup|suspension|injection|drops?|cream|gel|ointment|solution|powder|sachet)s?$",
        "",
        name.strip(),
        flags=re.I,
    ).strip()


def _base_salt(comp: str) -> str:
    txt = re.sub(r"\([^)]*\)", "", comp).strip()
    return txt.split("+")[0].strip()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SOURCE_URL} ...", flush=True)
    r = requests.get(SOURCE_URL, timeout=120)
    r.raise_for_status()
    print(f"Downloaded {len(r.content) / 1e6:.1f} MB. Building SQLite FTS5 index...", flush=True)

    # Map extra uses from the existing HF catalog where available
    hf_uses: dict[str, str] = {}
    if HF_CATALOG_PATH.exists():
        with HF_CATALOG_PATH.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                nl = row.get("name", "").strip().lower()
                if nl and row.get("uses"):
                    hf_uses[nl] = row["uses"].strip()

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        """
        CREATE TABLE medicines (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            clean_name TEXT NOT NULL,
            brand_family TEXT NOT NULL,
            manufacturer TEXT NOT NULL,
            pack_size TEXT NOT NULL,
            salt_composition TEXT NOT NULL,
            base_salt TEXT NOT NULL,
            medicine_desc TEXT NOT NULL,
            side_effects TEXT NOT NULL,
            is_tablet INTEGER NOT NULL
        )
        """
    )

    seen_names: set[str] = set()
    rows_to_insert: list[tuple] = []
    reader = csv.DictReader(io.StringIO(r.content.decode("utf-8", errors="replace")))
    for row in reader:
        if str(row.get("Is_discontinued", "")).strip().upper() == "TRUE":
            continue
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        nl = name.lower()
        if nl in seen_names:
            continue
        seen_names.add(nl)

        clean = _clean_name(name)
        brand_fam = re.sub(r"[^A-Z0-9\-]", "", clean.split()[0].upper()) if clean else ""
        mfg = str(row.get("manufacturer_name", "")).strip()
        pack = str(row.get("pack_size_label", "")).strip()
        salt = re.sub(r"\s+", " ", str(row.get("salt_composition", "")).strip())
        if not salt:
            c1 = str(row.get("short_composition1", "")).strip()
            c2 = str(row.get("short_composition2", "")).strip()
            salt = " + ".join(x for x in (c1, c2) if x)
        base_salt = _base_salt(salt)
        desc = hf_uses.get(nl) or str(row.get("medicine_desc", "")).strip()
        se = str(row.get("side_effects", "")).strip()
        is_tab = 1 if re.search(r"\b(?:tablet|capsule)s?\b", f"{name} {pack}", re.I) else 0
        rows_to_insert.append((name, clean, brand_fam, mfg, pack, salt, base_salt, desc[:280], se[:280], is_tab))

    # Add curated OTC essentials if missing from the source CSV
    for name, mfg, pack, salt, desc, se in _CURATED_EXTRAS:
        if name.lower() not in seen_names:
            clean = _clean_name(name)
            brand_fam = re.sub(r"[^A-Z0-9\-]", "", clean.split()[0].upper())
            rows_to_insert.append((name, clean, brand_fam, mfg, pack, salt, _base_salt(salt), desc, se, 1))

    conn.executemany(
        """
        INSERT INTO medicines(name, clean_name, brand_family, manufacturer, pack_size, salt_composition, base_salt, medicine_desc, side_effects, is_tablet)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE medicines_fts USING fts5(
            clean_name, salt_composition, manufacturer,
            content='medicines', content_rowid='id', tokenize='unicode61'
        )
        """
    )
    conn.execute("INSERT INTO medicines_fts(medicines_fts) VALUES('rebuild')")
    conn.execute("INSERT INTO medicines_fts(medicines_fts) VALUES('optimize')")
    conn.commit()
    conn.execute("VACUUM")

    total = conn.execute("SELECT COUNT(*) FROM medicines").fetchone()[0]
    tabs = conn.execute("SELECT COUNT(*) FROM medicines WHERE is_tablet = 1").fetchone()[0]
    print(f"Built {DB_PATH}: {total:,} active Indian medicines ({tabs:,} tablets/capsules), {DB_PATH.stat().st_size / 1e6:.1f} MB", flush=True)
    for q in ["Calpol 650", "Dolo 650", "Telma 40", "Glycomet 500", "Shelcal 500", "Pan D", "Combiflam", "Allegra 120"]:
        hit = conn.execute(
            "SELECT m.name, m.salt_composition FROM medicines_fts f JOIN medicines m ON m.id = f.rowid "
            "WHERE medicines_fts MATCH ? LIMIT 1",
            (f'"{q}"',),
        ).fetchone()
        print(f"  Check '{q:12s}' -> {hit}", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
