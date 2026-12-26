"""Download an expanded real Indian medicine strip dataset from Hugging Face (dmedhi/indian-medicines)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import re

import pandas as pd
from PIL import Image
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = ROOT / "dataset"
REAL_DIR = DATASET_DIR / "real_strips"
SAMPLES_DIR = ROOT / "samples"

PRIORITY_BRANDS = [
    "TELMA", "ECOSPRIN", "ATORVA", "AMARYL", "GLYCOMET", "GLYCOMET-GP",
    "ROSUVAS", "METOLAR", "THYRONORM", "ZERODOL", "PANTOCID", "PANTOP",
    "MONTAIR", "NEXPRO", "OLMEZEST", "OLKEM", "OLMIN", "OLMAT",
    "PREGALIN", "PREGABID", "MAXGALIN", "NUCOXIA", "GLIMISAVE", "GLUCONORM",
    "ZORYL", "AZULIX", "ATORSAVE", "ATORLIP", "ROZAVEL", "ROZUCOR",
    "ERITEL", "INDITEL", "MACSART", "TELSAR", "TELMED", "TELMIKAA", "GEMINOR",
]

ICONIC_SAMPLES = [
    ("real_telma_40.png", "Real Strip — Telma 40", "Real Indian blister strip photo (Telmisartan 40mg).", "Telma 40"),
    ("real_glycomet_500.png", "Real Strip — Glycomet 500 SR", "Real Indian blister strip photo (Metformin 500mg SR).", "Glycomet 500 SR"),
    ("real_ecosprin_75.png", "Real Strip — Ecosprin 75", "Real Indian blister strip photo (Aspirin 75mg).", "Ecosprin 75"),
    ("real_augmentin_625.png", "Real Strip — Augmentin 625 Duo", "Real Indian blister strip photo (Amoxycillin + Clavulanate).", "Augmentin 625 Duo"),
    ("real_atorva_10.png", "Real Strip — Atorva 10", "Real Indian blister strip photo (Atorvastatin 10mg).", "Atorva 10"),
    ("real_amaryl_1.png", "Real Strip — Amaryl 1mg", "Real Indian blister strip photo (Glimepiride 1mg).", "Amaryl 1mg"),
    ("real_pan_40.png", "Real Strip — PAN 40", "Real Indian blister strip photo (Pantoprazole 40mg).", "PAN 40"),
    ("real_azithral_500.png", "Real Strip — Azithral 500", "Real Indian blister strip photo (Azithromycin 500mg).", "Azithral 500"),
]


def _base_salt(comp: str) -> str:
    txt = re.sub(r"\([^)]*\)", "", comp).strip()
    return txt.split("+")[0].strip()


def _download_one(url: str, timeout: int = 18) -> tuple[bytes | None, str]:
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if not r.ok or len(r.content) < 2000:
            return None, ""
        with Image.open(io.BytesIO(r.content)) as im:
            im.verify()
        return r.content, hashlib.sha256(r.content).hexdigest()
    except Exception:
        return None, ""


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching parquet metadata from dmedhi/indian-medicines...", flush=True)
    meta = requests.get("https://huggingface.co/api/datasets/dmedhi/indian-medicines/parquet/default/train", timeout=20).json()
    df = pd.read_parquet(meta[0])
    tabs = df[df["name"].str.contains("Tablet|Capsule", case=False, na=False)].copy()
    tabs["brand_family"] = tabs["name"].str.split().str[0].str.upper().str.replace(r"[^A-Z0-9\-]", "", regex=True)
    tabs = tabs[(tabs["brand_family"].str.len() >= 3) & (tabs["brand_family"] != "NEW")]
    tabs["image_url"] = tabs["image_url"].astype(str).str.strip()
    tabs = tabs[tabs["image_url"].str.startswith("http")]
    tabs["side_effects"] = tabs["side_effects"].fillna("").astype(str).str.strip()

    catalog_path = DATA_DIR / "indian_medicines_catalog.csv"
    tabs[["name", "brand_family", "composition", "uses", "side_effects", "image_url"]].to_csv(catalog_path, index=False)
    print(f"Saved {len(tabs)} real tablet/capsule entries (with side effects) -> {catalog_path}", flush=True)

    # Select up to 100 brand families: priority brands (>= 4 rows), then highest-count remaining (>= 6 rows)
    vc = tabs["brand_family"].value_counts()
    selected: list[str] = []
    for b in PRIORITY_BRANDS:
        if vc.get(b, 0) >= 4 and b not in selected:
            selected.append(b)
    for b, cnt in vc.items():
        if len(selected) >= 100:
            break
        b_str = str(b)
        if cnt >= 6 and b_str not in selected:
            selected.append(b_str)

    print(f"Selected {len(selected)} brand families. Downloading real strip photos...", flush=True)
    rng = random.Random(42)
    seen_hashes: set[str] = set()
    train_items: list[dict] = []
    val_items: list[dict] = []
    class_meta: dict[str, dict] = {}
    total_fail = 0

    for idx_b, brand in enumerate(selected, start=1):
        sub = tabs[tabs["brand_family"] == brand].drop_duplicates(subset=["image_url"]).head(18)
        bdir = REAL_DIR / brand
        bdir.mkdir(parents=True, exist_ok=True)

        downloaded: list[dict] = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_download_one, row["image_url"]): row for _, row in sub.iterrows()}
            for fut in as_completed(futs):
                row = futs[fut]
                raw, h = fut.result()
                if raw is None or not h:
                    total_fail += 1
                    continue
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                fname = f"{brand}_{len(downloaded)+1:02d}.png"
                out_path = bdir / fname
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.convert("RGBA").convert("RGB").save(out_path, format="PNG")
                except Exception:
                    total_fail += 1
                    continue
                downloaded.append(
                    {
                        "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
                        "hash": h,
                        "brand_family": brand,
                        "name": str(row["name"]),
                        "composition": str(row["composition"]),
                        "uses": str(row["uses"]).strip()[:200],
                        "side_effects": str(row["side_effects"]).strip()[:200],
                    }
                )

        if len(downloaded) < 4:
            print(f"  [skip] {brand}: only {len(downloaded)} unique images", flush=True)
            continue

        rng.shuffle(downloaded)
        n_val = 1 if len(downloaded) == 4 else max(2, round(len(downloaded) * 0.25))
        val_part = downloaded[:n_val]
        train_part = downloaded[n_val:]
        val_items.extend(val_part)
        train_items.extend(train_part)

        class_meta[brand] = {
            "brand_family": brand,
            "canonical_salt": _base_salt(downloaded[0]["composition"]),
            "sample_composition": downloaded[0]["composition"],
            "sample_uses": downloaded[0]["uses"],
            "sample_side_effects": downloaded[0]["side_effects"],
            "n_train": len(train_part),
            "n_val": len(val_part),
        }
        if idx_b % 10 == 0 or idx_b == len(selected) or brand in PRIORITY_BRANDS[:8]:
            print(f"  [{idx_b:3d}/{len(selected)}] {brand:14s}: {len(train_part):2d} train / {len(val_part):2d} val", flush=True)

    train_hashes = {x["hash"] for x in train_items}
    val_hashes = {x["hash"] for x in val_items}
    overlap = train_hashes & val_hashes
    assert not overlap, f"Hash leakage detected: {len(overlap)} shared images!"

    splits = {
        "classes": sorted(class_meta.keys()),
        "class_meta": class_meta,
        "train": train_items,
        "val": val_items,
        "stats": {
            "n_classes": len(class_meta),
            "n_train": len(train_items),
            "n_val": len(val_items),
            "total_unique_images": len(train_items) + len(val_items),
            "download_failures": total_fail,
            "hash_overlap": len(overlap),
        },
    }
    splits_path = DATASET_DIR / "splits.json"
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"\nDataset complete: {splits['stats']} -> {splits_path}", flush=True)

    # Refresh 8 iconic real strip samples in samples/manifest.json
    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    manifest = [m for m in manifest if not m["filename"].startswith("real_")]

    added_real = []
    for fname, label, desc, query in ICONIC_SAMPLES:
        sub = tabs[tabs["name"].str.contains(query, case=False, na=False)]
        if sub.empty:
            continue
        row = sub.iloc[0]
        raw, _ = _download_one(row["image_url"])
        if raw is None:
            continue
        out_path = SAMPLES_DIR / fname
        with Image.open(io.BytesIO(raw)) as im:
            im.convert("RGBA").convert("RGB").save(out_path, format="PNG")
        added_real.append(
            {
                "filename": fname,
                "label": label,
                "description": desc,
                "source_style": "real_strip",
                "expected_name": str(row["name"]),
                "expected_composition": str(row["composition"]),
            }
        )
        print(f"  [sample] Saved {fname} ({row['name']})", flush=True)

    manifest_path.write_text(json.dumps(added_real + manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
