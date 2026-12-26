"""Stage 04a — Safe OCR typo repair & RapidFuzz lookup against the 150-drug CSV."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

from rapidfuzz import fuzz, process

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "indian_medicines.csv"

# Tokens where trailing digits are part of the canonical name (vitamins, omega, CoQ10).
_PROTECTED_ALNUM = {"d3", "b12", "b6", "b1", "q10", "t-98", "3"}


@dataclass(frozen=True)
class MedicineEntry:
    drug_name: str
    brand_aliases: tuple[str, ...]
    category: str
    common_strengths: tuple[str, ...]
    default_form: str
    typical_meal_hint: str


@dataclass
class DrugMatch:
    raw_input: str
    repaired_input: str
    matched_name: str
    canonical_name: str
    category: str
    default_form: str
    typical_meal_hint: str
    score: float
    matched_via_alias: bool
    top_suggestions: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def load_medicines() -> list[MedicineEntry]:
    """Load the curated 150 common Indian medicines CSV once."""
    entries: list[MedicineEntry] = []
    with DATA_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            aliases = tuple(a.strip() for a in row["brand_aliases"].split("|") if a.strip())
            strengths = tuple(s.strip() for s in row["common_strengths"].split("|") if s.strip())
            entries.append(
                MedicineEntry(
                    drug_name=row["drug_name"].strip(),
                    brand_aliases=aliases,
                    category=row["category"].strip(),
                    common_strengths=strengths,
                    default_form=row["default_form"].strip(),
                    typical_meal_hint=row["typical_meal_hint"].strip(),
                )
            )
    return entries


@lru_cache(maxsize=1)
def _build_lookup_index() -> tuple[list[str], dict[str, tuple[MedicineEntry, bool]]]:
    choices: list[str] = []
    index: dict[str, tuple[MedicineEntry, bool]] = {}
    for entry in load_medicines():
        key = entry.drug_name.lower()
        if key not in index:
            choices.append(entry.drug_name)
            index[key] = (entry, False)
        for alias in entry.brand_aliases:
            akey = alias.lower()
            if akey not in index:
                choices.append(alias)
                index[akey] = (entry, True)
    return choices, index


def repair_drug_token(token: str) -> str:
    """Fix common OCR letter/digit confusions ONLY inside alphabetic drug-name words."""
    clean = token.strip(".,:;()[]{}")
    if not clean:
        return ""
    low = clean.lower()
    if low in _PROTECTED_ALNUM:
        return clean.upper() if low != "t-98" else "T-98"

    # Skip pure numbers (never touch dosage digits).
    if re.fullmatch(r"\d+(?:\.\d+)?", clean):
        return clean

    # Fix substitutions inside letter-heavy tokens (e.g., Metf0rmin -> Metformin, Te1misartan -> Telmisartan).
    letters = sum(ch.isalpha() for ch in clean)
    if letters >= 3:
        repaired = clean.replace("|", "l").replace("$", "s")
        repaired = repaired.replace("0", "o").replace("5", "s").replace("8", "b")
        repaired = re.sub(r"(?<=[A-Za-z])1(?=[A-Za-z])", "l", repaired)
        repaired = re.sub(r"^1(?=[A-Za-z]{2,})", "l", repaired)
        repaired = re.sub(r"(?<=[A-Za-z])1$", "l", repaired)
        return repaired
    return clean


def repair_drug_phrase(raw_candidate: str) -> str:
    tokens = [repair_drug_token(tok) for tok in raw_candidate.split()]
    return " ".join(t for t in tokens if t).strip()


def get_all_drug_names() -> list[str]:
    """Return sorted list of canonical drug names for UI dropdowns."""
    return [e.drug_name for e in load_medicines()]


def match_drug_name(raw_candidate: str) -> DrugMatch:
    """Fuzzy-match a candidate drug phrase against the 150-drug CSV using RapidFuzz."""
    raw_clean = re.sub(r"\s+", " ", raw_candidate).strip(" .,:;|/-")
    repaired = repair_drug_phrase(raw_clean)
    choices, index = _build_lookup_index()

    if not repaired:
        return DrugMatch(
            raw_input=raw_clean,
            repaired_input="",
            matched_name="",
            canonical_name="",
            category="",
            default_form="tablet",
            typical_meal_hint="",
            score=0.0,
            matched_via_alias=False,
            top_suggestions=choices[:3],
        )

    # Compare both exact-token ratio and partial-tolerant WRatio, keeping the highest honest score.
    query_low = repaired.lower()
    choices_low = [c.lower() for c in choices]

    def _score_list(scorer):
        return process.extract(query_low, choices_low, scorer=scorer, limit=8)

    scored_map: dict[str, float] = {}
    for _, sc, idx in _score_list(fuzz.ratio):
        name = choices[idx]
        scored_map[name] = max(scored_map.get(name, 0.0), float(sc))
    for _, sc, idx in _score_list(fuzz.WRatio):
        name = choices[idx]
        # Slightly dampen WRatio for very short accidental substring matches.
        adjusted = float(sc) * (0.94 if abs(len(name) - len(repaired)) >= 4 else 1.0)
        scored_map[name] = max(scored_map.get(name, 0.0), adjusted)

    ranked = sorted(scored_map.items(), key=lambda kv: kv[1], reverse=True)
    best_name, best_score = ranked[0]
    entry, via_alias = index[best_name.lower()]

    # Deduplicate canonical suggestions for caregiver dropdown.
    suggestions: list[str] = []
    for cand_name, _ in ranked:
        canon = index[cand_name.lower()][0].drug_name
        if canon not in suggestions:
            suggestions.append(canon)
        if len(suggestions) == 3:
            break

    return DrugMatch(
        raw_input=raw_clean,
        repaired_input=repaired,
        matched_name=best_name,
        canonical_name=entry.drug_name,
        category=entry.category,
        default_form=entry.default_form,
        typical_meal_hint=entry.typical_meal_hint,
        score=round(min(100.0, best_score), 1),
        matched_via_alias=via_alias,
        top_suggestions=suggestions,
    )
