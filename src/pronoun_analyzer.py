"""
Pure-Python Thai Pronoun, Register & Sociolinguistic Analyzer.
Loads data from data/thai_pronouns_database.xlsx (0 API calls).
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import openpyxl
from pythainlp.corpus.common import thai_words
from pythainlp.tokenize import word_tokenize
from pythainlp.util import Trie

EXCEL_PATH = Path("data/thai_pronouns_database.xlsx")
SKIP_SHEET = "อ่านก่อน"


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _load_sheet_rows(ws) -> list[dict[str, str]]:
    """Read a worksheet into a list of dicts using the first row as headers."""
    rows_iter = ws.iter_rows(values_only=True)
    try:
        raw_headers = next(rows_iter)
    except StopIteration:
        return []

    headers = [_clean_cell(h) for h in raw_headers]
    records: list[dict[str, str]] = []
    for row in rows_iter:
        if not any(cell is not None and str(cell).strip() != "" for cell in row):
            continue
        record = {}
        for idx, h in enumerate(headers):
            if h:
                record[h] = _clean_cell(row[idx] if idx < len(row) else None)
        records.append(record)
    return records


@lru_cache(maxsize=1)
def load_pronoun_database(excel_path: str | Path = EXCEL_PATH) -> dict[str, list[dict[str, str]]]:
    """Load the 4 active tabs from thai_pronouns_database.xlsx, skipping 'อ่านก่อน'."""
    path = Path(excel_path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    data: dict[str, list[dict[str, str]]] = {}
    try:
        for name in wb.sheetnames:
            if name == SKIP_SHEET:
                continue
            data[name] = _load_sheet_rows(wb[name])
    finally:
        wb.close()
    return data


def _extract_variants(text: str) -> list[str]:
    """Split slash/comma-separated terms and strip parenthetical notes."""
    if not text or text == "—":
        return []
    parts = []
    for chunk in text.replace(";", "/").split("/"):
        cleaned = chunk.split("(")[0].strip()
        if cleaned and cleaned != "—":
            parts.append(cleaned)
    return parts


@lru_cache(maxsize=1)
def _build_tokenizer_trie() -> Trie:
    """Build a PyThaiNLP Trie combining standard Thai words with pronouns & royal terms."""
    db = load_pronoun_database()
    custom_words: set[str] = set(thai_words())

    for row in db.get("สรรพนาม", []):
        word = row.get("คำ/สรรพนาม", "")
        for v in _extract_variants(word):
            custom_words.add(v)

    royal_cols = [
        "บุรุษที่ 2 (ผู้ทูลเรียก)",
        "บุรุษที่ 3",
        "ผู้ทูลเรียกตัวเอง (ชาย)",
        "ผู้ทูลเรียกตัวเอง (หญิง)",
        "คำรับ (ชาย)",
        "คำรับ (หญิง)",
    ]
    for row in db.get("ราชาศัพท์", []):
        for col in royal_cols:
            for v in _extract_variants(row.get(col, "")):
                custom_words.add(v)

    return Trie(custom_words)


def analyze_story_register(text: str) -> dict[str, Any]:
    """
    Tokenize story text with PyThaiNLP (using custom_dict Trie) and match against
    'สรรพนาม' and 'คำลงท้าย' to summarize register, era, and gender signals.
    """
    if not text or not text.strip():
        return {
            "pronouns_found": [],
            "particles_found": [],
            "dominant_register": "ไม่ระบุ",
            "dominant_era": "ไม่ระบุ",
            "gender_signals": [],
            "summary_text": "",
        }

    db = load_pronoun_database()
    trie = _build_tokenizer_trie()
    tokens = word_tokenize(text, custom_dict=trie, engine="newmm")
    token_counts = Counter(t.strip() for t in tokens if t.strip())

    # Map pronoun word -> metadata
    pronoun_map: dict[str, dict[str, str]] = {}
    for row in db.get("สรรพนาม", []):
        w = row.get("คำ/สรรพนาม", "")
        if w:
            pronoun_map[w] = row

    # Map particle word -> metadata
    particle_map: dict[str, dict[str, str]] = {}
    for row in db.get("คำลงท้าย", []):
        w = row.get("คำลงท้าย", "")
        if w:
            particle_map[w] = row

    pronouns_found: list[dict[str, Any]] = []
    register_counter: Counter[str] = Counter()
    era_counter: Counter[str] = Counter()
    gender_counter: Counter[str] = Counter()

    for word, meta in pronoun_map.items():
        count = token_counts.get(word, 0)
        if count > 0:
            reg = meta.get("ระดับภาษา", "")
            era = meta.get("ยุค/บริบท", "")
            gender = meta.get("เพศผู้ใช้", "")
            pronouns_found.append({
                "word": word,
                "count": count,
                "person": meta.get("บุรุษ", ""),
                "category": meta.get("หมวด", ""),
                "gender": gender,
                "register": reg,
                "era": era,
            })
            if reg:
                register_counter[reg] += count
            if era:
                era_counter[era] += count
            if gender and gender not in ("ทุกเพศ", "ไม่ระบุ", "—"):
                gender_counter[gender] += count

    particles_found: list[dict[str, Any]] = []
    for word, meta in particle_map.items():
        count = token_counts.get(word, 0)
        if count > 0:
            reg = meta.get("ระดับภาษา", "")
            era = meta.get("ยุค/ภูมิภาค", "")
            gender = meta.get("เพศผู้พูด", "")
            particles_found.append({
                "word": word,
                "count": count,
                "gender": gender,
                "register": reg,
                "era": era,
            })
            if reg:
                register_counter[reg] += count
            if era:
                era_counter[era] += count
            if gender and gender not in ("ทุกเพศ", "ไม่ระบุ", "—"):
                gender_counter[gender] += count

    pronouns_found.sort(key=lambda x: x["count"], reverse=True)
    particles_found.sort(key=lambda x: x["count"], reverse=True)

    dominant_register = register_counter.most_common(1)[0][0] if register_counter else "ทั่วไป/ไม่ชัดเจน"
    dominant_era = era_counter.most_common(1)[0][0] if era_counter else "ปัจจุบัน/ทุกยุค"
    gender_signals = [g for g, _ in gender_counter.most_common(3)]

    top_pronouns = ", ".join(f"{p['word']} ({p['count']})" for p in pronouns_found[:6])
    top_particles = ", ".join(f"{p['word']} ({p['count']})" for p in particles_found[:5])

    parts = [f"ระดับภาษาหลัก: {dominant_register}", f"ยุค/บริบท: {dominant_era}"]
    if gender_signals:
        parts.append(f"สัญญาณเพศจากบทสนทนา: {', '.join(gender_signals)}")
    if top_pronouns:
        parts.append(f"สรรพนามที่พบ: {top_pronouns}")
    if top_particles:
        parts.append(f"คำลงท้ายที่พบ: {top_particles}")

    return {
        "pronouns_found": pronouns_found,
        "particles_found": particles_found,
        "dominant_register": dominant_register,
        "dominant_era": dominant_era,
        "gender_signals": gender_signals,
        "summary_text": " | ".join(parts),
    }


def get_role_guide() -> list[dict[str, str]]:
    """Return all rows from the 'บทบาท-อาชีพ' tab for the UI guide."""
    return load_pronoun_database().get("บทบาท-อาชีพ", [])


def get_royal_guide() -> list[dict[str, str]]:
    """Return all rows from the 'ราชาศัพท์' tab for the UI guide."""
    return load_pronoun_database().get("ราชาศัพท์", [])
