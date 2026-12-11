"""Build standardized name chunks from raw/name_dataset.xlsx.

Phase 1 (Data Preparation & Chunking):
- Reads raw/name_dataset.xlsx without modifying it.
- Cleans and parses Sheet1, Sheet3, Sheet4 (excludes Sheet2 from RAG, counts rows for reporting).
- Deduplicates matching names across/within sheets using priority Sheet1 > Sheet3 > Sheet4.
- Outputs processed/names_chunks.json and processed/cleaning_report.json.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure PyThaiNLP has a writable data directory even in restricted environments.
if "PYTHAINLP_DATA_DIR" not in os.environ:
    _default_pythainlp_dir = Path.home() / "pythainlp-data"
    try:
        _default_pythainlp_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        os.environ["PYTHAINLP_DATA_DIR"] = str(
            Path(tempfile.gettempdir()) / "pythainlp-data"
        )

import openpyxl
from pythainlp.soundex import soundex
from pythainlp.tokenize import syllable_tokenize
from pythainlp.util import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_XLSX = PROJECT_ROOT / "raw" / "name_dataset.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "processed"
OUTPUT_CHUNKS_JSON = OUTPUT_DIR / "names_chunks.json"
OUTPUT_REPORT_JSON = OUTPUT_DIR / "cleaning_report.json"

SOUNDEX_ENGINE = "udom83"
SYLLABLE_ENGINE = "dict"

SHEET_PRIORITY = {
    "Sheet1": 1,
    "Sheet3": 2,
    "Sheet4": 3,
}

# Standard Sheet3 pattern: "ชื่อ (คำอ่าน) ความหมาย"
SHEET3_STD_PATTERN = re.compile(r"^\s*(.+?)\s*\(([^()]+)\)\s*(.+?)\s*$")
# Fallback Sheet3 pattern for rows missing the opening "(" (e.g., "เกวลิน เก-วะ-ลิน) ...")
SHEET3_FALLBACK_PATTERN = re.compile(
    r"^\s*(\S+)\s+(?:อ่านว่า\S*\s+)?([^\s()]+(?:\s*[-–—−]\s*[^\s()]+)*)\s*\)\s*(.+?)\s*$"
)
# Normalize hyphen/dash variants and surrounding spaces in pronunciations
DASH_VARIANTS_PATTERN = re.compile(r"\s*[-–—−]+\s*")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Normalize Thai text with PyThaiNLP and strip surrounding/redundant whitespace."""
    if value is None:
        return ""
    text = normalize(str(value).strip())
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


def clean_pronunciation(raw_pron: Any) -> tuple[str, int]:
    """Normalize pronunciation dashes and count syllables by splitting on '-'."""
    pron = clean_text(raw_pron)
    pron = DASH_VARIANTS_PATTERN.sub("-", pron).strip("-")
    syllables = [s.strip() for s in pron.split("-") if s.strip()]
    return "-".join(syllables), len(syllables)


def estimate_pronunciation(name: str) -> tuple[str, int]:
    """Estimate preliminary pronunciation and syllable count using PyThaiNLP (no torch/tf)."""
    syllables = [
        clean_text(s)
        for s in syllable_tokenize(name, engine=SYLLABLE_ENGINE, keep_whitespace=False)
        if clean_text(s)
    ]
    if not syllables:
        return name, 1
    return "-".join(syllables), len(syllables)


def parse_numerology(value: Any) -> int | None:
    """Parse numerology cell to int when possible."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(round(value))
    text = clean_text(value)
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def is_row_empty(row: tuple[Any, ...]) -> bool:
    """Return True if all cells in a row are None or blank."""
    return all(cell is None or str(cell).strip() == "" for cell in row)


def parse_sheet1(
    ws: openpyxl.worksheet.worksheet.Worksheet,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Parse Sheet1: 6 columns (name, numerology, pronunciation, roman, gender, meaning)."""
    records: list[dict[str, Any]] = []
    unparsed: list[dict[str, Any]] = []
    total_rows = 0
    empty_rows = 0

    for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        total_rows += 1
        if is_row_empty(row):
            empty_rows += 1
            continue

        if len(row) < 6:
            unparsed.append(
                {
                    "sheet": "Sheet1",
                    "row": row_idx,
                    "raw_text": str(row),
                    "reason": "fewer than 6 columns",
                }
            )
            continue

        name = clean_text(row[0])
        numerology = parse_numerology(row[1])
        pronunciation, syllable_count = clean_pronunciation(row[2])
        roman = clean_text(row[3]) or None
        gender = clean_text(row[4]) or "ไม่ระบุ"
        meaning = clean_text(row[5])

        if not name or not meaning:
            unparsed.append(
                {
                    "sheet": "Sheet1",
                    "row": row_idx,
                    "raw_text": str(row),
                    "reason": "missing name or meaning",
                }
            )
            continue

        records.append(
            {
                "sheet": "Sheet1",
                "row": row_idx,
                "name": name,
                "numerology": numerology,
                "pronunciation": pronunciation,
                "syllable_count": syllable_count,
                "pronunciation_source": "dataset",
                "roman": roman,
                "gender": gender,
                "gender_source": "dataset",
                "meaning": meaning,
            }
        )

    stats = {
        "total_excel_rows": total_rows,
        "non_empty_rows": total_rows - empty_rows,
        "empty_rows": empty_rows,
        "parsed_rows": len(records),
        "unparsed_rows": len(unparsed),
    }
    return records, stats, unparsed


def inspect_sheet2(ws: openpyxl.worksheet.worksheet.Worksheet) -> dict[str, Any]:
    """Count rows in Sheet2 (excluded from RAG because it has only name and URL)."""
    total_rows = 0
    empty_rows = 0
    for row in ws.iter_rows(values_only=True):
        total_rows += 1
        if is_row_empty(row):
            empty_rows += 1

    non_empty_rows = total_rows - empty_rows
    return {
        "total_excel_rows": total_rows,
        "non_empty_rows": non_empty_rows,
        "empty_rows": empty_rows,
        "excluded_rows": non_empty_rows,
        "reason": "contains only name and URL without meaning",
    }


def parse_sheet3(
    ws: openpyxl.worksheet.worksheet.Worksheet,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Parse Sheet3: 'ชื่อ (คำอ่าน) ความหมาย' via regex (with fallback for missing '(')."""
    records: list[dict[str, Any]] = []
    unparsed: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    total_rows = 0
    empty_rows = 0
    current_gender = "ไม่ระบุ"
    current_gender_source = "none"

    for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        total_rows += 1
        if is_row_empty(row):
            empty_rows += 1
            continue

        raw_text = clean_text(row[0] if row else "")
        match = SHEET3_STD_PATTERN.match(raw_text)
        used_fallback = False

        if not match:
            match = SHEET3_FALLBACK_PATTERN.match(raw_text)
            used_fallback = match is not None

        if not match:
            if "ชื่อจริงผู้หญิง" in raw_text:
                current_gender = "หญิง"
                current_gender_source = "sheet3_section_header"
            unparsed.append(
                {
                    "sheet": "Sheet3",
                    "row": row_idx,
                    "raw_text": raw_text,
                    "reason": "does not match 'ชื่อ (คำอ่าน) ความหมาย' format (likely section header)",
                }
            )
            continue

        name = clean_text(match.group(1))
        pronunciation, syllable_count = clean_pronunciation(match.group(2))
        meaning = clean_text(match.group(3))

        if not name or not pronunciation or not meaning:
            unparsed.append(
                {
                    "sheet": "Sheet3",
                    "row": row_idx,
                    "raw_text": raw_text,
                    "reason": "empty name, pronunciation, or meaning after regex match",
                }
            )
            continue

        if used_fallback:
            recovered.append(
                {
                    "sheet": "Sheet3",
                    "row": row_idx,
                    "raw_text": raw_text,
                    "parsed_name": name,
                    "parsed_pronunciation": pronunciation,
                    "parsed_meaning": meaning,
                    "note": "recovered missing opening parenthesis",
                }
            )

        records.append(
            {
                "sheet": "Sheet3",
                "row": row_idx,
                "name": name,
                "numerology": None,
                "pronunciation": pronunciation,
                "syllable_count": syllable_count,
                "pronunciation_source": "dataset",
                "roman": None,
                "gender": current_gender,
                "gender_source": current_gender_source,
                "meaning": meaning,
            }
        )

    stats = {
        "total_excel_rows": total_rows,
        "non_empty_rows": total_rows - empty_rows,
        "empty_rows": empty_rows,
        "parsed_rows": len(records),
        "recovered_malformed_rows": len(recovered),
        "unparsed_rows": len(unparsed),
    }
    return records, stats, unparsed, recovered


def parse_sheet4(
    ws: openpyxl.worksheet.worksheet.Worksheet,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Parse Sheet4: split by 'ความหมาย' and estimate syllables with PyThaiNLP."""
    records: list[dict[str, Any]] = []
    unparsed: list[dict[str, Any]] = []
    total_rows = 0
    empty_rows = 0

    for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
        total_rows += 1
        if is_row_empty(row):
            empty_rows += 1
            continue

        raw_text = clean_text(row[0] if row else "")
        if "ความหมาย" not in raw_text:
            unparsed.append(
                {
                    "sheet": "Sheet4",
                    "row": row_idx,
                    "raw_text": raw_text,
                    "reason": "missing keyword 'ความหมาย'",
                }
            )
            continue

        raw_name, raw_meaning = raw_text.split("ความหมาย", 1)
        name = clean_text(raw_name)
        meaning = clean_text(raw_meaning).lstrip(":- ").strip()

        if not name or not meaning:
            unparsed.append(
                {
                    "sheet": "Sheet4",
                    "row": row_idx,
                    "raw_text": raw_text,
                    "reason": "empty name or meaning after splitting on 'ความหมาย'",
                }
            )
            continue

        pronunciation, syllable_count = estimate_pronunciation(name)

        records.append(
            {
                "sheet": "Sheet4",
                "row": row_idx,
                "name": name,
                "numerology": None,
                "pronunciation": pronunciation,
                "syllable_count": syllable_count,
                "pronunciation_source": "pythainlp_estimated",
                "roman": None,
                "gender": "ไม่ระบุ",
                "gender_source": "none",
                "meaning": meaning,
            }
        )

    stats = {
        "total_excel_rows": total_rows,
        "non_empty_rows": total_rows - empty_rows,
        "empty_rows": empty_rows,
        "parsed_rows": len(records),
        "unparsed_rows": len(unparsed),
    }
    return records, stats, unparsed


def deduplicate_and_build_chunks(
    all_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate records by normalized name with priority Sheet1 > Sheet3 > Sheet4."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_records:
        grouped[rec["name"]].append(rec)

    merged_items: list[tuple[tuple[int, int], dict[str, Any]]] = []
    names_duplicated_total = 0
    names_duplicated_across_sheets = 0
    names_duplicated_within_same_sheet_only = 0
    duplicate_rows_collapsed = 0

    for name, recs in grouped.items():
        # Sort by sheet priority (Sheet1 > Sheet3 > Sheet4), then ascending Excel row
        recs_sorted = sorted(
            recs, key=lambda r: (SHEET_PRIORITY[r["sheet"]], r["row"])
        )
        primary = recs_sorted[0]

        if len(recs_sorted) > 1:
            names_duplicated_total += 1
            duplicate_rows_collapsed += len(recs_sorted) - 1
            distinct_sheets = {r["sheet"] for r in recs_sorted}
            if len(distinct_sheets) > 1:
                names_duplicated_across_sheets += 1
            else:
                names_duplicated_within_same_sheet_only += 1

        # Collect unique meanings while preserving priority/row order
        unique_meanings: list[str] = []
        seen_meanings: set[str] = set()
        for r in recs_sorted:
            m = r["meaning"]
            if m and m not in seen_meanings:
                seen_meanings.add(m)
                unique_meanings.append(m)
        merged_meaning = "; ".join(unique_meanings)

        # Pick roman and numerology from highest-priority record that provides them
        roman = next((r["roman"] for r in recs_sorted if r["roman"]), None)
        numerology = next(
            (r["numerology"] for r in recs_sorted if r["numerology"] is not None),
            None,
        )

        # Pronunciation bundle comes from highest-priority record
        pronunciation = primary["pronunciation"]
        syllable_count = primary["syllable_count"]
        pronunciation_source = primary["pronunciation_source"]

        # Gender follows Sheet1 > Sheet3 > Sheet4; within Sheet3, if any row is under
        # a female section header (row 175+), prefer "หญิง" (sheet3_section_header).
        primary_sheet = primary["sheet"]
        primary_sheet_recs = [r for r in recs_sorted if r["sheet"] == primary_sheet]
        if primary_sheet == "Sheet3":
            female_rec = next(
                (
                    r
                    for r in primary_sheet_recs
                    if r["gender_source"] == "sheet3_section_header"
                ),
                None,
            )
            gender_rec = female_rec if female_rec is not None else primary
        else:
            gender_rec = primary

        gender = gender_rec["gender"]
        gender_source = gender_rec["gender_source"]

        sources = [{"sheet": r["sheet"], "row": r["row"]} for r in recs_sorted]
        name_soundex = soundex(name, engine=SOUNDEX_ENGINE)
        embed_text = f"ชื่อ: {name} | ความหมาย: {merged_meaning} | เพศ: {gender}"

        sort_key = (SHEET_PRIORITY[primary["sheet"]], primary["row"])
        merged_items.append(
            (
                sort_key,
                {
                    "name": name,
                    "meaning": merged_meaning,
                    "pronunciation": pronunciation,
                    "syllable_count": syllable_count,
                    "pronunciation_source": pronunciation_source,
                    "gender": gender,
                    "gender_source": gender_source,
                    "roman": roman,
                    "numerology": numerology,
                    "soundex": name_soundex,
                    "soundex_engine": SOUNDEX_ENGINE,
                    "sources": sources,
                    "embed_text": embed_text,
                },
            )
        )

    merged_items.sort(key=lambda item: item[0])

    chunks: list[dict[str, Any]] = []
    for idx, (_, item) in enumerate(merged_items, start=1):
        chunk = {"chunk_id": f"NAME_{idx:04d}", **item}
        chunks.append(chunk)

    dedup_stats = {
        "total_parsed_records_before_dedup": len(all_records),
        "duplicate_rows_collapsed": duplicate_rows_collapsed,
        "unique_names_with_duplicates": names_duplicated_total,
        "unique_names_duplicated_across_sheets": names_duplicated_across_sheets,
        "unique_names_duplicated_within_same_sheet_only": names_duplicated_within_same_sheet_only,
        "net_chunk_count": len(chunks),
    }
    return chunks, dedup_stats


def select_representative_samples(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 5 representative samples covering Sheet1, Sheet3, Sheet4, and multi-sheet duplicates."""
    samples: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def pick(label: str, predicate) -> None:
        for ch in chunks:
            if ch["chunk_id"] not in used_ids and predicate(ch):
                used_ids.add(ch["chunk_id"])
                samples.append({"case": label, "chunk": ch})
                return

    # 1. Sheet1 single-source sample
    pick(
        "Sheet1 (complete metadata)",
        lambda c: len(c["sources"]) == 1 and c["sources"][0]["sheet"] == "Sheet1",
    )
    # 2. Sheet3 single-source sample
    pick(
        "Sheet3 (regex parsed)",
        lambda c: len(c["sources"]) == 1 and c["sources"][0]["sheet"] == "Sheet3",
    )
    # 3. Sheet4 single-source sample
    pick(
        "Sheet4 (PyThaiNLP estimated pronunciation)",
        lambda c: len(c["sources"]) == 1 and c["sources"][0]["sheet"] == "Sheet4",
    )
    # 4. Multi-sheet duplicate with merged distinct meanings (e.g., Sheet3 + Sheet4)
    pick(
        "Multi-sheet duplicate (merged distinct meanings)",
        lambda c: len({s["sheet"] for s in c["sources"]}) > 1 and ";" in c["meaning"],
    )
    # 5. Another multi-sheet duplicate (or fallback to multi-row duplicate)
    pick(
        "Multi-sheet duplicate (deduplicated identical meanings)",
        lambda c: len({s["sheet"] for s in c["sources"]}) > 1,
    )
    if len(samples) < 5:
        pick(
            "Same-sheet duplicate (merged meanings)",
            lambda c: len(c["sources"]) > 1,
        )

    return samples


def print_terminal_report(report: dict[str, Any]) -> None:
    """Print a clean, readable summary report to stdout."""
    print("=" * 72)
    print("DATA PREPARATION & CHUNKING REPORT")
    print("=" * 72)
    print(f"Source file          : {report['source_file']}")
    print(f"Output chunks        : {report['output_chunks_file']}")
    print(f"Soundex engine       : {report['engines']['soundex_engine']}")
    print(f"Syllable engine (S4) : {report['engines']['syllable_tokenize_engine']}")
    print()

    print("1) Initial Rows by Sheet:")
    for sheet_name, s in report["sheets"].items():
        if sheet_name == "Sheet2":
            print(
                f"   - {sheet_name}: total={s['total_excel_rows']}, "
                f"non_empty={s['non_empty_rows']}, excluded={s['excluded_rows']} ({s['reason']})"
            )
        else:
            extra = ""
            if "recovered_malformed_rows" in s:
                extra = f", recovered_malformed={s['recovered_malformed_rows']}"
            print(
                f"   - {sheet_name}: total={s['total_excel_rows']}, "
                f"non_empty={s['non_empty_rows']}, empty={s['empty_rows']}, "
                f"parsed={s['parsed_rows']}{extra}, unparsed={s['unparsed_rows']}"
            )
    print()

    print(f"2) Sheet2 Excluded Rows : {report['sheet2_excluded_rows']}")
    print()

    unparsed = report["unparsed_rows"]
    print(f"3) Unparsed Rows        : {unparsed['count']}")
    for ex in unparsed["examples"]:
        print(
            f"   - [{ex['sheet']} row {ex['row']}] {ex['raw_text']}  ({ex['reason']})"
        )
    print()

    recovered = report["recovered_malformed_rows"]
    if recovered["count"] > 0:
        print(f"   Recovered Malformed Rows (Sheet3): {recovered['count']}")
        for ex in recovered["examples"]:
            print(
                f"   - [{ex['sheet']} row {ex['row']}] {ex['parsed_name']} "
                f"({ex['parsed_pronunciation']}) -> {ex['parsed_meaning']}"
            )
        print()

    d = report["deduplication"]
    print("4) Deduplication & Net Chunks:")
    print(
        f"   - Parsed records before dedup       : {d['total_parsed_records_before_dedup']}"
    )
    print(
        f"   - Duplicate rows collapsed          : {d['duplicate_rows_collapsed']}"
    )
    print(
        f"   - Unique names with duplicates      : {d['unique_names_with_duplicates']} "
        f"(cross-sheet={d['unique_names_duplicated_across_sheets']}, "
        f"same-sheet-only={d['unique_names_duplicated_within_same_sheet_only']})"
    )
    print(f"   - Net chunk count                   : {d['net_chunk_count']}")
    print(f"   - By pronunciation_source           : {report['distributions']['by_pronunciation_source']}")
    print(f"   - By gender                         : {report['distributions']['by_gender']}")
    print(f"   - By gender_source                  : {report['distributions']['by_gender_source']}")
    print()

    print("5) Representative Converted Samples (5 items):")
    for i, item in enumerate(report["samples"], start=1):
        print(f"\n   --- Sample {i}: {item['case']} ---")
        print(json.dumps(item["chunk"], ensure_ascii=False, indent=2))
    print("=" * 72)


def main() -> None:
    if not INPUT_XLSX.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_XLSX}")

    wb = openpyxl.load_workbook(INPUT_XLSX, read_only=True, data_only=True)
    try:
        s1_records, s1_stats, s1_unparsed = parse_sheet1(wb["Sheet1"])
        s2_stats = inspect_sheet2(wb["Sheet2"])
        s3_records, s3_stats, s3_unparsed, s3_recovered = parse_sheet3(wb["Sheet3"])
        s4_records, s4_stats, s4_unparsed = parse_sheet4(wb["Sheet4"])
    finally:
        wb.close()

    all_records = s1_records + s3_records + s4_records
    all_unparsed = s1_unparsed + s3_unparsed + s4_unparsed

    chunks, dedup_stats = deduplicate_and_build_chunks(all_records)
    samples = select_representative_samples(chunks)

    by_pron_source = dict(Counter(c["pronunciation_source"] for c in chunks))
    by_gender = dict(Counter(c["gender"] for c in chunks))
    by_gender_source = dict(Counter(c["gender_source"] for c in chunks))
    by_primary_sheet = dict(Counter(c["sources"][0]["sheet"] for c in chunks))

    report = {
        "source_file": str(INPUT_XLSX.relative_to(PROJECT_ROOT)),
        "output_chunks_file": str(OUTPUT_CHUNKS_JSON.relative_to(PROJECT_ROOT)),
        "engines": {
            "soundex_engine": SOUNDEX_ENGINE,
            "syllable_tokenize_engine": SYLLABLE_ENGINE,
        },
        "sheets": {
            "Sheet1": s1_stats,
            "Sheet2": s2_stats,
            "Sheet3": s3_stats,
            "Sheet4": s4_stats,
        },
        "sheet2_excluded_rows": s2_stats["excluded_rows"],
        "unparsed_rows": {
            "count": len(all_unparsed),
            "examples": all_unparsed,
        },
        "recovered_malformed_rows": {
            "count": len(s3_recovered),
            "examples": s3_recovered,
        },
        "deduplication": dedup_stats,
        "distributions": {
            "by_primary_sheet": by_primary_sheet,
            "by_pronunciation_source": by_pron_source,
            "by_gender": by_gender,
            "by_gender_source": by_gender_source,
        },
        "samples": samples,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CHUNKS_JSON.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    with OUTPUT_REPORT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print_terminal_report(report)


if __name__ == "__main__":
    main()
