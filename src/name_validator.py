"""Pure-Python Anti-Hallucination & Linguistic Validator for Thai character names.

Performs zero API calls and enforces 5 validation checks on synthesized names:
  1. Novelty Check: must not duplicate any of the 1,125 existing names in processed/names_chunks.json.
  2. Source Grounding Check: every source_id in morpheme_breakdown must exist in allowed_chunk_ids.
  3. Orthographic & Length Check: valid Thai orthography (no floating vowels, stacked marks,
     spaces, or foreign symbols) and syllable count within syllable_range (default 2-4).
  4. Sound Clash & Taboo Check: 3-layer sound clash (udom83 soundex, first syllable, last syllable)
     against existing_character_names plus Taboo Phonetic Filter from src/linguistic_filter.py.
  5. Morpheme Completeness: >= 2 morphemes with meanings and a morphological_rule.

Also provides validate_existing_recommendations() to prevent LLM hallucinations on real corpus names.
"""

from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

# Ensure PyThaiNLP has a writable data directory in restricted environments.
if "PYTHAINLP_DATA_DIR" not in os.environ:
    _default_pythainlp_dir = Path.home() / "pythainlp-data"
    try:
        _default_pythainlp_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        os.environ["PYTHAINLP_DATA_DIR"] = str(
            Path(tempfile.gettempdir()) / "pythainlp-data"
        )

from pythainlp.soundex import soundex
from pythainlp.tokenize import syllable_tokenize
from pythainlp.util import normalize

from src.linguistic_filter import (
    SOUNDEX_ENGINE,
    SYLLABLE_ENGINE,
    check_taboo_phonetics,
    estimate_name_profile,
    extract_syllables,
    filter_sound_clash,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "processed" / "names_chunks.json"

# Thai character sets for strict orthographic validation (checked before normalize()
# so malformed sequences like double tone marks or 'เเ' are not silently masked).
_THAI_CONSONANTS: frozenset[str] = frozenset(
    chr(cp) for cp in range(0x0E01, 0x0E2F)  # ก - ฮ
)
_THAI_SPECIAL_VOWEL_LETTERS: frozenset[str] = frozenset({"ฤ", "ฦ"})
_THAI_LEADING_VOWELS: frozenset[str] = frozenset({"เ", "แ", "โ", "ใ", "ไ"})
_THAI_ABOVE_BELOW_VOWELS: frozenset[str] = frozenset(
    {"\u0e31", "\u0e34", "\u0e35", "\u0e36", "\u0e37", "\u0e38", "\u0e39"}
)  # ั ิ ี ึ ื ุ ู
_THAI_TONE_MARKS: frozenset[str] = frozenset(
    {"\u0e48", "\u0e49", "\u0e4a", "\u0e4b"}
)  # ่ ้ ๊ ๋
_THAI_KARAN = "\u0e4c"  # ์
_THAI_MAITAIKHU = "\u0e47"  # ็
_THAI_SARA_A = "\u0e30"  # ะ
_THAI_SARA_AA = "\u0e32"  # า
_THAI_SARA_AM = "\u0e33"  # ำ
_THAI_LAKKHANGYAO = "\u0e45"  # ๅ

_ALLOWED_THAI_NAME_CHARS: frozenset[str] = (
    _THAI_CONSONANTS
    | _THAI_SPECIAL_VOWEL_LETTERS
    | _THAI_LEADING_VOWELS
    | _THAI_ABOVE_BELOW_VOWELS
    | _THAI_TONE_MARKS
    | {
        _THAI_KARAN,
        _THAI_MAITAIKHU,
        _THAI_SARA_A,
        _THAI_SARA_AA,
        _THAI_SARA_AM,
        _THAI_LAKKHANGYAO,
    }
)
_KARAN_ALLOWED_PREV: frozenset[str] = _THAI_CONSONANTS | {
    "\u0e34",
    "\u0e35",
    "\u0e38",
    "\u0e39",
}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return normalize(str(value).strip())


@lru_cache(maxsize=2)
def load_corpus_name_lookup(
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
) -> dict[str, dict[str, Any]]:
    """Load processed/names_chunks.json as a normalized {name: chunk} lookup (cached)."""
    path = Path(chunks_path)
    with path.open("r", encoding="utf-8") as f:
        chunks: list[dict[str, Any]] = json.load(f)
    return {_clean(c["name"]): c for c in chunks if _clean(c.get("name"))}


def check_thai_orthography(name: str | None) -> list[str]:
    """Validate strict Thai orthography for a character name.

    Catches:
    - Empty names, whitespace, digits, Latin letters, punctuation/symbols
    - Floating vowels/tone marks at word start or after incompatible characters
    - Stacked/duplicate tone marks or above/below vowels
    - Trailing leading vowels ('เ', 'แ', 'โ', 'ใ', 'ไ') or mai han akat ('ั')
    """
    if name is None:
        return ["ไม่ผ่าน Orthography Check: ชื่อเป็นค่าว่าง"]

    raw = str(name).strip()
    if not raw:
        return ["ไม่ผ่าน Orthography Check: ชื่อเป็นค่าว่าง"]

    errors: list[str] = []

    if any(ch.isspace() for ch in raw):
        errors.append(
            f"ไม่ผ่าน Orthography Check: พบช่องว่างภายในชื่อ ('{raw}')"
        )

    bad_chars = sorted({ch for ch in raw if not ch.isspace() and ch not in _ALLOWED_THAI_NAME_CHARS})
    if bad_chars:
        errors.append(
            f"ไม่ผ่าน Orthography Check: พบอักขระที่ไม่ใช่ตัวอักษรไทยมาตรฐาน ({', '.join(repr(c) for c in bad_chars)})"
        )
        return errors

    if raw[0] not in (_THAI_CONSONANTS | _THAI_SPECIAL_VOWEL_LETTERS | _THAI_LEADING_VOWELS):
        errors.append(
            f"ไม่ผ่าน Orthography Check: ชื่อขึ้นต้นด้วยสระลอยหรือวรรณยุกต์ ('{raw[0]}')"
        )

    if raw[-1] in _THAI_LEADING_VOWELS or raw[-1] == "\u0e31":
        errors.append(
            f"ไม่ผ่าน Orthography Check: ลงท้ายด้วยสระหน้าหรือไม้หันอากาศที่ไม่มีตัวสะกด ('{raw[-1]}')"
        )

    for idx, ch in enumerate(raw):
        if idx == 0:
            continue
        prev = raw[idx - 1]

        if ch in _THAI_LEADING_VOWELS:
            if prev in _THAI_LEADING_VOWELS or prev == "\u0e31":
                errors.append(
                    f"ไม่ผ่าน Orthography Check: สระหน้าวางซ้อนหรืออยู่ผิดตำแหน่ง ('{prev}{ch}')"
                )
                break
        elif ch in _THAI_ABOVE_BELOW_VOWELS:
            if prev not in _THAI_CONSONANTS:
                errors.append(
                    f"ไม่ผ่าน Orthography Check: สระบน/สระล่างลอยหรือวางซ้อนผิดรูป ('{prev}{ch}')"
                )
                break
        elif ch in _THAI_TONE_MARKS:
            if prev not in (_THAI_CONSONANTS | _THAI_ABOVE_BELOW_VOWELS):
                errors.append(
                    f"ไม่ผ่าน Orthography Check: วรรณยุกต์ลอยหรือซ้อนผิดรูป ('{prev}{ch}')"
                )
                break
        elif ch == _THAI_KARAN:
            if prev not in _KARAN_ALLOWED_PREV:
                errors.append(
                    f"ไม่ผ่าน Orthography Check: การันต์ (์) วางผิดตำแหน่งหลัง '{prev}'"
                )
                break
        elif ch == _THAI_MAITAIKHU:
            if prev not in _THAI_CONSONANTS:
                errors.append(
                    f"ไม่ผ่าน Orthography Check: ไม้ไต่คู้ (็) วางผิดตำแหน่งหลัง '{prev}'"
                )
                break
        elif ch in (_THAI_SARA_A, _THAI_SARA_AA, _THAI_SARA_AM):
            if prev not in (_THAI_CONSONANTS | _THAI_TONE_MARKS):
                errors.append(
                    f"ไม่ผ่าน Orthography Check: สระ '{ch}' วางผิดตำแหน่งหลัง '{prev}'"
                )
                break
        elif ch == _THAI_LAKKHANGYAO:
            if prev not in _THAI_SPECIAL_VOWEL_LETTERS:
                errors.append(
                    f"ไม่ผ่าน Orthography Check: ตัว 'ๅ' ต้องตามหลัง 'ฤ' หรือ 'ฦ' เท่านั้น"
                )
                break

    return errors


def _resolve_pronunciation_and_syllables(
    cleaned_name: str,
    pronunciation: str | None,
) -> tuple[str, list[str], list[str]]:
    """Resolve pronunciation string and syllable list, validating syllable tokens."""
    errors: list[str] = []
    cleaned_pron = _clean(pronunciation)
    syllables = extract_syllables(cleaned_pron) if cleaned_pron else []

    if syllables:
        # Verify each syllable token in provided pronunciation is valid Thai without spaces/foreign chars
        for syl in syllables:
            if any(ch.isspace() or ch not in _ALLOWED_THAI_NAME_CHARS for ch in syl):
                errors.append(
                    f"ไม่ผ่าน Orthography Check: คำอ่านพยางค์ '{syl}' มีอักขระแปลกปลอม"
                )
                break
        return "-".join(syllables), syllables, errors

    if not cleaned_name:
        return "", [], errors

    est_raw = syllable_tokenize(
        cleaned_name, engine=SYLLABLE_ENGINE, keep_whitespace=False
    )
    est_syllables = [_clean(s) for s in est_raw if _clean(s)]
    if not est_syllables:
        est_syllables = [cleaned_name]
    return "-".join(est_syllables), est_syllables, errors


def _check_orthographic_stem_clash(
    cleaned_name: str,
    existing_character_names: list[str],
    *,
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> list[str]:
    """Supplementary check comparing PyThaiNLP orthographic syllables (e.g., 'กนก' in 'กนกธารา' vs 'กนกพร')."""
    if not cleaned_name or not existing_character_names or (not check_prefix and not check_suffix):
        return []

    cand_tokens = [
        _clean(s)
        for s in syllable_tokenize(cleaned_name, engine=SYLLABLE_ENGINE, keep_whitespace=False)
        if _clean(s)
    ]
    if not cand_tokens:
        return []

    cand_first = cand_tokens[0]
    cand_last = cand_tokens[-1]
    reasons: list[str] = []

    for ex_name in existing_character_names:
        ex_clean = _clean(ex_name)
        if not ex_clean:
            continue
        ex_tokens = [
            _clean(s)
            for s in syllable_tokenize(ex_clean, engine=SYLLABLE_ENGINE, keep_whitespace=False)
            if _clean(s)
        ]
        if not ex_tokens:
            continue
        if check_prefix and cand_first == ex_tokens[0]:
            reasons.append(
                f"ไม่ผ่าน Sound Clash Check: พยางค์ต้นรูปคำ '{cand_first}' ซ้ำกับ '{ex_clean}'"
            )
        if check_suffix and cand_last == ex_tokens[-1]:
            reasons.append(
                f"ไม่ผ่าน Sound Clash Check: พยางค์ท้ายรูปคำ '{cand_last}' ซ้ำกับ '{ex_clean}'"
            )

    return reasons


def validate_synthesized_name(
    name: str,
    *,
    pronunciation: str | None = None,
    morpheme_breakdown: list[dict[str, Any]] | None = None,
    morphological_rule: str | None = None,
    combined_meaning: str | None = None,
    allowed_chunk_ids: Iterable[str] | None = None,
    allowed_chunks_by_id: dict[str, dict[str, Any]] | None = None,
    existing_character_names: list[str] | None = None,
    syllable_range: tuple[int, int] = (2, 4),
    corpus_names: set[str] | None = None,
    name_lookup: dict[str, dict[str, Any]] | None = None,
    filter_mode: str = "phonetic",
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> dict[str, Any]:
    """Validate a synthesized Thai name against all 5 anti-hallucination and linguistic rules.

    Returns:
      {
        "is_valid": bool,
        "rejection_reasons": list[str],
        "syllable_count": int,
        "pronunciation": str,
      }
    """
    rejection_reasons: list[str] = []

    if name_lookup is None:
        name_lookup = load_corpus_name_lookup()
    if corpus_names is None:
        corpus_names = set(name_lookup.keys())

    raw_name = "" if name is None else str(name).strip()
    cleaned_name = _clean(raw_name)

    # (3a) Orthographic Check (run before normalize() masks invalid stacked marks)
    ortho_errors = check_thai_orthography(raw_name)
    rejection_reasons.extend(ortho_errors)

    resolved_pron, syllables, pron_errors = _resolve_pronunciation_and_syllables(
        cleaned_name if not ortho_errors else "",
        pronunciation,
    )
    rejection_reasons.extend(pron_errors)
    syllable_count = len(syllables)

    # (3b) Length / Syllable Range Check
    min_syl, max_syl = int(syllable_range[0]), int(syllable_range[1])
    if syllable_count < min_syl or syllable_count > max_syl:
        rejection_reasons.append(
            f"ไม่ผ่าน Length Check: จำนวนพยางค์ ({syllable_count}) ไม่อยู่ในช่วง {min_syl}-{max_syl} พยางค์"
        )

    # (1) Novelty Check (must not duplicate any of the 1,125 names in names_chunks.json)
    if cleaned_name and cleaned_name in corpus_names:
        rejection_reasons.append(
            f"ไม่ผ่าน Novelty Check: ชื่อ '{cleaned_name}' มีอยู่แล้วในคลังข้อมูล (ซ้ำกับชื่อจริงในระบบ)"
        )

    # (5) Morpheme Completeness Check (>= 2 morphemes with meanings and morphological_rule)
    rule_clean = _clean(morphological_rule)
    if not rule_clean:
        rejection_reasons.append(
            "ไม่ผ่าน Morpheme Completeness: ไม่ได้ระบุกติกาการสร้างคำ (morphological_rule)"
        )

    if not isinstance(morpheme_breakdown, list) or len(morpheme_breakdown) < 2:
        count = len(morpheme_breakdown) if isinstance(morpheme_breakdown, list) else 0
        rejection_reasons.append(
            f"ไม่ผ่าน Morpheme Completeness: ต้องมีหน่วยคำอย่างน้อย 2 หน่วยคำ (พบ {count} หน่วยคำ)"
        )
        breakdown_items: list[dict[str, Any]] = (
            morpheme_breakdown if isinstance(morpheme_breakdown, list) else []
        )
    else:
        breakdown_items = morpheme_breakdown

    for idx, item in enumerate(breakdown_items, start=1):
        if not isinstance(item, dict):
            rejection_reasons.append(
                f"ไม่ผ่าน Morpheme Completeness: หน่วยคำลำดับที่ {idx} มีรูปแบบข้อมูลไม่ถูกต้อง"
            )
            continue
        if not _clean(item.get("morpheme")) or not _clean(item.get("meaning")):
            rejection_reasons.append(
                f"ไม่ผ่าน Morpheme Completeness: หน่วยคำลำดับที่ {idx} ขาด morpheme หรือ meaning"
            )

    if combined_meaning is not None and not _clean(combined_meaning):
        rejection_reasons.append(
            "ไม่ผ่าน Morpheme Completeness: ความหมายรวม (combined_meaning) เป็นค่าว่าง"
        )

    # (2) Source Grounding Check (all source_ids must exist in allowed_chunk_ids)
    allowed_id_set = (
        {_clean(cid) for cid in allowed_chunk_ids if _clean(cid)}
        if allowed_chunk_ids is not None
        else set()
    )
    if allowed_chunks_by_id:
        allowed_id_set |= {_clean(cid) for cid in allowed_chunks_by_id.keys() if _clean(cid)}

    for idx, item in enumerate(breakdown_items, start=1):
        if not isinstance(item, dict):
            continue
        src_id = _clean(item.get("source_id"))
        src_name = _clean(item.get("source_name"))
        if not src_id:
            rejection_reasons.append(
                f"ไม่ผ่าน Source Grounding Check: หน่วยคำลำดับที่ {idx} ไม่ได้ระบุ source_id"
            )
            continue
        if src_id not in allowed_id_set:
            rejection_reasons.append(
                f"ไม่ผ่าน Source Grounding Check: source_id '{src_id}' ไม่อยู่ในชุด Top-K ที่ RAG ดึงมาในรอบนี้"
            )
            continue
        if allowed_chunks_by_id and src_id in allowed_chunks_by_id and src_name:
            expected_name = _clean(allowed_chunks_by_id[src_id].get("name"))
            if expected_name and src_name != expected_name:
                rejection_reasons.append(
                    f"ไม่ผ่าน Source Grounding Check: source_name '{src_name}' ไม่ตรงกับชื่อจริงของ {src_id} ('{expected_name}')"
                )

    # (4) Sound Clash (3-layer) & Taboo Phonetic Filter
    if cleaned_name and not ortho_errors:
        mode_norm = (filter_mode or "phonetic").strip().lower()
        if mode_norm not in ("phonetic", "orthographic", "none"):
            raise ValueError(
                f"Unsupported filter_mode '{filter_mode}'. Choose 'phonetic', 'orthographic', or 'none'."
            )

        cleaned_existing = [_clean(n) for n in (existing_character_names or []) if _clean(n)]
        if cleaned_existing:
            cand_record = {
                "name": cleaned_name,
                "pronunciation": resolved_pron,
                "soundex": soundex(cleaned_name, engine=SOUNDEX_ENGINE),
            }
            _, sc_rejected = filter_sound_clash(
                [cand_record],
                existing_names=cleaned_existing,
                name_lookup=name_lookup,
                filter_mode=mode_norm,
                check_prefix=check_prefix,
                check_suffix=check_suffix,
            )
            if sc_rejected:
                if mode_norm == "phonetic":
                    label = "Sound Clash Check (3-Layer)"
                elif mode_norm == "orthographic":
                    label = "Position-Aware Check (Orthographic)"
                else:
                    label = "Exact-Match Check (Allow Overlap)"
                rejection_reasons.append(
                    f"ไม่ผ่าน {label}: {sc_rejected[0]['reason']}"
                )
            elif mode_norm in ("phonetic", "orthographic"):
                stem_clashes = _check_orthographic_stem_clash(
                    cleaned_name,
                    cleaned_existing,
                    check_prefix=True if mode_norm == "phonetic" else check_prefix,
                    check_suffix=True if mode_norm == "phonetic" else check_suffix,
                )
                rejection_reasons.extend(stem_clashes)

        taboo_reasons = check_taboo_phonetics(
            cleaned_name,
            pronunciation=resolved_pron,
        )
        rejection_reasons.extend(taboo_reasons)

    # Deduplicate rejection reasons while preserving order
    deduped_reasons = list(dict.fromkeys(rejection_reasons))

    return {
        "is_valid": len(deduped_reasons) == 0,
        "rejection_reasons": deduped_reasons,
        "syllable_count": syllable_count,
        "pronunciation": resolved_pron,
    }


def validate_existing_recommendations(
    recommendations: list[dict[str, Any]],
    *,
    allowed_chunks_by_id: dict[str, dict[str, Any]],
    allowed_chunk_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate LLM-selected existing names against the retrieved Top-K corpus chunks.

    Ensures every chunk_id exists in allowed_chunk_ids and every name matches the
    ground-truth chunk name, then hydrates meaning/pronunciation/scores directly
    from the corpus chunk so the LLM cannot alter real meanings.
    """
    allowed_ids = (
        {_clean(cid) for cid in allowed_chunk_ids if _clean(cid)}
        if allowed_chunk_ids is not None
        else set(allowed_chunks_by_id.keys())
    )

    valid_recommendations: list[dict[str, Any]] = []
    rejected_recommendations: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for rec in recommendations or []:
        if not isinstance(rec, dict):
            rejected_recommendations.append(
                {
                    "raw": rec,
                    "rejection_reasons": ["รูปแบบข้อมูลคำแนะนำไม่ถูกต้อง"],
                }
            )
            continue

        cid = _clean(rec.get("chunk_id") or rec.get("id"))
        rec_name = _clean(rec.get("name"))
        reasons: list[str] = []

        if not cid:
            reasons.append("ไม่ระบุ chunk_id")
        elif cid not in allowed_ids or cid not in allowed_chunks_by_id:
            reasons.append(
                f"chunk_id '{cid}' ไม่อยู่ในชุด Top-K ที่ RAG ดึงมาในรอบนี้ (Hallucinated ID)"
            )
        else:
            ground_truth = allowed_chunks_by_id[cid]
            gt_name = _clean(ground_truth.get("name"))
            if rec_name != gt_name:
                reasons.append(
                    f"ชื่อ '{rec_name}' ไม่ตรงกับข้อมูลจริงของ {cid} ('{gt_name}')"
                )
            elif cid in seen_ids:
                reasons.append(f"chunk_id '{cid}' ซ้ำกันในรายการแนะนำ")

            # Check if LLM passed a modified meaning field explicitly
            if rec.get("meaning") is not None:
                rec_meaning = _clean(rec.get("meaning"))
                gt_meaning = _clean(ground_truth.get("meaning"))
                if rec_meaning and rec_meaning != gt_meaning:
                    reasons.append(
                        f"ความหมายที่ LLM ระบุไม่ตรงกับคลังจริงของ {cid}"
                    )

        if reasons:
            rejected_recommendations.append(
                {
                    "chunk_id": cid,
                    "name": rec_name,
                    "reason": rec.get("reason"),
                    "rejection_reasons": reasons,
                }
            )
            continue

        seen_ids.add(cid)
        gt = allowed_chunks_by_id[cid]
        valid_recommendations.append(
            {
                "chunk_id": gt["chunk_id"],
                "name": gt["name"],
                "pronunciation": gt["pronunciation"],
                "syllable_count": gt["syllable_count"],
                "meaning": gt["meaning"],
                "gender": gt["gender"],
                "gender_tier": gt.get("gender_tier"),
                "gender_tier_label": gt.get("gender_tier_label"),
                "soundex": gt["soundex"],
                "raw_cosine_score": gt.get("raw_cosine_score"),
                "bm25_score": gt.get("bm25_score"),
                "rrf_score": gt.get("rrf_score"),
                "reason": _clean(rec.get("reason")),
            }
        )

    return {
        "valid_recommendations": valid_recommendations,
        "rejected_recommendations": rejected_recommendations,
        "all_valid": len(rejected_recommendations) == 0,
    }


def validate_synthesized_candidates(
    candidates: list[dict[str, Any]],
    *,
    allowed_chunk_ids: Iterable[str],
    allowed_chunks_by_id: dict[str, dict[str, Any]] | None = None,
    existing_character_names: list[str] | None = None,
    syllable_range: tuple[int, int] = (2, 4),
    corpus_names: set[str] | None = None,
    name_lookup: dict[str, dict[str, Any]] | None = None,
    filter_mode: str = "phonetic",
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate a batch of synthesized name candidates, deduplicating identical names."""
    if name_lookup is None:
        name_lookup = load_corpus_name_lookup()
    if corpus_names is None:
        corpus_names = set(name_lookup.keys())

    valid_list: list[dict[str, Any]] = []
    rejected_list: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for cand in candidates or []:
        if not isinstance(cand, dict):
            rejected_list.append(
                {
                    "raw": cand,
                    "is_valid": False,
                    "rejection_reasons": ["รูปแบบข้อมูลชื่อผสมไม่ถูกต้อง"],
                }
            )
            continue

        cand_name_clean = _clean(cand.get("name"))
        if cand_name_clean and cand_name_clean in seen_names:
            rejected_list.append(
                {
                    **cand,
                    "is_valid": False,
                    "rejection_reasons": [
                        f"ชื่อผสมซ้ำซ้อนภายในชุดคำตอบเดียวกัน ('{cand_name_clean}')"
                    ],
                }
            )
            continue

        result = validate_synthesized_name(
            cand.get("name", ""),
            pronunciation=cand.get("pronunciation"),
            morpheme_breakdown=cand.get("morpheme_breakdown"),
            morphological_rule=cand.get("morphological_rule"),
            combined_meaning=cand.get("combined_meaning"),
            allowed_chunk_ids=allowed_chunk_ids,
            allowed_chunks_by_id=allowed_chunks_by_id,
            existing_character_names=existing_character_names,
            syllable_range=syllable_range,
            corpus_names=corpus_names,
            name_lookup=name_lookup,
            filter_mode=filter_mode,
            check_prefix=check_prefix,
            check_suffix=check_suffix,
        )

        enriched = {
            **cand,
            "pronunciation": result["pronunciation"],
            "syllable_count": result["syllable_count"],
            "is_valid": result["is_valid"],
            "rejection_reasons": result["rejection_reasons"],
        }

        if result["is_valid"]:
            seen_names.add(cand_name_clean)
            valid_list.append(enriched)
        else:
            rejected_list.append(enriched)

    return valid_list, rejected_list
