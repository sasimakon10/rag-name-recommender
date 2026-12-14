"""Linguistic filtering and soft gender prioritization for Thai character names.

Provides:
- Tiered Gender Filter: soft prioritization so minority genders (e.g., ชาย) never get empty results.
- 3-Layer Sound Clash Filter: checks udom83 soundex, first syllable, and last syllable against
  existing character names in the story, recording detailed rejection reasons.
- Syllable Filter: filters candidates by min_syllables and/or max_syllables.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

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

SOUNDEX_ENGINE = "udom83"
SYLLABLE_ENGINE = "dict"

DASH_VARIANTS_PATTERN = re.compile(r"\s*[-–—−]+\s*")
MULTI_SPACE_PATTERN = re.compile(r"\s+")

# Taboo / inauspicious / vulgar Thai syllables and written roots for character naming.
TABOO_SYLLABLES: frozenset[str] = frozenset(
    {
        "ตาย",
        "ผี",
        "ศพ",
        "สบ",
        "โศก",
        "โสก",
        "ทุกข์",
        "ทุก",
        "เศร้า",
        "เส้า",
        "แค้น",
        "ซวย",
        "บาป",
        "เปรต",
        "ทราม",
        "ซาม",
        "ชั่ว",
        "เลว",
        "โฉด",
        "ขี้",
        "ตด",
        "เย็ด",
        "หี",
        "ควย",
        "เหี้ย",
        "สัส",
        "มึง",
        "กู",
        "ห่า",
        "บ้า",
        "โง่",
        "ถ่อย",
        "ร่าน",
        "แรด",
    }
)

TABOO_SUBSTRINGS: tuple[str, ...] = (
    "ตาย",
    "ศพ",
    "มรณ",
    "พินาศ",
    "วิบัติ",
    "อัปมงคล",
    "อาฆาต",
    "นรก",
    "เปรต",
    "หายนะ",
    "อัปยศ",
    "มลทิน",
    "ทราม",
    "โฉด",
    "เย็ด",
    "ควย",
    "เหี้ย",
    "สถุน",
    "ดอกทอง",
)

GENDER_ALIASES = {
    "ชาย": "ชาย",
    "male": "ชาย",
    "m": "ชาย",
    "หญิง": "หญิง",
    "female": "หญิง",
    "f": "หญิง",
    "ได้ทั้งชายและหญิง": "ได้ทั้งชายและหญิง",
    "กลาง": "ได้ทั้งชายและหญิง",
    "unisex": "ได้ทั้งชายและหญิง",
    "ทั้งหมด": None,
    "ไม่จำกัด": None,
    "all": None,
    "any": None,
    "": None,
}


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = normalize(str(value).strip())
    return MULTI_SPACE_PATTERN.sub(" ", text).strip()


def extract_syllables(pronunciation: str | None) -> list[str]:
    """Split a normalized pronunciation string (e.g. 'ปา-ริ-ดา-ริน') into syllables."""
    cleaned = _clean_text(pronunciation)
    if not cleaned:
        return []
    cleaned = DASH_VARIANTS_PATTERN.sub("-", cleaned).strip("-")
    return [s.strip() for s in cleaned.split("-") if s.strip()]


def estimate_name_profile(
    name: str,
    name_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve pronunciation, syllables, and udom83 soundex for an existing character name.

    Uses dataset metadata when available; falls back to PyThaiNLP for custom names
    outside the corpus.
    """
    cleaned_name = _clean_text(name)
    if name_lookup and cleaned_name in name_lookup:
        rec = name_lookup[cleaned_name]
        pron = _clean_text(rec.get("pronunciation"))
        syllables = extract_syllables(pron)
        sx = _clean_text(rec.get("soundex")) or soundex(
            cleaned_name, engine=SOUNDEX_ENGINE
        )
        source = "dataset"
    else:
        raw_syllables = syllable_tokenize(
            cleaned_name, engine=SYLLABLE_ENGINE, keep_whitespace=False
        )
        syllables = [_clean_text(s) for s in raw_syllables if _clean_text(s)]
        if not syllables and cleaned_name:
            syllables = [cleaned_name]
        pron = "-".join(syllables)
        sx = soundex(cleaned_name, engine=SOUNDEX_ENGINE) if cleaned_name else ""
        source = "pythainlp_estimated"

    return {
        "name": cleaned_name,
        "pronunciation": pron,
        "syllables": syllables,
        "first_syllable": syllables[0] if syllables else "",
        "last_syllable": syllables[-1] if syllables else "",
        "soundex": sx,
        "profile_source": source,
    }


def normalize_target_gender(target_gender: str | None) -> str | None:
    """Normalize user-provided gender filter string to canonical dataset labels."""
    if target_gender is None:
        return None
    key = _clean_text(target_gender).lower()
    if key in GENDER_ALIASES:
        return GENDER_ALIASES[key]
    cleaned = _clean_text(target_gender)
    if cleaned in GENDER_ALIASES:
        return GENDER_ALIASES[cleaned]
    return cleaned


def get_gender_tier(
    candidate_gender: str | None,
    target_gender: str | None,
) -> tuple[int, str]:
    """Return (tier_number, tier_label) for soft gender prioritization."""
    canonical_target = normalize_target_gender(target_gender)
    cand_g = _clean_text(candidate_gender) or "ไม่ระบุ"

    if canonical_target is None:
        return 1, "ไม่จำกัดเพศ"

    if canonical_target == "ชาย":
        if cand_g == "ชาย":
            return 1, "Tier 1: ชาย"
        if cand_g in ("ได้ทั้งชายและหญิง", "ไม่ระบุ"):
            return 2, "Tier 2: ได้ทั้งชายและหญิง / ไม่ระบุ"
        return 3, "Tier 3: หญิง (สำรอง)"

    if canonical_target == "หญิง":
        if cand_g == "หญิง":
            return 1, "Tier 1: หญิง"
        if cand_g in ("ได้ทั้งชายและหญิง", "ไม่ระบุ"):
            return 2, "Tier 2: ได้ทั้งชายและหญิง / ไม่ระบุ"
        return 3, "Tier 3: ชาย (สำรอง)"

    if canonical_target == "ได้ทั้งชายและหญิง":
        if cand_g == "ได้ทั้งชายและหญิง":
            return 1, "Tier 1: ได้ทั้งชายและหญิง"
        if cand_g == "ไม่ระบุ":
            return 2, "Tier 2: ไม่ระบุ"
        return 3, "Tier 3: ระบุเพศเฉพาะ (สำรอง)"

    # Generic fallback for any custom gender label
    if cand_g == canonical_target:
        return 1, f"Tier 1: {canonical_target}"
    if cand_g in ("ได้ทั้งชายและหญิง", "ไม่ระบุ"):
        return 2, "Tier 2: ได้ทั้งชายและหญิง / ไม่ระบุ"
    return 3, "Tier 3: อื่นๆ (สำรอง)"


def apply_tiered_gender_filter(
    candidates: list[dict[str, Any]],
    target_gender: str | None,
) -> list[dict[str, Any]]:
    """Soft-prioritize candidates by gender tier while preserving relevance order within each tier.

    Does not discard all options when the preferred gender is scarce in the corpus.
    """
    annotated: list[dict[str, Any]] = []
    for cand in candidates:
        tier, label = get_gender_tier(cand.get("gender"), target_gender)
        item = dict(cand)
        item["gender_tier"] = tier
        item["gender_tier_label"] = label
        annotated.append(item)

    if normalize_target_gender(target_gender) is None:
        return annotated

    # Python's sort is stable, so relevance ranking within each tier is preserved.
    annotated.sort(key=lambda x: x["gender_tier"])
    return annotated


def filter_sound_clash(
    candidates: list[dict[str, Any]],
    existing_names: list[str] | None,
    name_lookup: dict[str, dict[str, Any]] | None = None,
    filter_mode: str = "phonetic",
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter out candidate names that clash with existing character names.

    Modes:
      - 'phonetic' (default): Full 3-Layer Sound Clash Check (soundex, prefix, suffix) + Exact Match.
      - 'orthographic': Exact Match is always blocked; prefix/suffix blocking is controlled by
        `check_prefix` and `check_suffix` (soundex is not checked).
      - 'none': Exact Match only (allows phonetic/syllable overlap).

    Returns:
      (passed_candidates, rejected_log)
    """
    mode_norm = (filter_mode or "phonetic").strip().lower()
    if mode_norm not in ("phonetic", "orthographic", "none"):
        raise ValueError(
            f"Unsupported filter_mode '{filter_mode}'. Choose 'phonetic', 'orthographic', or 'none'."
        )

    effective_prefix = (
        True if mode_norm == "phonetic" else (bool(check_prefix) if mode_norm == "orthographic" else False)
    )
    effective_suffix = (
        True if mode_norm == "phonetic" else (bool(check_suffix) if mode_norm == "orthographic" else False)
    )
    effective_soundex = mode_norm == "phonetic"

    cleaned_existing = [_clean_text(n) for n in (existing_names or []) if _clean_text(n)]
    if not cleaned_existing:
        return [dict(c) for c in candidates], []

    existing_profiles = [
        estimate_name_profile(name, name_lookup=name_lookup)
        for name in cleaned_existing
    ]

    passed: list[dict[str, Any]] = []
    rejected_log: list[dict[str, Any]] = []

    for cand in candidates:
        cand_name = _clean_text(cand.get("name"))
        cand_pron = _clean_text(cand.get("pronunciation"))
        cand_syllables = extract_syllables(cand_pron)
        if not cand_syllables and cand_name:
            profile = estimate_name_profile(cand_name, name_lookup=name_lookup)
            cand_pron = profile["pronunciation"]
            cand_syllables = profile["syllables"]

        cand_first = cand_syllables[0] if cand_syllables else ""
        cand_last = cand_syllables[-1] if cand_syllables else ""
        cand_soundex = _clean_text(cand.get("soundex")) or (
            soundex(cand_name, engine=SOUNDEX_ENGINE) if cand_name else ""
        )

        clashes: list[dict[str, Any]] = []
        for ex in existing_profiles:
            triggered_layers: list[str] = []
            details: list[str] = []

            if (
                effective_soundex
                and cand_soundex
                and ex["soundex"]
                and cand_soundex == ex["soundex"]
            ):
                triggered_layers.append("Layer 1: soundex(udom83)")
                details.append(
                    f"Layer 1 soundex(udom83) ตรงกัน ({cand_soundex}) กับ '{ex['name']}'"
                )

            if (
                effective_prefix
                and cand_first
                and ex["first_syllable"]
                and cand_first == ex["first_syllable"]
            ):
                triggered_layers.append("Layer 2: พยางค์แรก")
                details.append(
                    f"Layer 2 พยางค์แรกตรงกัน ('{cand_first}') กับ '{ex['name']}' ({ex['pronunciation']})"
                )

            if (
                effective_suffix
                and cand_last
                and ex["last_syllable"]
                and cand_last == ex["last_syllable"]
            ):
                triggered_layers.append("Layer 3: พยางค์สุดท้าย")
                details.append(
                    f"Layer 3 พยางค์สุดท้ายตรงกัน ('{cand_last}') กับ '{ex['name']}' ({ex['pronunciation']})"
                )

            if (
                not triggered_layers
                and cand_name
                and ex["name"]
                and cand_name == ex["name"]
            ):
                triggered_layers.append("Exact Match: ชื่อซ้ำตรงตัว")
                details.append(
                    f"ชื่อซ้ำตรงตัว ('{cand_name}') กับ '{ex['name']}'"
                )

            if triggered_layers:
                clashes.append(
                    {
                        "existing_name": ex["name"],
                        "existing_pronunciation": ex["pronunciation"],
                        "existing_soundex": ex["soundex"],
                        "layers": triggered_layers,
                        "details": details,
                    }
                )

        if clashes:
            all_details = [d for c in clashes for d in c["details"]]
            rejected_log.append(
                {
                    "chunk_id": cand.get("chunk_id"),
                    "name": cand_name,
                    "pronunciation": cand_pron,
                    "soundex": cand_soundex,
                    "meaning": cand.get("meaning"),
                    "gender": cand.get("gender"),
                    "raw_cosine_score": cand.get("raw_cosine_score"),
                    "bm25_score": cand.get("bm25_score"),
                    "rrf_score": cand.get("rrf_score"),
                    "clashes": clashes,
                    "reason": " ; ".join(all_details),
                }
            )
        else:
            passed.append(dict(cand))

    return passed, rejected_log


def filter_by_syllables(
    candidates: list[dict[str, Any]],
    min_syllables: int | None = None,
    max_syllables: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter candidates by inclusive syllable count range [min_syllables, max_syllables].

    Returns:
      (passed_candidates, rejected_log)
    """
    if min_syllables is None and max_syllables is None:
        return [dict(c) for c in candidates], []

    passed: list[dict[str, Any]] = []
    rejected_log: list[dict[str, Any]] = []

    for cand in candidates:
        syl_count = cand.get("syllable_count")
        if syl_count is None:
            syl_count = len(extract_syllables(cand.get("pronunciation")))

        if min_syllables is not None and syl_count < min_syllables:
            rejected_log.append(
                {
                    "chunk_id": cand.get("chunk_id"),
                    "name": cand.get("name"),
                    "syllable_count": syl_count,
                    "reason": f"จำนวนพยางค์น้อยกว่าเกณฑ์ ({syl_count} < {min_syllables})",
                }
            )
            continue

        if max_syllables is not None and syl_count > max_syllables:
            rejected_log.append(
                {
                    "chunk_id": cand.get("chunk_id"),
                    "name": cand.get("name"),
                    "syllable_count": syl_count,
                    "reason": f"จำนวนพยางค์มากกว่าเกณฑ์ ({syl_count} > {max_syllables})",
                }
            )
            continue

        passed.append(dict(cand))

    return passed, rejected_log


def check_taboo_phonetics(
    name: str,
    pronunciation: str | None = None,
) -> list[str]:
    """Check a Thai name and its pronunciation for taboo, inauspicious, or awkward phonetic patterns.

    Returns a list of violation descriptions (empty if clean).
    """
    cleaned_name = _clean_text(name)
    cleaned_pron = _clean_text(pronunciation)
    syllables = extract_syllables(cleaned_pron)
    if not syllables and cleaned_name:
        raw_syls = syllable_tokenize(
            cleaned_name, engine=SYLLABLE_ENGINE, keep_whitespace=False
        )
        syllables = [_clean_text(s) for s in raw_syls if _clean_text(s)]

    reasons: list[str] = []

    matched_substrings = [sub for sub in TABOO_SUBSTRINGS if sub in cleaned_name]
    if matched_substrings:
        reasons.append(
            f"Taboo Phonetic Filter: พบคำ/ความหมายไม่เป็นมงคลในชื่อ ({', '.join(matched_substrings)})"
        )

    matched_syls = [syl for syl in syllables if syl in TABOO_SYLLABLES]
    if matched_syls:
        reasons.append(
            f"Taboo Phonetic Filter: พยางค์เสียงพ้องคำต้องห้าม ({', '.join(matched_syls)})"
        )

    # Reject 3+ identical consecutive syllables (stuttered / unnatural synthesis)
    for idx in range(len(syllables) - 2):
        if syllables[idx] == syllables[idx + 1] == syllables[idx + 2]:
            reasons.append(
                f"Taboo Phonetic Filter: เสียงพยางค์ซ้ำติดกันผิดธรรมชาติ ('{syllables[idx]}')"
            )
            break

    return reasons


def filter_taboo_phonetics(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter candidate dicts through the Taboo Phonetic Filter."""
    passed: list[dict[str, Any]] = []
    rejected_log: list[dict[str, Any]] = []

    for cand in candidates:
        reasons = check_taboo_phonetics(
            cand.get("name", ""),
            pronunciation=cand.get("pronunciation"),
        )
        if reasons:
            rejected_log.append(
                {
                    "chunk_id": cand.get("chunk_id"),
                    "name": _clean_text(cand.get("name")),
                    "pronunciation": _clean_text(cand.get("pronunciation")),
                    "reason": " ; ".join(reasons),
                }
            )
        else:
            passed.append(dict(cand))

    return passed, rejected_log
