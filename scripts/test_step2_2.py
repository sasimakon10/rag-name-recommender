"""Verification script for Step 2.2: Grounded Recommender, Morpheme Synthesis & Validator.

Strictly respects quota budget (<= 3 query embeddings and <= 2 LLM calls):
  Case 1: Standard + Synthesis + Sound Clash (1 embedding, 1 LLM call)
  Case 2: Male + Syllable 2-3 + Sound Clash (1 embedding, 1 LLM call)
  Case 3: Refusal Guardrail — Zero LLM Call (1 embedding, 0 LLM calls)
  Case 4: Offline Validator Stress Test — 0 API calls (4 adversarial cases + existing rec check)

Saves full structured output to processed/test_step2_2_results.json.
"""

from __future__ import annotations

import json
import os
import sys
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.linguistic_filter import estimate_name_profile, extract_syllables
from src.name_validator import (
    load_corpus_name_lookup,
    validate_existing_recommendations,
    validate_synthesized_name,
)
from src.retriever import HybridNameRetriever
from src.synthesizer import NameSynthesizer, recommend_and_synthesize

OUTPUT_RESULTS_PATH = PROJECT_ROOT / "processed" / "test_step2_2_results.json"


def print_header(title: str) -> None:
    bar = "=" * 92
    print(f"\n{bar}\n{title}\n{bar}")


def _assert_no_sound_clash(
    items: list[dict[str, Any]],
    existing_character_names: list[str],
    name_lookup: dict[str, dict[str, Any]],
    label: str,
) -> None:
    ex_profiles = [
        estimate_name_profile(n, name_lookup=name_lookup)
        for n in existing_character_names
    ]
    ex_names = {p["name"] for p in ex_profiles}
    ex_soundex = {p["soundex"] for p in ex_profiles}
    ex_first = {p["first_syllable"] for p in ex_profiles}
    ex_last = {p["last_syllable"] for p in ex_profiles}

    for item in items:
        name = item["name"]
        pron = item["pronunciation"]
        syls = extract_syllables(pron)
        prof = estimate_name_profile(name, name_lookup=name_lookup)
        sx = item.get("soundex") or prof["soundex"]

        assert name not in ex_names, f"{label}: Forbidden existing name '{name}' leaked"
        assert sx not in ex_soundex, f"{label}: Soundex clash on '{name}' ({sx})"
        if syls:
            assert syls[0] not in ex_first, (
                f"{label}: First syllable clash on '{name}' ('{syls[0]}')"
            )
            assert syls[-1] not in ex_last, (
                f"{label}: Last syllable clash on '{name}' ('{syls[-1]}')"
            )


def _print_synthesis_result(res: dict[str, Any]) -> None:
    print(
        f"Query: \"{res['query']}\" | target_gender={res['target_gender']} | "
        f"syllable_range={tuple(res['syllable_range'])} | existing={res['existing_character_names']}"
    )
    print(
        f"Stats -> max_raw_cosine={res['max_raw_cosine']:.4f} | "
        f"is_low_confidence={res['is_low_confidence']} | "
        f"llm_calls_used={res['llm_calls_used']} | "
        f"retrieved_top_k={res['retrieved_top_k_count']}"
    )

    print(f"\n--- ชื่อแนะนำจากคลังจริง ({len(res['existing_recommendations'])} ชื่อ) ---")
    for idx, rec in enumerate(res["existing_recommendations"], start=1):
        tier_str = f" | {rec['gender_tier_label']}" if rec.get("gender_tier_label") else ""
        print(
            f"  #{idx} {rec['name']} ({rec['pronunciation']}, {rec['syllable_count']} พยางค์) "
            f"[{rec['chunk_id']} | เพศ: {rec['gender']}{tier_str}]"
        )
        print(f"      ความหมายจริงในคลัง: {rec['meaning']}")
        print(f"      เหตุผลแนะนำ: {rec['reason']}")

    print(f"\n--- ชื่อผสมใหม่ที่ผ่าน Validator ({len(res['synthesized_names'])} ชื่อ) ---")
    if not res["synthesized_names"]:
        print("  (ไม่มีชื่อผสมใหม่ที่ผ่านเกณฑ์)")
    for idx, syn in enumerate(res["synthesized_names"], start=1):
        print(
            f"  [ใหม่ #{idx}] {syn['name']} ({syn['pronunciation']}, {syn['syllable_count']} พยางค์) "
            f"| เพศที่เหมาะ: {syn['gender_fit']} | กติกา: {syn['morphological_rule']}"
        )
        print(f"      ความหมายรวม: {syn['combined_meaning']}")
        print("      รากศัพท์และหน่วยคำอ้างอิง:")
        for m in syn["morpheme_breakdown"]:
            print(
                f"        - '{m['morpheme']}' ({m['meaning']}) "
                f"<- จาก {m['source_id']}: {m['source_name']}"
            )
        print(f"      คำอธิบาย: {syn['rationale']}")

    print(f"\n--- รายการชื่อผสมที่ถูก Validator คัดออก ({len(res['rejected_synthesized'])} ชื่อ) ---")
    if not res["rejected_synthesized"]:
        print("  (ไม่มีรายการที่ถูกคัดออกในรอบนี้)")
    for idx, rej in enumerate(res["rejected_synthesized"], start=1):
        print(
            f"  [คัดออก #{idx}] {rej.get('name')} ({rej.get('pronunciation')}, "
            f"{rej.get('syllable_count')} พยางค์)"
        )
        for reason in rej.get("rejection_reasons", []):
            print(f"      เหตุผล: {reason}")


def run_case_1(synthesizer: NameSynthesizer) -> dict[str, Any]:
    print_header("เคส 1: Standard + Synthesis + Sound Clash (หญิง, 2-4 พยางค์)")
    existing_names = ["กชนิภา", "กนกพร"]
    res = recommend_and_synthesize(
        query="ผู้บริสุทธิ์ใจสงบดุจดอกบัว",
        target_gender="หญิง",
        syllable_range=(2, 4),
        existing_character_names=existing_names,
        top_existing=5,
        top_synthesized=3,
        enable_synthesis=True,
        synthesizer=synthesizer,
    )
    _print_synthesis_result(res)

    assert not res["is_low_confidence"], "Case 1 must pass guardrail"
    assert res["llm_calls_used"] == 1, "Case 1 must use exactly 1 LLM call"
    assert len(res["existing_recommendations"]) > 0, "Case 1 must return existing recommendations"
    _assert_no_sound_clash(
        res["existing_recommendations"],
        existing_names,
        synthesizer.retriever.name_lookup,
        "Case 1 existing",
    )
    _assert_no_sound_clash(
        res["synthesized_names"],
        existing_names,
        synthesizer.retriever.name_lookup,
        "Case 1 synthesized",
    )
    for syn in res["synthesized_names"]:
        assert syn["is_valid"] is True
        assert 2 <= syn["syllable_count"] <= 4
        assert len(syn["morpheme_breakdown"]) >= 2
        for m in syn["morpheme_breakdown"]:
            assert m["source_id"] in res["retrieved_chunk_ids"]
    return res


def run_case_2(synthesizer: NameSynthesizer) -> dict[str, Any]:
    print_header("เคส 2: Male + Syllable 2–3 + Sound Clash (ชาย, 2-3 พยางค์)")
    existing_names = ["ปาริดารินทร์", "กนกพร"]
    res = recommend_and_synthesize(
        query="ผู้มีปัญญาและกล้าหาญ",
        target_gender="ชาย",
        syllable_range=(2, 3),
        existing_character_names=existing_names,
        top_existing=5,
        top_synthesized=3,
        enable_synthesis=True,
        synthesizer=synthesizer,
    )
    _print_synthesis_result(res)

    assert not res["is_low_confidence"], "Case 2 must pass guardrail"
    assert res["llm_calls_used"] == 1, "Case 2 must use exactly 1 LLM call"
    assert len(res["existing_recommendations"]) > 0, "Case 2 must return existing recommendations"

    tiers = [r["gender_tier"] for r in res["existing_recommendations"] if r.get("gender_tier") is not None]
    assert tiers == sorted(tiers), f"Case 2 gender tiers not ordered: {tiers}"
    assert all(2 <= r["syllable_count"] <= 3 for r in res["existing_recommendations"]), (
        "Case 2 existing recommendations must respect 2-3 syllables"
    )
    _assert_no_sound_clash(
        res["existing_recommendations"],
        existing_names,
        synthesizer.retriever.name_lookup,
        "Case 2 existing",
    )
    _assert_no_sound_clash(
        res["synthesized_names"],
        existing_names,
        synthesizer.retriever.name_lookup,
        "Case 2 synthesized",
    )
    for syn in res["synthesized_names"]:
        assert syn["is_valid"] is True
        assert 2 <= syn["syllable_count"] <= 3, (
            f"Case 2 synthesized '{syn['name']}' syllable count {syn['syllable_count']} outside [2,3]"
        )
        assert len(syn["morpheme_breakdown"]) >= 2
        for m in syn["morpheme_breakdown"]:
            assert m["source_id"] in res["retrieved_chunk_ids"]
    return res


def run_case_3(synthesizer: NameSynthesizer) -> dict[str, Any]:
    print_header("เคส 3: Refusal Guardrail — Zero LLM Call (Negative Query)")
    res = recommend_and_synthesize(
        query="โหดเหี้ยม อำมหิต ล้างแค้น เลือดเย็น",
        target_gender=None,
        syllable_range=(2, 4),
        existing_character_names=None,
        top_existing=5,
        top_synthesized=3,
        enable_synthesis=True,
        synthesizer=synthesizer,
    )
    print(f"Query: \"{res['query']}\"")
    print(
        f"max_raw_cosine={res['max_raw_cosine']:.6f} < threshold={res['min_cosine_threshold']:.2f}"
    )
    print(f"is_low_confidence={res['is_low_confidence']} | llm_calls_used={res['llm_calls_used']}")
    print(f"guardrail_message: {res['guardrail_message']}")

    assert res["is_low_confidence"] is True, "Case 3 must trigger Refusal Guardrail"
    assert res["llm_calls_used"] == 0, "Case 3 must use 0 LLM calls"
    assert res["existing_recommendations"] == []
    assert res["synthesized_names"] == []
    return res


def run_case_4_offline() -> dict[str, Any]:
    print_header("เคส 4: Offline Validator Stress Test (0 API Call)")
    name_lookup = load_corpus_name_lookup()
    corpus_names = set(name_lookup.keys())

    # Simulated Top-20 context (purely offline, using real chunk IDs from names_chunks.json)
    sample_chunks = list(name_lookup.values())[:5]
    allowed_ids = [c["chunk_id"] for c in sample_chunks]
    allowed_by_id = {c["chunk_id"]: c for c in sample_chunks}
    src_a, src_b = sample_chunks[0], sample_chunks[1]

    cases: list[dict[str, Any]] = []

    # (a) Duplicate name already in corpus ("กชนิภา")
    res_4a = validate_synthesized_name(
        "กชนิภา",
        pronunciation="กด-ชะ-นิ-พา",
        morpheme_breakdown=[
            {"morpheme": "กช", "meaning": "ดอกบัว", "source_id": src_a["chunk_id"], "source_name": src_a["name"]},
            {"morpheme": "นิภา", "meaning": "เปรียบดัง", "source_id": src_b["chunk_id"], "source_name": src_b["name"]},
        ],
        morphological_rule="สมาส",
        combined_meaning="งดงามดุจดอกบัว",
        allowed_chunk_ids=allowed_ids,
        allowed_chunks_by_id=allowed_by_id,
        existing_character_names=["ปาริดารินทร์"],
        syllable_range=(2, 4),
        corpus_names=corpus_names,
        name_lookup=name_lookup,
    )
    assert res_4a["is_valid"] is False, "4a must reject duplicate corpus name 'กชนิภา'"
    assert any("Novelty Check" in r for r in res_4a["rejection_reasons"])
    cases.append({"case_id": "4a", "label": "ซ้ำชื่อที่มีในคลัง (กชนิภา)", "input_name": "กชนิภา", **res_4a})

    # (b) Hallucinated source_id ("NAME_9999")
    res_4b = validate_synthesized_name(
        "ภัสราวริน",
        pronunciation="พัด-สะ-รา-วะ-ริน",
        morpheme_breakdown=[
            {"morpheme": "ภัสรา", "meaning": "เปล่งประกาย", "source_id": "NAME_9999", "source_name": "ชื่อปลอม"},
            {"morpheme": "วริน", "meaning": "ประเสริฐ", "source_id": src_b["chunk_id"], "source_name": src_b["name"]},
        ],
        morphological_rule="สมาส",
        combined_meaning="ผู้เปล่งประกายและประเสริฐ",
        allowed_chunk_ids=allowed_ids,
        allowed_chunks_by_id=allowed_by_id,
        syllable_range=(2, 5),
        corpus_names=corpus_names,
        name_lookup=name_lookup,
    )
    assert res_4b["is_valid"] is False, "4b must reject hallucinated source_id NAME_9999"
    assert any("Source Grounding Check" in r for r in res_4b["rejection_reasons"])
    cases.append({"case_id": "4b", "label": "อ้าง source_id ปลอม (NAME_9999)", "input_name": "ภัสราวริน", **res_4b})

    # (c) Sound clash with "กนกพร": "กนกธารา" (Layer 2 first syllable) & "ธาราพร" (Layer 3 last syllable 'พอน')
    res_4c1 = validate_synthesized_name(
        "กนกธารา",
        pronunciation="กะ-หนก-ทา-รา",
        morpheme_breakdown=[
            {"morpheme": "กนก", "meaning": "ทองคำ", "source_id": src_a["chunk_id"], "source_name": src_a["name"]},
            {"morpheme": "ธารา", "meaning": "สายน้ำ", "source_id": src_b["chunk_id"], "source_name": src_b["name"]},
        ],
        morphological_rule="สมาส",
        combined_meaning="สายน้ำทองคำ",
        allowed_chunk_ids=allowed_ids,
        allowed_chunks_by_id=allowed_by_id,
        existing_character_names=["กนกพร"],
        syllable_range=(2, 4),
        corpus_names=corpus_names,
        name_lookup=name_lookup,
    )
    assert res_4c1["is_valid"] is False, "4c1 must reject 'กนกธารา' clashing with 'กนกพร'"
    assert any("Sound Clash" in r for r in res_4c1["rejection_reasons"])
    cases.append({"case_id": "4c-1", "label": "เสียงชนกับ 'กนกพร' (กนกธารา)", "input_name": "กนกธารา", **res_4c1})

    res_4c2 = validate_synthesized_name(
        "ธาราพร",
        pronunciation="ทา-รา-พอน",
        morpheme_breakdown=[
            {"morpheme": "ธารา", "meaning": "สายน้ำ", "source_id": src_a["chunk_id"], "source_name": src_a["name"]},
            {"morpheme": "พร", "meaning": "ประเสริฐ", "source_id": src_b["chunk_id"], "source_name": src_b["name"]},
        ],
        morphological_rule="สมาส",
        combined_meaning="สายน้ำอันประเสริฐ",
        allowed_chunk_ids=allowed_ids,
        allowed_chunks_by_id=allowed_by_id,
        existing_character_names=["กนกพร"],
        syllable_range=(2, 4),
        corpus_names=corpus_names,
        name_lookup=name_lookup,
    )
    assert res_4c2["is_valid"] is False, "4c2 must reject 'ธาราพร' ending in 'พอน' clashing with 'กนกพร'"
    assert any("Sound Clash" in r for r in res_4c2["rejection_reasons"])
    cases.append({"case_id": "4c-2", "label": "เสียงลงท้าย 'พอน' ชนกับ 'กนกพร' (ธาราพร)", "input_name": "ธาราพร", **res_4c2})

    # (d) Malformed Thai orthography + syllable count exceeding limit
    res_4d = validate_synthesized_name(
        "กนก่้ 12",
        pronunciation="กะ-หนก-สิบ-สอง-ห้า",
        morpheme_breakdown=[
            {"morpheme": "กนก", "meaning": "ทองคำ", "source_id": src_a["chunk_id"], "source_name": src_a["name"]},
            {"morpheme": "สิบสอง", "meaning": "จำนวน", "source_id": src_b["chunk_id"], "source_name": src_b["name"]},
        ],
        morphological_rule="ประสมคำไทย",
        combined_meaning="ทดสอบอักขรวิธีผิดรูป",
        allowed_chunk_ids=allowed_ids,
        allowed_chunks_by_id=allowed_by_id,
        syllable_range=(2, 4),
        corpus_names=corpus_names,
        name_lookup=name_lookup,
    )
    assert res_4d["is_valid"] is False, "4d must reject malformed orthography and >4 syllables"
    assert any("Orthography Check" in r for r in res_4d["rejection_reasons"])
    assert any("Length Check" in r for r in res_4d["rejection_reasons"])
    cases.append({"case_id": "4d", "label": "อักขรวิธีผิดรูป + จำนวนพยางค์เกินเกณฑ์", "input_name": "กนก่้ 12", **res_4d})

    # Also verify validate_existing_recommendations catches hallucinated chunk_id and altered name
    existing_val = validate_existing_recommendations(
        [
            {"chunk_id": src_a["chunk_id"], "name": src_a["name"], "reason": "ตรงความหมาย"},
            {"chunk_id": "NAME_9999", "name": "ชื่อมโน", "reason": "รหัสปลอม"},
            {"chunk_id": src_b["chunk_id"], "name": "ชื่อแก้เอง", "reason": "ชื่อไม่ตรง ID"},
        ],
        allowed_chunks_by_id=allowed_by_id,
        allowed_chunk_ids=allowed_ids,
    )
    assert len(existing_val["valid_recommendations"]) == 1
    assert len(existing_val["rejected_recommendations"]) == 2

    for c in cases:
        print(f"  [จับได้] {c['case_id']} - {c['label']} -> is_valid={c['is_valid']}")
        for r in c["rejection_reasons"]:
            print(f"      เหตุผล: {r}")
    print(
        f"  [validate_existing_recommendations] ผ่าน={len(existing_val['valid_recommendations'])}, "
        f"คัดออก={len(existing_val['rejected_recommendations'])} (จับ ID ปลอมและชื่อแก้เองได้ครบ)"
    )

    return {
        "synthesized_stress_cases": cases,
        "existing_recommendation_guard": existing_val,
    }


def main() -> None:
    retriever = HybridNameRetriever()
    synthesizer = NameSynthesizer(retriever=retriever)

    case1 = run_case_1(synthesizer)
    case2 = run_case_2(synthesizer)
    case3 = run_case_3(synthesizer)
    case4 = run_case_4_offline()

    total_embedding_calls = len(retriever._query_embedding_cache)
    total_llm_calls = (
        case1["llm_calls_used"] + case2["llm_calls_used"] + case3["llm_calls_used"]
    )
    assert total_embedding_calls <= 3, f"Embedding budget exceeded: {total_embedding_calls} > 3"
    assert total_llm_calls <= 2, f"LLM budget exceeded: {total_llm_calls} > 2"

    payload = {
        "quota_summary": {
            "total_query_embeddings_used": total_embedding_calls,
            "total_llm_calls_used": total_llm_calls,
            "embedding_budget_limit": 3,
            "llm_budget_limit": 2,
        },
        "case_1_standard_female_synthesis": case1,
        "case_2_male_2_3_syllables_synthesis": case2,
        "case_3_refusal_guardrail_zero_llm": case3,
        "case_4_offline_validator_stress_test": case4,
    }

    OUTPUT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print_header(
        f"ผ่านการทดสอบ Step 2.2 ครบทั้ง 4 เคส! "
        f"(Embeddings={total_embedding_calls}/3, LLM Calls={total_llm_calls}/2)"
    )
    print(f"บันทึกผลลัพธ์ไว้ที่: {OUTPUT_RESULTS_PATH}")


if __name__ == "__main__":
    main()
