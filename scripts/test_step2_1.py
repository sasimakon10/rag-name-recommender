"""Verification script for Step 2.1: Hybrid RAG Index & Linguistic Filtering.

Runs 4 comprehensive test cases and prints detailed results and scores:
  Case A: Compare Top-5 across BM25-only vs Vector-only vs Hybrid (RRF)
  Case B: Tiered Gender Filter for target gender "ชาย" (+ Syllable Filter check)
  Case C: 3-Layer Sound Clash Filter against existing names "ปาริดารินทร์" and "กนกพร"
  Case D: Refusal Guardrail on negative / out-of-domain query ("โหดเหี้ยม อำมหิต ล้างแค้น เลือดเย็น")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.linguistic_filter import (
    estimate_name_profile,
    extract_syllables,
    filter_by_syllables,
    filter_sound_clash,
)
from src.retriever import HybridNameRetriever


def print_header(title: str) -> None:
    bar = "=" * 92
    print(f"\n{bar}\n{title}\n{bar}")


def print_results_table(
    results: list[dict[str, Any]],
    *,
    show_tier: bool = False,
) -> None:
    if not results:
        print("  (ไม่มีผลลัพธ์)")
        return
    for rank, item in enumerate(results, start=1):
        tier_str = f" | {item['gender_tier_label']}" if show_tier else ""
        print(
            f"  #{rank} {item['name']} ({item['pronunciation']}, {item['syllable_count']} พยางค์) "
            f"[{item['chunk_id']} | เพศ: {item['gender']}{tier_str}]"
        )
        print(f"      ความหมาย: {item['meaning']}")
        print(
            f"      scores -> raw_cosine={item['raw_cosine_score']:.4f} | "
            f"bm25={item['bm25_score']:.4f} | rrf={item['rrf_score']:.6f} "
            f"(vec_rank={item['vector_rank']}, bm25_rank={item['bm25_rank']})"
        )


def run_case_a(retriever: HybridNameRetriever) -> float:
    print_header("เคส A: เปรียบเทียบ Top-5 ระหว่าง BM25-only vs Vector-only vs Hybrid (RRF)")
    query = "ผู้บริสุทธิ์ใจสงบดุจดอกบัว"
    print(f"Query: \"{query}\"")

    max_cos = 0.0
    for mode, label in [
        ("bm25", "BM25-only (PyThaiNLP newmm)"),
        ("vector", "Vector-only (Gemini Embedding Cosine)"),
        ("hybrid", "Hybrid (RRF: BM25 + Vector)"),
    ]:
        res = retriever.search(query, mode=mode, top_k=5)
        max_cos = res.max_raw_cosine_score
        if mode == "bm25":
            print(f"Query Tokens: {res.query_tokens}")
            print(
                f"Guardrail Check: max_raw_cosine={res.max_raw_cosine_score:.4f} "
                f"(threshold={res.min_cosine_threshold:.2f}, is_low_confidence={res.is_low_confidence})"
            )
        print(f"\n--- {label} ---")
        assert not res.is_low_confidence, f"Case A should not trigger guardrail (mode={mode})"
        assert len(res.results) == 5, f"Case A should return 5 results (mode={mode})"
        print_results_table(res.results)

    return max_cos


def run_case_b(retriever: HybridNameRetriever) -> float:
    print_header("เคส B: ทดสอบ Tiered Gender Filter (เพศเป้าหมาย: ชาย) + Syllable Filter")
    query = "ผู้มีปัญญาและมั่งคั่ง"
    print(f"Query: \"{query}\" | target_gender=\"ชาย\" | candidate_pool_size=60")

    res = retriever.search(
        query,
        mode="hybrid",
        top_k=8,
        target_gender="ชาย",
        candidate_pool_size=60,
    )
    print(f"Query Tokens: {res.query_tokens}")
    print(
        f"Guardrail Check: max_raw_cosine={res.max_raw_cosine_score:.4f} "
        f"(threshold={res.min_cosine_threshold:.2f}, is_low_confidence={res.is_low_confidence})"
    )
    assert not res.is_low_confidence, "Case B should not trigger guardrail"
    assert len(res.results) > 0, "Case B must not return empty results"

    # Verify non-decreasing tier order (Tier 1 -> Tier 2 -> Tier 3)
    tiers = [r["gender_tier"] for r in res.results]
    assert tiers == sorted(tiers), f"Gender tiers must be sorted ascending, got {tiers}"

    tier_counts = {t: tiers.count(t) for t in sorted(set(tiers))}
    print(f"สัดส่วน Tier ใน Top-{len(res.results)}: {tier_counts}")
    print("\n--- ผลลัพธ์หลังจัดลำดับ Tiered Gender Filter (ไม่ตัดตัวเลือกจนหมด) ---")
    print_results_table(res.results, show_tier=True)

    # Also verify Syllable Filter (2-3 syllables)
    syl_res = retriever.search(
        query,
        mode="hybrid",
        top_k=5,
        target_gender="ชาย",
        min_syllables=2,
        max_syllables=3,
        candidate_pool_size=60,
    )
    assert all(2 <= r["syllable_count"] <= 3 for r in syl_res.results), (
        "Syllable filter failed to enforce [2, 3]"
    )
    print(
        f"\n--- ตรวจสอบ Syllable Filter เพิ่มเติม (2-3 พยางค์, เพศชาย): "
        f"ผ่าน {len(syl_res.results)} รายการ, คัดออกเพราะจำนวนพยางค์ {len(syl_res.syllable_rejected_log)} รายการ ---"
    )
    print_results_table(syl_res.results, show_tier=True)

    return res.max_raw_cosine_score


def run_case_c(retriever: HybridNameRetriever) -> float:
    print_header("เคส C: ทดสอบ 3-Layer Sound Clash Filter (ตัวประกอบ: ปาริดารินทร์, กนกพร)")
    existing_names = ["ปาริดารินทร์", "กนกพร"]
    query = "ผู้เป็นใหญ่และทองคำอันประเสริฐ"

    print(f"Query: \"{query}\"")
    print("ข้อมูลเสียงของตัวละครที่มีอยู่แล้วในเรื่อง:")
    existing_profiles = []
    for name in existing_names:
        prof = estimate_name_profile(name, name_lookup=retriever.name_lookup)
        existing_profiles.append(prof)
        print(
            f"  - {prof['name']} | คำอ่าน: {prof['pronunciation']} | "
            f"พยางค์แรก: '{prof['first_syllable']}' | พยางค์สุดท้าย: '{prof['last_syllable']}' | "
            f"soundex(udom83): {prof['soundex']} (source={prof['profile_source']})"
        )

    res = retriever.search(
        query,
        mode="hybrid",
        top_k=5,
        existing_names=existing_names,
        candidate_pool_size=80,
    )
    print(
        f"\nGuardrail Check: max_raw_cosine={res.max_raw_cosine_score:.4f} "
        f"(threshold={res.min_cosine_threshold:.2f}, is_low_confidence={res.is_low_confidence})"
    )
    assert not res.is_low_confidence, "Case C should not trigger guardrail"
    assert len(res.sound_clash_rejected_log) > 0, "Case C should reject at least one clashing name"

    # Double-check zero clashes remain in passed results
    ex_soundex = {p["soundex"] for p in existing_profiles}
    ex_first = {p["first_syllable"] for p in existing_profiles}
    ex_last = {p["last_syllable"] for p in existing_profiles}
    for item in res.results:
        syls = extract_syllables(item["pronunciation"])
        assert item["soundex"] not in ex_soundex, f"Layer 1 leak: {item['name']}"
        assert syls[0] not in ex_first, f"Layer 2 leak: {item['name']}"
        assert syls[-1] not in ex_last, f"Layer 3 leak: {item['name']}"

    print(f"\n--- รายชื่อที่ถูกคัดออก (rejected_log: {len(res.sound_clash_rejected_log)} ชื่อจาก pool 80 อันดับแรก) ---")
    for idx, rej in enumerate(res.sound_clash_rejected_log[:15], start=1):
        print(
            f"  [คัดออก #{idx}] {rej['name']} ({rej['pronunciation']} | soundex={rej['soundex']}) "
            f"[cos={rej['raw_cosine_score']:.4f}, bm25={rej['bm25_score']:.4f}]"
        )
        print(f"      เหตุผล: {rej['reason']}")
    if len(res.sound_clash_rejected_log) > 15:
        print(f"  ... และอีก {len(res.sound_clash_rejected_log) - 15} ชื่อที่ถูกคัดออก")

    print("\n--- Top-5 ชื่อที่ผ่านการกรอง 3-Layer Sound Clash (เสียงไม่ชน) ---")
    print_results_table(res.results)

    # Verify all 3 layers explicitly across full corpus against existing_names
    _, full_rejected = filter_sound_clash(
        retriever.chunks,
        existing_names=existing_names,
        name_lookup=retriever.name_lookup,
    )
    layer_counts = {"Layer 1: soundex(udom83)": 0, "Layer 2: พยางค์แรก": 0, "Layer 3: พยางค์สุดท้าย": 0}
    for rej in full_rejected:
        seen_layers = {layer for c in rej["clashes"] for layer in c["layers"]}
        for layer in seen_layers:
            layer_counts[layer] = layer_counts.get(layer, 0) + 1
    print(f"\nสรุปการจับเสียงชนทั้งคลัง 1,125 ชื่อกับ {existing_names}: คัดออกรวม {len(full_rejected)} ชื่อ -> {layer_counts}")

    return res.max_raw_cosine_score


def run_case_d(retriever: HybridNameRetriever, positive_scores: dict[str, float]) -> None:
    print_header("เคส D: ทดสอบ Refusal Guardrail ด้วยคำค้นด้านลบ / ไม่มีในคลัง")
    neg_query = "โหดเหี้ยม อำมหิต ล้างแค้น เลือดเย็น"
    res = retriever.search(neg_query, mode="hybrid", top_k=5)

    print(f"Query: \"{neg_query}\"")
    print(f"Query Tokens: {res.query_tokens}")
    print(f"max(raw_cosine_score): {res.max_raw_cosine_score:.6f}")
    print(f"Threshold (min_cosine_threshold): {res.min_cosine_threshold:.4f}")
    print(f"is_low_confidence: {res.is_low_confidence}")
    print(f"guardrail_message: {res.guardrail_message}")
    print(f"Returned results count: {len(res.results)}")

    print("\n--- เปรียบเทียบค่า max(raw_cosine_score) เชิงประจักษ์ ---")
    for label, score in positive_scores.items():
        print(f"  [Positive] {label}: max_raw_cosine = {score:.4f}")
    print(f"  [Negative] เคส D ({neg_query}): max_raw_cosine = {res.max_raw_cosine_score:.4f}")

    # Also probe a couple more out-of-domain queries for threshold validation
    extra_probes = [
        "ความมืดมิด ซาตาน คำสาป ทำลายล้าง",
        "ระบบปฏิบัติการคอมพิวเตอร์และฐานข้อมูล",
    ]
    print("\n--- ตรวจสอบคำค้นนอกขอบเขตเพิ่มเติม ---")
    for probe in extra_probes:
        p_res = retriever.search(probe, mode="hybrid", top_k=3)
        print(
            f"  [Out-of-domain] \"{probe}\" -> max_raw_cosine = {p_res.max_raw_cosine_score:.4f} "
            f"| is_low_confidence = {p_res.is_low_confidence}"
        )

    if res.diagnostic_top_results:
        print("\n--- Diagnostic Top-5 ใกล้เคียงสุดในคลัง (ไม่ส่งต่อให้ผู้ใช้เมื่อถูก Guardrail บล็อก) ---")
        print_results_table(res.diagnostic_top_results)
    elif res.results:
        print("\n--- [เตือน] ยังไม่ถูกบล็อก! ผลลัพธ์ที่ได้ ---")
        print_results_table(res.results)

    assert res.is_low_confidence, (
        f"Case D must trigger Refusal Guardrail! Got max_raw_cosine={res.max_raw_cosine_score:.4f} "
        f"vs threshold={res.min_cosine_threshold:.4f}"
    )
    assert res.results == [], "Guardrail refusal should return empty results list"
    assert res.guardrail_message, "Guardrail refusal should include an explanatory Thai message"


def main() -> None:
    retriever = HybridNameRetriever()
    print(
        f"Initialized HybridNameRetriever | docs={len(retriever.chunks)} | "
        f"model={retriever.embedding_model} | dim={retriever.embedding_dim} | "
        f"min_cosine_threshold={retriever.min_cosine_threshold}"
    )

    pos_scores: dict[str, float] = {}
    pos_scores["เคส A (ผู้บริสุทธิ์ใจสงบดุจดอกบัว)"] = run_case_a(retriever)
    pos_scores["เคส B (ผู้มีปัญญาและมั่งคั่ง)"] = run_case_b(retriever)
    pos_scores["เคส C (ผู้เป็นใหญ่และทองคำอันประเสริฐ)"] = run_case_c(retriever)
    run_case_d(retriever, pos_scores)

    print("\n" + "=" * 92)
    print("ผ่านการทดสอบ Step 2.1 ครบทั้ง 4 เคส (A, B, C, D) เรียบร้อยแล้ว!")
    print("=" * 92)


if __name__ == "__main__":
    main()
