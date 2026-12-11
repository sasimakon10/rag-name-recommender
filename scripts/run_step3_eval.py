"""Step 3 End-to-End Evaluation Script: Story Analysis, Entity Resolution & Role vs No-Role vs Baseline.

Outputs saved to `processed/step3_eval/`:
  - `story_analysis_norole.json`
  - `story_analysis_role.json`
  - `naming_results_norole.json`
  - `naming_results_role.json`
  - `naming_results_baseline.json`
  - `step3_eval_summary.json`
  - `human_eval_template.csv` (UTF-8-SIG BOM for direct Excel compatibility)

Strict Data & Quota Safety:
  - Never passes `data/test_story_ground_truth.json` to `StoryAnalyzer` or any LLM call.
  - `data/test_story_ground_truth.json` is loaded ONLY after all generation runs complete,
    purely for automated metric computation and human evaluation template generation.
  - Saves intermediate JSON checkpoints at every step and enforces `time.sleep(3)` between API calls.
"""

from __future__ import annotations

import argparse
import csv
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

from src.linguistic_filter import _clean_text, estimate_name_profile, extract_syllables
from src.llm_client import get_global_api_stats, reset_global_api_stats
from src.pipeline import StoryNamingPipeline

STORY_PATH = PROJECT_ROOT / "data" / "test_story.txt"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "test_story_ground_truth.json"
EVAL_DIR = PROJECT_ROOT / "processed" / "step3_eval"

ANALYSIS_NOROLE_PATH = EVAL_DIR / "story_analysis_norole.json"
ANALYSIS_ROLE_PATH = EVAL_DIR / "story_analysis_role.json"
NAMING_NOROLE_PATH = EVAL_DIR / "naming_results_norole.json"
NAMING_ROLE_PATH = EVAL_DIR / "naming_results_role.json"
NAMING_BASELINE_PATH = EVAL_DIR / "naming_results_baseline.json"
EVAL_SUMMARY_PATH = EVAL_DIR / "step3_eval_summary.json"
HUMAN_EVAL_CSV_PATH = EVAL_DIR / "human_eval_template.csv"

# Brief author-side role & tone hints ONLY (contains zero ground-truth aliases, traits,
# minor named characters, or expected refusal flags).
AUTHOR_ROLE_HINTS: dict[str, str] = {
    "หัวหน้าทีม (บอส)": "นางเอก/ผู้นำทีมผู้สง่างาม ซื่อตรงต่ออุดมการณ์ เด็ดขาด และปกป้องลูกน้อง",
    "นักเขียนคำโฆษณาอาวุโส (พี่ใหญ่)": "พระรอง/รุ่นพี่อารมณ์ดี สบายๆ แต่ฉลาดหลักแหลมและพึ่งพาได้ในยามคับขัน",
    "พนักงานประสานงานลูกค้ามือใหม่ (น้องใหม่)": "ตัวเอกสายอ่อนโยน ไร้เดียงสา จริงใจ ละเอียดรอบคอบและทุ่มเท",
    "นักออกแบบกราฟิก (เจ้าพ่อกราฟิก)": "ตัวละครสายศิลปิน โลกส่วนตัวสูง พูดตรง แต่ใส่ใจคนรอบข้างแบบเงียบๆ",
    "ผู้บริหารฝั่งลูกค้า": "ตัวร้าย เจ้าเล่ห์ อำมหิต เห็นแก่ตัว ชอบเอาเปรียบและกดหัวคนอื่น",
}

# Single-keyword baseline cases for the ambiguous polysemy character pair ("บริสุทธิ์").
BASELINE_POLYSEMY_CASES: list[dict[str, Any]] = [
    {
        "char_id": "CHAR_01",
        "placeholder_label": "หัวหน้าทีม (บอส)",
        "polysemy_group": "บริสุทธิ์ (มิติความซื่อตรง เที่ยงธรรม ยึดมั่นในมาตรฐาน)",
        "gender": "หญิง",
        "query": "บริสุทธิ์",
    },
    {
        "char_id": "CHAR_03",
        "placeholder_label": "พนักงานประสานงานลูกค้ามือใหม่ (น้องใหม่)",
        "polysemy_group": "บริสุทธิ์ (มิติความไร้เดียงสา อ่อนโยน จริงใจ)",
        "gender": "หญิง",
        "query": "บริสุทธิ์",
    },
]

GENERIC_SHARED_PRONOUNS: frozenset[str] = frozenset(
    {"เขา", "เธอ", "หล่อน", "ฉัน", "ผม", "หนู", "คุณ"}
)


def print_header(title: str) -> None:
    bar = "=" * 96
    print(f"\n{bar}\n{title}\n{bar}", flush=True)


def _alias_matches(pred_alias: str, gt_alias: str) -> bool:
    p = _clean_text(pred_alias)
    g = _clean_text(gt_alias)
    if not p or not g:
        return False
    if p == g:
        return True
    # Substring match for descriptive phrases (only for non-pronoun aliases of >= 3 chars)
    if g not in GENERIC_SHARED_PRONOUNS and len(g) >= 3 and (g in p or p in g):
        return True
    return False


def align_predictions_to_ground_truth(
    character_results: list[dict[str, Any]],
    gt_unnamed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Align predicted unnamed characters to ground-truth CHAR_01..CHAR_05 via distinctive aliases."""
    pred_to_gt: dict[int, str | None] = {}
    gt_to_preds: dict[str, list[dict[str, Any]]] = {g["char_id"]: [] for g in gt_unnamed}

    for idx, step_item in enumerate(character_results):
        profile = step_item.get("character_profile", {})
        pred_aliases = [
            _clean_text(a)
            for a in [profile.get("placeholder_label", ""), *(profile.get("aliases") or [])]
            if _clean_text(a)
        ]

        best_char_id: str | None = None
        best_score = 0

        for gt_char in gt_unnamed:
            distinctive_gt = [
                _clean_text(a)
                for a in gt_char.get("aliases", [])
                if _clean_text(a) and _clean_text(a) not in GENERIC_SHARED_PRONOUNS
            ]
            overlap = sum(
                1
                for g_alias in distinctive_gt
                if any(_alias_matches(p_alias, g_alias) for p_alias in pred_aliases)
            )
            if overlap > best_score:
                best_score = overlap
                best_char_id = gt_char["char_id"]

        pred_to_gt[idx] = best_char_id
        if best_char_id is not None:
            gt_to_preds[best_char_id].append(step_item)

    # Detailed per-GT-character alignment summary
    per_character: list[dict[str, Any]] = []
    gender_correct = 0
    total_distinctive_gt = 0
    total_distinctive_hit = 0
    total_all_gt_aliases = 0
    total_all_hit_aliases = 0

    for gt_char in gt_unnamed:
        cid = gt_char["char_id"]
        matched_preds = gt_to_preds[cid]
        primary_pred = matched_preds[0] if matched_preds else None
        profile = primary_pred["character_profile"] if primary_pred else {}
        pred_aliases = [
            _clean_text(a)
            for a in [profile.get("placeholder_label", ""), *(profile.get("aliases") or [])]
            if _clean_text(a)
        ]

        gt_aliases_all = [_clean_text(a) for a in gt_char.get("aliases", []) if _clean_text(a)]
        gt_aliases_distinctive = [
            a for a in gt_aliases_all if a not in GENERIC_SHARED_PRONOUNS
        ]

        matched_all = [
            ga for ga in gt_aliases_all if any(_alias_matches(pa, ga) for pa in pred_aliases)
        ]
        missing_all = [ga for ga in gt_aliases_all if ga not in matched_all]
        matched_dist = [
            ga
            for ga in gt_aliases_distinctive
            if any(_alias_matches(pa, ga) for pa in pred_aliases)
        ]

        total_distinctive_gt += len(gt_aliases_distinctive)
        total_distinctive_hit += len(matched_dist)
        total_all_gt_aliases += len(gt_aliases_all)
        total_all_hit_aliases += len(matched_all)

        pred_gender = profile.get("gender")
        is_gender_ok = bool(primary_pred and pred_gender == gt_char.get("gender"))
        if is_gender_ok:
            gender_correct += 1

        per_character.append(
            {
                "char_id": cid,
                "canonical_label": gt_char["canonical_label"],
                "matched_prediction_count": len(matched_preds),
                "is_uniquely_resolved": len(matched_preds) == 1,
                "predicted_label": profile.get("placeholder_label"),
                "gt_gender": gt_char.get("gender"),
                "predicted_gender": pred_gender,
                "gender_match": is_gender_ok,
                "gt_aliases": gt_aliases_all,
                "predicted_aliases": profile.get("aliases", []),
                "matched_gt_aliases": matched_all,
                "missing_gt_aliases": missing_all,
                "distinctive_alias_recall_pct": round(
                    100.0 * len(matched_dist) / max(1, len(gt_aliases_distinctive)), 2
                ),
                "all_alias_recall_pct": round(
                    100.0 * len(matched_all) / max(1, len(gt_aliases_all)), 2
                ),
            }
        )

    uniquely_resolved = sum(1 for c in per_character if c["is_uniquely_resolved"])
    covered_gt = sum(1 for c in per_character if c["matched_prediction_count"] >= 1)
    unmatched_preds = sum(1 for v in pred_to_gt.values() if v is None)
    duplicate_splits = sum(
        max(0, c["matched_prediction_count"] - 1) for c in per_character
    )

    tp = covered_gt
    fp = unmatched_preds + duplicate_splits
    fn = len(gt_unnamed) - covered_gt
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Map char_id -> primary step_item for downstream metrics & CSV export
    by_char_id = {
        cid: preds[0] for cid, preds in gt_to_preds.items() if preds
    }

    return {
        "gt_unnamed_count": len(gt_unnamed),
        "predicted_unnamed_count": len(character_results),
        "uniquely_resolved_count": uniquely_resolved,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "gender_accuracy_pct": round(100.0 * gender_correct / max(1, len(gt_unnamed)), 2),
        "distinctive_alias_recall_pct": round(
            100.0 * total_distinctive_hit / max(1, total_distinctive_gt), 2
        ),
        "full_alias_recall_pct": round(
            100.0 * total_all_hit_aliases / max(1, total_all_gt_aliases), 2
        ),
        "per_character": per_character,
        "aligned_by_char_id": by_char_id,
    }


def evaluate_named_characters(
    pred_named: list[dict[str, Any]],
    gt_named: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare extracted named supporting characters against ground truth."""
    gt_names = {_clean_text(c["name"]) for c in gt_named if _clean_text(c.get("name"))}
    pred_names = {_clean_text(c["name"]) for c in pred_named if _clean_text(c.get("name"))}

    tp_names = sorted(gt_names & pred_names)
    fp_names = sorted(pred_names - gt_names)
    fn_names = sorted(gt_names - pred_names)

    tp = len(tp_names)
    fp = len(fp_names)
    fn = len(fn_names)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "gt_named_count": len(gt_names),
        "predicted_named_count": len(pred_names),
        "matched_names": tp_names,
        "extra_false_positive_names": fp_names,
        "missing_false_negative_names": fn_names,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
    }


def verify_zero_final_cast_clashes(
    character_results: list[dict[str, Any]],
    name_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit that 100% of final recommended & synthesized names respect sequential sound-clash rules."""
    leaks: list[str] = []
    for step in character_results:
        existing_before = step.get("existing_names_before") or []
        res = step.get("naming_result") or {}
        if res.get("is_low_confidence"):
            continue

        ex_profiles = [
            estimate_name_profile(n, name_lookup=name_lookup) for n in existing_before
        ]
        ex_names = {p["name"] for p in ex_profiles}
        ex_sx = {p["soundex"] for p in ex_profiles if p["soundex"]}
        ex_first = {p["first_syllable"] for p in ex_profiles if p["first_syllable"]}
        ex_last = {p["last_syllable"] for p in ex_profiles if p["last_syllable"]}

        for group_key in ("existing_recommendations", "synthesized_names"):
            for item in res.get(group_key) or []:
                nm = _clean_text(item.get("name"))
                pron = _clean_text(item.get("pronunciation"))
                syls = extract_syllables(pron)
                prof = estimate_name_profile(nm, name_lookup=name_lookup)
                sx = _clean_text(item.get("soundex")) or prof["soundex"]
                first_s = syls[0] if syls else prof["first_syllable"]
                last_s = syls[-1] if syls else prof["last_syllable"]

                if nm in ex_names:
                    leaks.append(f"{nm}: exact duplicate with existing")
                if sx in ex_sx:
                    leaks.append(f"{nm}: Layer 1 soundex clash ({sx})")
                if first_s in ex_first:
                    leaks.append(f"{nm}: Layer 2 first-syllable clash ('{first_s}')")
                if last_s in ex_last:
                    leaks.append(f"{nm}: Layer 3 last-syllable clash ('{last_s}')")

    return {
        "zero_clash_verified": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks,
    }


def compute_5gate_and_clash_metrics(
    pipeline_output: dict[str, Any],
    gt_minor_names: set[str],
    name_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute 5-Gate Validator Pass Rates (%) and Sound-Clash Rejection Breakdown."""
    char_results = pipeline_output.get("character_results", [])
    total_requests = len(char_results)
    refused_requests = 0
    active_requests = 0
    requests_with_valid_5gate_synth = 0
    requests_with_valid_existing = 0

    raw_synth_total = 0
    valid_synth_total = 0
    selected_synth_total = 0
    rejected_synth_total = 0

    raw_existing_total = 0
    valid_existing_total = 0
    rejected_existing_total = 0

    gate_rejection_counts = {
        "gate1_novelty": 0,
        "gate2_source_grounding": 0,
        "gate3_orthography_and_length": 0,
        "gate4_sound_clash_and_taboo": 0,
        "gate5_morpheme_completeness": 0,
    }

    retrieval_clash_minor_count = 0
    retrieval_clash_cross_main_count = 0
    synth_clash_count = 0
    clash_examples_minor: list[dict[str, Any]] = []
    clash_examples_cross_main: list[dict[str, Any]] = []
    clash_examples_synthesized: list[dict[str, Any]] = []

    for step in char_results:
        label = step.get("placeholder_label") or step.get("char_id") or ""
        res = step.get("naming_result", {})
        if res.get("is_low_confidence"):
            refused_requests += 1
            continue

        active_requests += 1

        valid_ex = res.get("existing_recommendations") or []
        rej_ex = res.get("rejected_existing_recommendations") or []
        valid_existing_total += len(valid_ex)
        rejected_existing_total += len(rej_ex)
        raw_existing_total += len(valid_ex) + len(rej_ex)
        if len(valid_ex) > 0:
            requests_with_valid_existing += 1

        sel_syn = res.get("synthesized_names") or []
        extra_valid = int(res.get("extra_valid_synthesized_count") or 0)
        rej_syn = res.get("rejected_synthesized") or []

        valid_all_this = len(sel_syn) + extra_valid
        raw_this = valid_all_this + len(rej_syn)

        selected_synth_total += len(sel_syn)
        valid_synth_total += valid_all_this
        rejected_synth_total += len(rej_syn)
        raw_synth_total += raw_this

        if len(sel_syn) > 0:
            requests_with_valid_5gate_synth += 1

        # Classify 5-gate rejection reasons on synthesized candidates
        for rej_item in rej_syn:
            reasons = rej_item.get("rejection_reasons") or []
            joined = " | ".join(reasons)
            if "Novelty Check" in joined or "ซ้ำซ้อน" in joined:
                gate_rejection_counts["gate1_novelty"] += 1
            if "Source Grounding Check" in joined:
                gate_rejection_counts["gate2_source_grounding"] += 1
            if "Orthography Check" in joined or "Length Check" in joined:
                gate_rejection_counts["gate3_orthography_and_length"] += 1
            if "Sound Clash" in joined or "Taboo" in joined:
                gate_rejection_counts["gate4_sound_clash_and_taboo"] += 1
            if "Morpheme Completeness" in joined:
                gate_rejection_counts["gate5_morpheme_completeness"] += 1

            if "Sound Clash" in joined:
                synth_clash_count += 1
                if len(clash_examples_synthesized) < 12:
                    clash_examples_synthesized.append(
                        {
                            "for_character": label,
                            "rejected_name": rej_item.get("name"),
                            "pronunciation": rej_item.get("pronunciation"),
                            "reasons": [r for r in reasons if "Sound Clash" in r],
                        }
                    )

        # Classify retrieval sound-clash rejections (minor supporting characters vs preceding main characters)
        for sc in res.get("sound_clash_rejected_log") or []:
            clashes = sc.get("clashes") or []
            hit_minor = any(_clean_text(c.get("existing_name")) in gt_minor_names for c in clashes)
            hit_cross = any(_clean_text(c.get("existing_name")) not in gt_minor_names for c in clashes)

            if hit_minor:
                retrieval_clash_minor_count += 1
                if len(clash_examples_minor) < 10:
                    clash_examples_minor.append(
                        {
                            "for_character": label,
                            "rejected_name": sc.get("name"),
                            "pronunciation": sc.get("pronunciation"),
                            "reason": sc.get("reason"),
                        }
                    )
            if hit_cross:
                retrieval_clash_cross_main_count += 1
                if len(clash_examples_cross_main) < 10:
                    clash_examples_cross_main.append(
                        {
                            "for_character": label,
                            "rejected_name": sc.get("name"),
                            "pronunciation": sc.get("pronunciation"),
                            "reason": sc.get("reason"),
                        }
                    )

    clash_audit = verify_zero_final_cast_clashes(char_results, name_lookup=name_lookup)

    return {
        "total_requests": total_requests,
        "active_non_refused_requests": active_requests,
        "refused_requests": refused_requests,
        "request_level_5gate_pass_rate_pct": round(
            100.0 * requests_with_valid_5gate_synth / max(1, active_requests), 2
        ),
        "request_level_existing_pass_rate_pct": round(
            100.0 * requests_with_valid_existing / max(1, active_requests), 2
        ),
        "synthesized_candidate_5gate_pass_rate_pct": round(
            100.0 * valid_synth_total / max(1, raw_synth_total), 2
        ),
        "existing_grounding_pass_rate_pct": round(
            100.0 * valid_existing_total / max(1, raw_existing_total), 2
        ),
        "final_delivered_names_5gate_compliance_pct": (
            100.0 if clash_audit["zero_clash_verified"] else 0.0
        ),
        "counts": {
            "raw_synthesized_candidates": raw_synth_total,
            "valid_synthesized_all": valid_synth_total,
            "selected_synthesized_top_k": selected_synth_total,
            "rejected_synthesized_candidates": rejected_synth_total,
            "raw_existing_candidates": raw_existing_total,
            "valid_existing_recommendations": valid_existing_total,
            "rejected_existing_recommendations": rejected_existing_total,
        },
        "gate_rejection_breakdown": gate_rejection_counts,
        "sound_clash_summary": {
            "total_retrieval_clashes_filtered": len(
                [
                    sc
                    for s in char_results
                    for sc in (s.get("naming_result", {}).get("sound_clash_rejected_log") or [])
                ]
            ),
            "clashes_with_minor_characters_count": retrieval_clash_minor_count,
            "clashes_with_preceding_main_characters_count": retrieval_clash_cross_main_count,
            "synthesized_candidates_rejected_by_sound_clash": synth_clash_count,
            "zero_final_cast_clash_verified": clash_audit["zero_clash_verified"],
            "sample_minor_character_clashes": clash_examples_minor,
            "sample_cross_character_clashes": clash_examples_cross_main,
            "sample_synthesized_clashes": clash_examples_synthesized,
        },
    }


def evaluate_refusal_status(
    aligned_by_char_id: dict[str, dict[str, Any]],
    gt_unnamed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Refusal Guardrail decisions against ground-truth `expected_refusal`."""
    rows: list[dict[str, Any]] = []
    correct = 0

    for gt_char in gt_unnamed:
        cid = gt_char["char_id"]
        expected = bool(gt_char.get("expected_refusal", False))
        step = aligned_by_char_id.get(cid)
        if step is None:
            rows.append(
                {
                    "char_id": cid,
                    "canonical_label": gt_char["canonical_label"],
                    "expected_refusal": expected,
                    "actual_refusal": None,
                    "is_correct": False,
                    "rag_search_query": None,
                    "max_raw_cosine": None,
                    "llm_calls_used": 0,
                }
            )
            continue

        res = step["naming_result"]
        actual = bool(res.get("is_low_confidence", False))
        is_ok = actual == expected
        if is_ok:
            correct += 1

        rows.append(
            {
                "char_id": cid,
                "canonical_label": gt_char["canonical_label"],
                "expected_refusal": expected,
                "actual_refusal": actual,
                "is_correct": is_ok,
                "rag_search_query": res.get("query"),
                "max_raw_cosine": res.get("max_raw_cosine"),
                "min_cosine_threshold": res.get("min_cosine_threshold"),
                "llm_calls_used": res.get("llm_calls_used"),
                "guardrail_message": res.get("guardrail_message"),
            }
        )

    return {
        "total_characters": len(gt_unnamed),
        "correct_refusal_decisions": correct,
        "refusal_accuracy_pct": round(100.0 * correct / max(1, len(gt_unnamed)), 2),
        "per_character": rows,
    }


def compare_polysemy_pair(
    *,
    norole_aligned: dict[str, dict[str, Any]],
    role_aligned: dict[str, dict[str, Any]],
    baseline_output: dict[str, Any],
) -> dict[str, Any]:
    """Compare disambiguation on CHAR_01 vs CHAR_03 ('บริสุทธิ์') across Baseline, No-Role, and Role-Specified."""
    baseline_by_id = {
        item["char_id"]: item for item in baseline_output.get("character_results", [])
    }

    def _summarize_pair(c1_step: dict[str, Any] | None, c3_step: dict[str, Any] | None) -> dict[str, Any]:
        if not c1_step or not c3_step:
            return {"available": False}
        r1 = c1_step["naming_result"]
        r3 = c3_step["naming_result"]
        ids1 = set(r1.get("retrieved_chunk_ids") or [])
        ids3 = set(r3.get("retrieved_chunk_ids") or [])
        overlap_ids = sorted(ids1 & ids3)
        union_ids = ids1 | ids3
        jaccard = len(overlap_ids) / max(1, len(union_ids))

        ex1 = [f"{x['name']} ({x['meaning']})" for x in (r1.get("existing_recommendations") or [])[:3]]
        ex3 = [f"{x['name']} ({x['meaning']})" for x in (r3.get("existing_recommendations") or [])[:3]]
        syn1 = [f"{x['name']} ({x['combined_meaning']})" for x in (r1.get("synthesized_names") or [])[:3]]
        syn3 = [f"{x['name']} ({x['combined_meaning']})" for x in (r3.get("synthesized_names") or [])[:3]]

        return {
            "available": True,
            "CHAR_01_query": r1.get("query"),
            "CHAR_03_query": r3.get("query"),
            "CHAR_01_selected_top1": c1_step.get("selected_top1_name"),
            "CHAR_03_selected_top1": c3_step.get("selected_top1_name"),
            "CHAR_01_top3_existing": ex1,
            "CHAR_03_top3_existing": ex3,
            "CHAR_01_top3_synthesized": syn1,
            "CHAR_03_top3_synthesized": syn3,
            "retrieved_top20_overlap_count": len(overlap_ids),
            "retrieved_top20_jaccard_pct": round(jaccard * 100.0, 2),
        }

    return {
        "polysemy_keyword": "บริสุทธิ์",
        "pair_char_ids": ["CHAR_01", "CHAR_03"],
        "baseline_single_keyword": _summarize_pair(
            baseline_by_id.get("CHAR_01"), baseline_by_id.get("CHAR_03")
        ),
        "no_role": _summarize_pair(
            norole_aligned.get("CHAR_01"), norole_aligned.get("CHAR_03")
        ),
        "role_specified": _summarize_pair(
            role_aligned.get("CHAR_01"), role_aligned.get("CHAR_03")
        ),
    }


def _format_existing_for_csv(recs: list[dict[str, Any]]) -> str:
    if not recs:
        return "(ไม่มี - ระบบปฏิเสธคำขอตาม Guardrail)"
    lines = []
    for idx, r in enumerate(recs, start=1):
        lines.append(
            f"#{idx} {r['name']} ({r['pronunciation']}) - {r['meaning']}"
        )
    return " | ".join(lines)


def _format_synthesized_for_csv(syns: list[dict[str, Any]]) -> str:
    if not syns:
        return "(ไม่มีชื่อผสมใหม่)"
    lines = []
    for idx, s in enumerate(syns, start=1):
        roots = "+".join(
            f"{m['morpheme']}[{m['source_name']}]"
            for m in (s.get("morpheme_breakdown") or [])
        )
        lines.append(
            f"#{idx} {s['name']} ({s['pronunciation']}) [{roots}] - {s['combined_meaning']}"
        )
    return " | ".join(lines)


def export_human_eval_csv(
    *,
    csv_path: Path,
    ground_truth: dict[str, Any],
    norole_aligned: dict[str, dict[str, Any]],
    role_aligned: dict[str, dict[str, Any]],
    baseline_output: dict[str, Any],
) -> int:
    """Export UTF-8-SIG Excel-ready CSV for 2 independent human evaluators."""
    baseline_by_id = {
        item["char_id"]: item for item in baseline_output.get("character_results", [])
    }

    headers = [
        "eval_row_id",
        "char_id",
        "canonical_label",
        "condition",
        "polysemy_group",
        "expected_refusal",
        "actual_refusal_status",
        "gt_gender",
        "predicted_gender",
        "gt_aliases",
        "predicted_aliases",
        "gt_traits_count",
        "gt_traits_reference",
        "role_hint_provided",
        "predicted_traits_count",
        "predicted_traits_extracted",
        "rag_search_query",
        "max_raw_cosine",
        "existing_names_blocked_context",
        "selected_top1_name",
        "top_existing_recommendations",
        "top_synthesized_names",
        "eval1_trait_TP",
        "eval1_trait_FP",
        "eval1_trait_FN",
        "eval1_existing_appropriateness_1to5",
        "eval1_synthesized_appropriateness_1to5",
        "eval1_overall_role_fit_1to5",
        "eval1_notes",
        "eval2_trait_TP",
        "eval2_trait_FP",
        "eval2_trait_FN",
        "eval2_existing_appropriateness_1to5",
        "eval2_synthesized_appropriateness_1to5",
        "eval2_overall_role_fit_1to5",
        "eval2_notes",
    ]

    rows: list[list[Any]] = []
    row_counter = 0

    for gt_char in ground_truth.get("unnamed_characters", []):
        cid = gt_char["char_id"]
        canonical = gt_char["canonical_label"]
        polysemy = gt_char.get("polysemy_group") or "-"
        exp_refusal = bool(gt_char.get("expected_refusal", False))
        gt_gender = gt_char.get("gender", "")
        gt_aliases_str = ", ".join(gt_char.get("aliases", []))
        gt_traits_list = gt_char.get("traits", [])
        gt_traits_str = " | ".join(
            f"[{t['id']}] {t['trait']}" for t in gt_traits_list
        )

        condition_specs: list[tuple[str, dict[str, Any] | None, str]] = [
            ("no_role", norole_aligned.get(cid), ""),
            (
                "role_specified",
                role_aligned.get(cid),
                AUTHOR_ROLE_HINTS.get(canonical, ""),
            ),
        ]
        if cid in baseline_by_id:
            condition_specs.append(
                (
                    "baseline_single_keyword",
                    baseline_by_id[cid],
                    "(Baseline คำค้นเดี่ยว ไม่วิเคราะห์เรื่อง)",
                )
            )

        for cond_name, step_item, hint_used in condition_specs:
            if step_item is None:
                continue
            row_counter += 1
            res = step_item["naming_result"]
            is_refused = bool(res.get("is_low_confidence", False))

            if cond_name == "baseline_single_keyword":
                pred_gender = step_item.get("target_gender", "")
                pred_aliases_str = "(N/A - Baseline)"
                pred_traits_list: list[str] = []
                pred_traits_str = "(N/A - Baseline ใช้คำค้นเดี่ยว ไม่สกัดจุดเด่น)"
            else:
                prof = step_item.get("character_profile", {})
                pred_gender = prof.get("gender", "")
                pred_aliases_str = ", ".join(prof.get("aliases", []))
                pred_traits_list = prof.get("traits", [])
                pred_traits_str = " | ".join(
                    f"({i}) {t}" for i, t in enumerate(pred_traits_list, start=1)
                )

            top1_detail = step_item.get("selected_top1_detail")
            if is_refused:
                top1_str = (
                    f"REFUSED (max_raw_cosine={res.get('max_raw_cosine', 0.0):.4f} "
                    f"< {res.get('min_cosine_threshold', 0.65):.2f})"
                )
            elif top1_detail:
                meaning_txt = top1_detail.get("meaning") or top1_detail.get("combined_meaning") or ""
                top1_str = f"{top1_detail['name']} ({top1_detail.get('pronunciation', '')}) - {meaning_txt}"
            else:
                top1_str = step_item.get("selected_top1_name") or "-"

            rows.append(
                [
                    f"ROW_{row_counter:02d}",
                    cid,
                    canonical,
                    cond_name,
                    polysemy,
                    "TRUE" if exp_refusal else "FALSE",
                    "REFUSED (Guardrail)" if is_refused else "GENERATED",
                    gt_gender,
                    pred_gender,
                    gt_aliases_str,
                    pred_aliases_str,
                    len(gt_traits_list),
                    gt_traits_str,
                    hint_used,
                    len(pred_traits_list) if cond_name != "baseline_single_keyword" else "N/A",
                    pred_traits_str,
                    res.get("query", ""),
                    f"{res.get('max_raw_cosine', 0.0):.4f}",
                    ", ".join(step_item.get("existing_names_before") or []),
                    top1_str,
                    _format_existing_for_csv(res.get("existing_recommendations") or []),
                    _format_synthesized_for_csv(res.get("synthesized_names") or []),
                    "",  # eval1_trait_TP
                    "",  # eval1_trait_FP
                    "",  # eval1_trait_FN
                    "",  # eval1_existing_appropriateness_1to5
                    "",  # eval1_synthesized_appropriateness_1to5
                    "",  # eval1_overall_role_fit_1to5
                    "",  # eval1_notes
                    "",  # eval2_trait_TP
                    "",  # eval2_trait_FP
                    "",  # eval2_trait_FN
                    "",  # eval2_existing_appropriateness_1to5
                    "",  # eval2_synthesized_appropriateness_1to5
                    "",  # eval2_overall_role_fit_1to5
                    "",  # eval2_notes
                ]
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(headers)
        writer.writerows(rows)

    return row_counter


def print_terminal_report(summary: dict[str, Any]) -> None:
    """Print clear comparative evaluation table for No-Role vs Role-Specified vs Baseline."""
    print_header("สรุปผลการประเมินขั้นที่ 3 (Story Analysis, Entity Resolution & Role vs No-Role vs Baseline)")

    # 1. Entity Resolution
    print("\n[1] ผลการแยกและรวมตัวตนตัวละคร (Entity Resolution vs Ground Truth)")
    for mode_key, label in [("no_role", "No-Role"), ("role_specified", "Role-Specified")]:
        er_named = summary[mode_key]["entity_resolution_named"]
        er_unnamed = summary[mode_key]["entity_resolution_unnamed"]
        print(
            f"  - {label:15s} | ตัวประกอบมีชื่อจริง: แยกได้ {er_named['predicted_named_count']}/{er_named['gt_named_count']} "
            f"{er_named['matched_names']} (F1={er_named['f1_pct']:.1f}%)"
        )
        print(
            f"                    | ตัวละครหลักไร้ชื่อ : แยกได้ {er_unnamed['predicted_unnamed_count']}/{er_unnamed['gt_unnamed_count']} "
            f"(Uniquely Resolved={er_unnamed['uniquely_resolved_count']}/{er_unnamed['gt_unnamed_count']}, "
            f"F1={er_unnamed['f1_pct']:.1f}%, เพศถูก={er_unnamed['gender_accuracy_pct']:.1f}%, "
            f"Distinctive Alias Recall={er_unnamed['distinctive_alias_recall_pct']:.1f}%)"
        )

    # 2. 5-Gate Pass Rate & Sound Clash & Refusal across modes
    print("\n[2] เปรียบเทียบอัตราผ่านเกณฑ์ Validator 5 ด่าน, การกันเสียงชน และสถานะ Refusal")
    for mode_key, label in [
        ("no_role", "No-Role (5 ตัวละคร)"),
        ("role_specified", "Role-Specified (5 ตัวละคร)"),
        ("baseline_single_keyword", "Baseline คำค้นเดี่ยว (คู่กำกวม 2 ตัวละคร)"),
    ]:
        val = summary[mode_key]["validation_and_clashes"]
        sc = val["sound_clash_summary"]
        ref_str = ""
        if "refusal_evaluation" in summary[mode_key]:
            ref = summary[mode_key]["refusal_evaluation"]
            ref_str = f" | Refusal Accuracy={ref['correct_refusal_decisions']}/{ref['total_characters']} ({ref['refusal_accuracy_pct']:.1f}%)"
        print(
            f"  - {label}:"
        )
        print(
            f"      * Request-Level 5-Gate Pass Rate   : {val['request_level_5gate_pass_rate_pct']:.1f}% "
            f"({val['active_non_refused_requests']}/{val['active_non_refused_requests']} คำขอที่ไม่ถูกปฏิเสธ)"
            f"{ref_str}"
        )
        print(
            f"      * Candidate-Level 5-Gate Pass Rate : {val['synthesized_candidate_5gate_pass_rate_pct']:.1f}% "
            f"({val['counts']['valid_synthesized_all']}/{val['counts']['raw_synthesized_candidates']} ชื่อผสมดิบผ่านครบ 5 ด่าน) "
            f"| Existing Grounding={val['existing_grounding_pass_rate_pct']:.1f}% "
            f"({val['counts']['valid_existing_recommendations']}/{val['counts']['raw_existing_candidates']})"
        )
        print(
            f"      * Final Cast 5-Gate Compliance     : {val['final_delivered_names_5gate_compliance_pct']:.1f}% "
            f"(Zero Final Clash Verified={sc['zero_final_cast_clash_verified']})"
        )
        print(
            f"      * เสียงชนที่ถูกตัดออก (Retrieval)  : รวม {sc['total_retrieval_clashes_filtered']} รายการ "
            f"(ชนตัวประกอบ 'กนกพร/ปาริดารินทร์'={sc['clashes_with_minor_characters_count']}, "
            f"ชนข้ามตัวละครหลักก่อนหน้า={sc['clashes_with_preceding_main_characters_count']}) "
            f"| ชื่อผสมถูกตัดเพราะเสียงชน={sc['synthesized_candidates_rejected_by_sound_clash']}"
        )

    overall = summary["overall_all_requests_5gate"]
    print(
        f"\n  >> สรุปรวมคำขอทั้งหมดทุกโหมด ({overall['total_active_requests']} active requests / {overall['total_requests_including_refusals']} total): "
        f"Request Pass Rate = {overall['overall_request_5gate_pass_rate_pct']:.1f}% | "
        f"Raw Synthesized Candidate 5-Gate Pass Rate = {overall['overall_candidate_5gate_pass_rate_pct']:.1f}% "
        f"({overall['total_valid_synthesized']}/{overall['total_raw_synthesized']})"
    )

    # 3. Per-Character Comparison Table (No-Role vs Role-Specified)
    print("\n[3] ผลตั้งชื่อรายตัวละคร (No-Role vs Role-Specified)")
    nr_ref = {r["char_id"]: r for r in summary["no_role"]["refusal_evaluation"]["per_character"]}
    rl_ref = {r["char_id"]: r for r in summary["role_specified"]["refusal_evaluation"]["per_character"]}
    for cid in ("CHAR_01", "CHAR_02", "CHAR_03", "CHAR_04", "CHAR_05"):
        nr_row = nr_ref[cid]
        rl_row = rl_ref[cid]
        nr_top1 = summary["no_role"]["selected_names_by_char_id"].get(cid)
        rl_top1 = summary["role_specified"]["selected_names_by_char_id"].get(cid)
        print(f"  * {cid} - {nr_row['canonical_label']}:")
        print(
            f"      [No-Role]        Query=\"{nr_row['rag_search_query']}\" "
            f"(cos={nr_row['max_raw_cosine']:.4f}, refused={nr_row['actual_refusal']}) -> ชื่อที่เลือก: {nr_top1}"
        )
        print(
            f"      [Role-Specified] Query=\"{rl_row['rag_search_query']}\" "
            f"(cos={rl_row['max_raw_cosine']:.4f}, refused={rl_row['actual_refusal']}) -> ชื่อที่เลือก: {rl_top1}"
        )

    # 4. Polysemy Pair Comparison ("บริสุทธิ์": CHAR_01 vs CHAR_03)
    poly = summary["polysemy_disambiguation_comparison"]
    print("\n[4] เปรียบเทียบการคลายความกำกวมคำว่า 'บริสุทธิ์' (CHAR_01 หัวหน้าทีม vs CHAR_03 น้องใหม่)")
    for key, label in [
        ("baseline_single_keyword", "Baseline (คำค้นเดี่ยว 'บริสุทธิ์')"),
        ("no_role", "No-Role (วิเคราะห์จากเนื้อเรื่อง)"),
        ("role_specified", "Role-Specified (เนื้อเรื่อง + Role Hints)"),
    ]:
        p = poly[key]
        if not p.get("available"):
            continue
        print(
            f"  - {label}: Top-20 Retrieval Overlap = {p['retrieved_top20_overlap_count']}/20 "
            f"(Jaccard={p['retrieved_top20_jaccard_pct']:.1f}%)"
        )
        print(
            f"      CHAR_01 Query=\"{p['CHAR_01_query']}\" -> Top-1: {p['CHAR_01_selected_top1']} | "
            f"Synthesized: {p['CHAR_01_top3_synthesized']}"
        )
        print(
            f"      CHAR_03 Query=\"{p['CHAR_03_query']}\" -> Top-1: {p['CHAR_03_selected_top1']} | "
            f"Synthesized: {p['CHAR_03_top3_synthesized']}"
        )

    # 5. Sample Sound-Clash Rejections
    print("\n[5] ตัวอย่างรายการเสียงชนที่ระบบคัดออกอัตโนมัติ (รวมตัวประกอบ)")
    minor_samples = (
        summary["role_specified"]["validation_and_clashes"]["sound_clash_summary"]["sample_minor_character_clashes"]
        or summary["no_role"]["validation_and_clashes"]["sound_clash_summary"]["sample_minor_character_clashes"]
    )
    cross_samples = (
        summary["role_specified"]["validation_and_clashes"]["sound_clash_summary"]["sample_cross_character_clashes"]
        or summary["no_role"]["validation_and_clashes"]["sound_clash_summary"]["sample_cross_character_clashes"]
    )
    for ex in minor_samples[:4]:
        print(
            f"  - [ชนตัวประกอบ | {ex['for_character']}] คัดออก '{ex['rejected_name']}' ({ex['pronunciation']}): {ex['reason']}"
        )
    for ex in cross_samples[:4]:
        print(
            f"  - [ชนข้ามตัวละครหลัก | {ex['for_character']}] คัดออก '{ex['rejected_name']}' ({ex['pronunciation']}): {ex['reason']}"
        )

    # 6. API Calls Usage Summary
    api = summary["api_usage_summary"]
    print("\n[6] สรุปจำนวน Gemini API Calls ที่ใช้จริง")
    rec = api["recorded_across_artifacts"]
    print(
        f"  - ยอดรวม API Calls ของชุดประเมินทั้งระบบ (Benchmark Total) : รวม {rec['total_logical_api_calls']} calls "
        f"(LLM Generate สำเร็จ={rec['total_llm_calls']} calls [Story Analysis={rec['story_analysis_llm_calls']}, "
        f"No-Role={rec['norole_naming_llm_calls']}, Role-Specified={rec['role_naming_llm_calls']}, "
        f"Baseline={rec['baseline_naming_llm_calls']}] + Unique Query Embeddings={rec['unique_embedding_queries']} calls)"
    )
    print(
        f"  - สัดส่วนโมเดลที่ใช้จริงในผลลัพธ์ (Model Used Breakdown)    : {rec['models_used_breakdown']}"
    )
    print(
        f"  - Live Session API Calls (รันรอบนี้หลังโหลด JSON Cache)   : รวมทั้งหมด {api['live_session']['total_api_calls']} calls "
        f"(LLM Attempts={api['live_session']['llm_api_attempts_total']}, "
        f"Embedding={api['live_session']['embedding_api_calls_total']}, "
        f"Retries={api['live_session']['llm_retries_total']}, "
        f"Fallbacks={api['live_session']['llm_fallbacks_total']}, "
        f"Models={api['live_session']['llm_calls_by_model']})"
    )
    print(f"\nไฟล์ผลลัพธ์ทั้งหมดบันทึกไว้ที่: {EVAL_DIR}")
    print(f"ไฟล์ประเมินโดยผู้เชี่ยวชาญ 2 คน (UTF-8-SIG Excel): {HUMAN_EVAL_CSV_PATH} ({summary['human_eval_csv_rows']} แถว)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 3 Thai Novel Story Analysis, Sequential Naming & Evaluation."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-run API calls ignoring existing JSON caches in processed/step3_eval/.",
    )
    args = parser.parse_args()
    use_cache = not args.refresh

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    reset_global_api_stats()

    pipeline = StoryNamingPipeline()

    # -------------------------------------------------------------------------
    # Phase 1: Run No-Role, Role-Specified, and Single-Keyword Baseline
    # Note: `data/test_story_ground_truth.json` is NOT loaded anywhere in Phase 1.
    # -------------------------------------------------------------------------
    print_header("กำลังรันโหมด 1/3: No-Role Story Analysis & Sequential Naming")
    norole_output = pipeline.run(
        story_path=STORY_PATH,
        mode="no_role",
        role_hints=None,
        analysis_cache_path=ANALYSIS_NOROLE_PATH,
        output_path=NAMING_NOROLE_PATH,
        use_cache=use_cache,
    )
    print(
        f"เสร็จสิ้น No-Role -> named={len(norole_output['named_characters'])}, "
        f"unnamed={norole_output['unnamed_characters_count']}, "
        f"final_existing={norole_output['final_existing_character_names']}"
    )

    print_header("กำลังรันโหมด 2/3: Role-Specified Story Analysis & Sequential Naming")
    role_output = pipeline.run(
        story_path=STORY_PATH,
        mode="role_specified",
        role_hints=AUTHOR_ROLE_HINTS,
        analysis_cache_path=ANALYSIS_ROLE_PATH,
        output_path=NAMING_ROLE_PATH,
        use_cache=use_cache,
    )
    print(
        f"เสร็จสิ้น Role-Specified -> named={len(role_output['named_characters'])}, "
        f"unnamed={role_output['unnamed_characters_count']}, "
        f"final_existing={role_output['final_existing_character_names']}"
    )

    print_header("กำลังรันโหมด 3/3: Baseline Single-Keyword Query ('บริสุทธิ์') สำหรับตัวละครคู่ความหมายกำกวม")
    seed_minor_names = norole_output.get("initial_existing_character_names") or [
        nc["name"] for nc in norole_output.get("named_characters", [])
    ]
    baseline_output = pipeline.run_baseline_queries(
        BASELINE_POLYSEMY_CASES,
        seed_existing_names=seed_minor_names,
        output_path=NAMING_BASELINE_PATH,
        use_cache=use_cache,
    )
    print(
        f"เสร็จสิ้น Baseline -> cases={len(baseline_output['character_results'])}, "
        f"final_existing={baseline_output['final_existing_character_names']}"
    )

    # -------------------------------------------------------------------------
    # Phase 2: Offline Automated Evaluation against `data/test_story_ground_truth.json`
    # -------------------------------------------------------------------------
    with GROUND_TRUTH_PATH.open("r", encoding="utf-8") as f:
        ground_truth: dict[str, Any] = json.load(f)

    gt_named = ground_truth.get("named_characters", [])
    gt_unnamed = ground_truth.get("unnamed_characters", [])
    gt_minor_name_set = {_clean_text(c["name"]) for c in gt_named if _clean_text(c.get("name"))}
    name_lookup = pipeline.retriever.name_lookup

    norole_er_named = evaluate_named_characters(
        norole_output.get("named_characters", []), gt_named
    )
    norole_er_unnamed_full = align_predictions_to_ground_truth(
        norole_output.get("character_results", []), gt_unnamed
    )
    norole_aligned = norole_er_unnamed_full.pop("aligned_by_char_id")
    norole_val = compute_5gate_and_clash_metrics(
        norole_output, gt_minor_name_set, name_lookup=name_lookup
    )
    norole_refusal = evaluate_refusal_status(norole_aligned, gt_unnamed)

    role_er_named = evaluate_named_characters(
        role_output.get("named_characters", []), gt_named
    )
    role_er_unnamed_full = align_predictions_to_ground_truth(
        role_output.get("character_results", []), gt_unnamed
    )
    role_aligned = role_er_unnamed_full.pop("aligned_by_char_id")
    role_val = compute_5gate_and_clash_metrics(
        role_output, gt_minor_name_set, name_lookup=name_lookup
    )
    role_refusal = evaluate_refusal_status(role_aligned, gt_unnamed)

    baseline_val = compute_5gate_and_clash_metrics(
        baseline_output, gt_minor_name_set, name_lookup=name_lookup
    )

    polysemy_comp = compare_polysemy_pair(
        norole_aligned=norole_aligned,
        role_aligned=role_aligned,
        baseline_output=baseline_output,
    )

    csv_row_count = export_human_eval_csv(
        csv_path=HUMAN_EVAL_CSV_PATH,
        ground_truth=ground_truth,
        norole_aligned=norole_aligned,
        role_aligned=role_aligned,
        baseline_output=baseline_output,
    )

    # Aggregate 5-gate stats across ALL requests (No-Role + Role-Specified + Baseline)
    all_active = (
        norole_val["active_non_refused_requests"]
        + role_val["active_non_refused_requests"]
        + baseline_val["active_non_refused_requests"]
    )
    all_total_reqs = (
        norole_val["total_requests"]
        + role_val["total_requests"]
        + baseline_val["total_requests"]
    )
    all_raw_synth = (
        norole_val["counts"]["raw_synthesized_candidates"]
        + role_val["counts"]["raw_synthesized_candidates"]
        + baseline_val["counts"]["raw_synthesized_candidates"]
    )
    all_valid_synth = (
        norole_val["counts"]["valid_synthesized_all"]
        + role_val["counts"]["valid_synthesized_all"]
        + baseline_val["counts"]["valid_synthesized_all"]
    )
    reqs_passed = sum(
        1
        for out in (norole_output, role_output, baseline_output)
        for s in out.get("character_results", [])
        if not s["naming_result"].get("is_low_confidence")
        and len(s["naming_result"].get("synthesized_names") or []) > 0
    )

    live_api_stats = get_global_api_stats()
    recorded_analysis_calls = int(norole_output.get("analysis_llm_calls_recorded", 1)) + int(
        role_output.get("analysis_llm_calls_recorded", 1)
    )
    recorded_norole_naming = int(norole_output.get("naming_llm_calls_recorded", 0))
    recorded_role_naming = int(role_output.get("naming_llm_calls_recorded", 0))
    recorded_baseline_naming = int(baseline_output.get("total_naming_llm_calls", 0))

    # Tally models_used and unique embedded queries across all saved artifacts
    models_breakdown: dict[str, int] = {}
    for m_used in (
        norole_output.get("analysis_model_used"),
        role_output.get("analysis_model_used"),
    ):
        if m_used:
            models_breakdown[m_used] = models_breakdown.get(m_used, 0) + 1

    unique_queries: set[str] = set()
    for out_obj in (norole_output, role_output, baseline_output):
        for step_it in out_obj.get("character_results", []):
            nr_obj = step_it.get("naming_result", {})
            q_txt = _clean_text(nr_obj.get("query"))
            if q_txt:
                unique_queries.add(q_txt)
            m_used = nr_obj.get("model_used")
            if m_used:
                models_breakdown[m_used] = models_breakdown.get(m_used, 0) + 1

    total_recorded_llm = (
        recorded_analysis_calls
        + recorded_norole_naming
        + recorded_role_naming
        + recorded_baseline_naming
    )
    def _selected_map(aligned: dict[str, dict[str, Any]]) -> dict[str, str]:
        out_map: dict[str, str] = {}
        for cid, step in aligned.items():
            if step["naming_result"].get("is_low_confidence"):
                out_map[cid] = "REFUSED (Guardrail)"
            else:
                det = step.get("selected_top1_detail") or {}
                m = det.get("meaning") or det.get("combined_meaning") or ""
                nm = step.get("selected_top1_name") or "-"
                out_map[cid] = f"{nm} ({det.get('pronunciation', '')}: {m})" if det else nm
        return out_map

    summary_payload: dict[str, Any] = {
        "story_title": ground_truth.get("story_title"),
        "api_usage_summary": {
            "live_session": live_api_stats,
            "unique_session_query_embeddings_cached": len(
                pipeline.retriever._query_embedding_cache
            ),
            "recorded_across_artifacts": {
                "story_analysis_llm_calls": recorded_analysis_calls,
                "norole_naming_llm_calls": recorded_norole_naming,
                "role_naming_llm_calls": recorded_role_naming,
                "baseline_naming_llm_calls": recorded_baseline_naming,
                "total_llm_calls": total_recorded_llm,
                "unique_embedding_queries": len(unique_queries),
                "total_logical_api_calls": total_recorded_llm + len(unique_queries),
                "models_used_breakdown": models_breakdown,
            },
        },
        "overall_all_requests_5gate": {
            "total_requests_including_refusals": all_total_reqs,
            "total_active_requests": all_active,
            "requests_passing_5gate_count": reqs_passed,
            "overall_request_5gate_pass_rate_pct": round(
                100.0 * reqs_passed / max(1, all_active), 2
            ),
            "total_raw_synthesized": all_raw_synth,
            "total_valid_synthesized": all_valid_synth,
            "overall_candidate_5gate_pass_rate_pct": round(
                100.0 * all_valid_synth / max(1, all_raw_synth), 2
            ),
        },
        "no_role": {
            "analysis_model_used": norole_output.get("analysis_model_used"),
            "initial_existing_names": norole_output.get("initial_existing_character_names"),
            "final_existing_names": norole_output.get("final_existing_character_names"),
            "selected_names_by_char_id": _selected_map(norole_aligned),
            "entity_resolution_named": norole_er_named,
            "entity_resolution_unnamed": norole_er_unnamed_full,
            "refusal_evaluation": norole_refusal,
            "validation_and_clashes": norole_val,
        },
        "role_specified": {
            "analysis_model_used": role_output.get("analysis_model_used"),
            "initial_existing_names": role_output.get("initial_existing_character_names"),
            "final_existing_names": role_output.get("final_existing_character_names"),
            "selected_names_by_char_id": _selected_map(role_aligned),
            "entity_resolution_named": role_er_named,
            "entity_resolution_unnamed": role_er_unnamed_full,
            "refusal_evaluation": role_refusal,
            "validation_and_clashes": role_val,
        },
        "baseline_single_keyword": {
            "initial_existing_names": baseline_output.get("initial_existing_character_names"),
            "final_existing_names": baseline_output.get("final_existing_character_names"),
            "validation_and_clashes": baseline_val,
        },
        "polysemy_disambiguation_comparison": polysemy_comp,
        "human_eval_csv_path": str(HUMAN_EVAL_CSV_PATH.relative_to(PROJECT_ROOT)),
        "human_eval_csv_rows": csv_row_count,
    }

    with EVAL_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print_terminal_report(summary_payload)


if __name__ == "__main__":
    main()
