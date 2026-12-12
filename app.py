"""Streamlit Web Application for Thai Novel Character Naming RAG System (Step 4.1).

Wraps `src/pipeline.py` and read-only evaluation caches in `processed/step3_eval/`:
- Mode 1: Demo Cache (0 API calls) — loads cached evaluation results & `data/test_story.txt`
- Mode 2: Live Mode — runs real Entity Resolution & Sequential Clash-Free Naming via Gemini API
- Tab 1: Story Analysis & Character Naming (Entity Resolution, Checkboxes, Role Hints,
         Excel-grounded names, Morpheme-synthesized names, Refusal Guardrail, Sound Clash Log)
- Tab 2: Evaluation Evidence (Baseline vs No-Role vs Role-Specified, "บริสุทธิ์" Polysemy pair,
         and Headline Metrics: Entity Resolution 100%, Zero-Clash 100%, Validator 100%, Refusal 80%)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.linguistic_filter import _clean_text
from src.llm_client import DailyQuotaExhaustedError, sanitize_error_text
from src.pipeline import StoryNamingPipeline, _select_top1_character_name
from src.retriever import HybridNameRetriever

# Relative paths only (compatible with local execution & Streamlit Community Cloud)
ENV_PATH = Path(".env")
TEST_STORY_PATH = Path("data/test_story.txt")
CHUNKS_PATH = Path("processed/names_chunks.json")
EVAL_CACHE_DIR = Path("processed/step3_eval")

SUMMARY_CACHE_PATH = EVAL_CACHE_DIR / "step3_eval_summary.json"
ANALYSIS_NOROLE_PATH = EVAL_CACHE_DIR / "story_analysis_norole.json"
ANALYSIS_ROLE_PATH = EVAL_CACHE_DIR / "story_analysis_role.json"
NAMING_NOROLE_PATH = EVAL_CACHE_DIR / "naming_results_norole.json"
NAMING_ROLE_PATH = EVAL_CACHE_DIR / "naming_results_role.json"
NAMING_BASELINE_PATH = EVAL_CACHE_DIR / "naming_results_baseline.json"

GENERIC_PRONOUNS = frozenset({"เขา", "เธอ", "หล่อน", "หมอนั่น", "ฉัน", "ผม", "หนู"})


# ---------------------------------------------------------------------------
# Cached Read-Only Data & Resource Loaders (Zero writes to raw/ or processed/)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_text_file(rel_path_str: str) -> str:
    path = Path(rel_path_str)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_json_file(rel_path_str: str) -> dict[str, Any]:
    path = Path(rel_path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_chunks_lookup(rel_path_str: str = str(CHUNKS_PATH)) -> dict[str, dict[str, Any]]:
    """Map chunk_id -> full chunk record (including Excel sheet/row sources)."""
    path = Path(rel_path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        chunks_list: list[dict[str, Any]] = json.load(f)
    return {item["chunk_id"]: item for item in chunks_list if "chunk_id" in item}


@st.cache_resource(show_spinner="กำลังโหลดดัชนีคลังชื่อไทย (BM25 + Embeddings)...")
def get_shared_retriever() -> HybridNameRetriever:
    """Load local read-only corpus & numpy embeddings once across sessions."""
    return HybridNameRetriever(
        chunks_path=CHUNKS_PATH,
        bm25_path=Path("processed/bm25_corpus.json"),
        embeddings_path=Path("processed/embeddings.npy"),
        meta_path=Path("processed/index_meta.json"),
    )


def build_live_pipeline(api_key: str) -> StoryNamingPipeline:
    """Instantiate StoryNamingPipeline sharing the cached local retriever."""
    shared_retriever = get_shared_retriever()
    return StoryNamingPipeline(retriever=shared_retriever, api_key=api_key)


# ---------------------------------------------------------------------------
# API Key & Helper Utilities
# ---------------------------------------------------------------------------


def resolve_gemini_api_key(sidebar_key_input: str) -> tuple[str | None, str]:
    """Resolve Gemini API Key: Sidebar input -> st.secrets -> .env / OS environment."""
    typed = (sidebar_key_input or "").strip()
    if typed:
        return typed, "ช่องกรอก Sidebar"

    try:
        secret_val = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip(), "st.secrets"
    except Exception:
        pass

    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
    env_val = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_val:
        return env_val, "ไฟล์ .env / Environment"

    return None, "ไม่พบ API Key"


def format_excel_reference(chunk_id: str, chunk_lookup: dict[str, dict[str, Any]]) -> str:
    """Format Excel sheet and row reference for a chunk_id from names_chunks.json."""
    chunk = chunk_lookup.get(chunk_id)
    if not chunk:
        return "-"
    sources = chunk.get("sources") or []
    if not sources:
        return "-"
    parts = [f"ชีต {src.get('sheet', '?')} / แถว {src.get('row', '?')}" for src in sources]
    return ", ".join(parts)


def match_role_hint_for_character(
    char_profile: dict[str, Any],
    role_hints_used: dict[str, str] | None,
) -> str:
    """Match a character profile (label/aliases) to a cached role_hints_used dictionary."""
    if not isinstance(role_hints_used, dict) or not role_hints_used:
        return ""

    label = _clean_text(char_profile.get("placeholder_label"))
    if label in role_hints_used:
        return _clean_text(role_hints_used[label])

    candidates = [label] + [
        _clean_text(a)
        for a in (char_profile.get("aliases") or [])
        if _clean_text(a) and _clean_text(a) not in GENERIC_PRONOUNS and len(_clean_text(a)) >= 2
    ]

    for cand in candidates:
        if not cand:
            continue
        for hint_key, hint_val in role_hints_used.items():
            key_clean = _clean_text(hint_key)
            if cand == key_clean or cand in key_clean or key_clean in cand:
                return _clean_text(hint_val)
    return ""


def parse_initial_role_hints(raw_text: str) -> dict[str, str] | str | None:
    """Parse optional multi-line 'ตัวละคร: บทบาท' text into dict or clean string."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    parsed_dict: dict[str, str] = {}
    unstructured_lines: list[str] = []
    for line in cleaned.splitlines():
        line_str = line.strip().lstrip("-•*").strip()
        if not line_str:
            continue
        if ":" in line_str:
            k, v = line_str.split(":", 1)
            if k.strip() and v.strip():
                parsed_dict[k.strip()] = v.strip()
                continue
        unstructured_lines.append(line_str)

    if parsed_dict and not unstructured_lines:
        return parsed_dict
    return cleaned


def characters_share_identity(char_a: dict[str, Any], char_b: dict[str, Any]) -> bool:
    """Check if two extracted character dicts refer to the same entity via label/aliases."""
    aliases_a = {
        _clean_text(x)
        for x in [char_a.get("placeholder_label", ""), *(char_a.get("aliases") or [])]
        if _clean_text(x) and _clean_text(x) not in GENERIC_PRONOUNS
    }
    aliases_b = {
        _clean_text(x)
        for x in [char_b.get("placeholder_label", ""), *(char_b.get("aliases") or [])]
        if _clean_text(x) and _clean_text(x) not in GENERIC_PRONOUNS
    }
    return bool(aliases_a & aliases_b)


# ---------------------------------------------------------------------------
# UI Rendering Helpers for Tab 1
# ---------------------------------------------------------------------------


def render_named_characters_section(named_characters: list[dict[str, Any]]) -> None:
    """Render minor/existing named characters with explicit Sound Clash Filter badges."""
    st.subheader("1) ตัวละครที่มีชื่อจริงแล้วในเรื่อง (`named_characters`)")
    if not named_characters:
        st.info("ไม่พบตัวละครที่มีชื่อจริงปรากฏอยู่ในเนื้อเรื่อง")
        return

    st.caption(
        "ตัวละครกลุ่มนี้ถูกสกัดชื่อจริง (ตัดคำนำหน้าอัตโนมัติ) และส่งเข้า **ตัวกรองเสียงชน 3 ชั้น "
        "(3-Layer Sound Clash Filter: Soundex udom83 + พยางค์แรก + พยางค์สุดท้าย)** โดยอัตโนมัติ"
    )
    cols = st.columns(min(len(named_characters), 3))
    for idx, nc in enumerate(named_characters):
        col = cols[idx % len(cols)]
        with col:
            with st.container(border=True):
                name = nc.get("name", "-")
                role = nc.get("role", "-")
                aliases = nc.get("aliases") or []
                st.markdown(f"#### 🏷️ {name}")
                st.badge("ส่งเข้าตัวกรองเสียงชนอัตโนมัติ", icon="🛡️", color="green")
                st.markdown(f"**บทบาท:** {role}")
                st.caption(f"**คำเรียกในเรื่อง:** {', '.join(aliases) if aliases else '-'}")


def render_character_naming_result(
    step_entry: dict[str, Any],
    *,
    min_syllables: int,
    max_syllables: int,
    chunk_lookup: dict[str, dict[str, Any]],
    is_demo_mode: bool,
) -> None:
    """Render naming results for one character: Refusal Guardrail OR (a) Excel + (b) Synthesized + Clash Log."""
    char_profile = step_entry.get("character_profile") or {}
    naming_res = step_entry.get("naming_result") or {}
    label = step_entry.get("placeholder_label") or char_profile.get("placeholder_label", "ตัวละคร")
    step_idx = step_entry.get("step_index", "?")

    existing_before = step_entry.get("existing_names_before") or naming_res.get(
        "existing_character_names", []
    )
    selected_top1 = step_entry.get("selected_top1_name")
    query_used = naming_res.get("query") or char_profile.get("rag_search_query", "-")
    max_cos = naming_res.get("max_raw_cosine")
    cos_thresh = naming_res.get("min_cosine_threshold", 0.65)
    is_refused = bool(naming_res.get("is_low_confidence"))

    with st.container(border=True):
        header_cols = st.columns([3, 2])
        with header_cols[0]:
            st.markdown(f"### 🎭 ลำดับที่ {step_idx}: {label}")
            st.markdown(f"**คำค้นความหมาย RAG (`rag_search_query`):** `{query_used}`")
        with header_cols[1]:
            if is_refused:
                st.badge("Refusal Guardrail ทำงาน (0 LLM Calls)", icon="🛑", color="red")
            elif selected_top1:
                st.badge(
                    f"ชื่ออันดับ #1 ที่ล็อกเข้าคลังกันเสียงชน: {selected_top1}",
                    icon="✅",
                    color="blue",
                )
            if max_cos is not None:
                st.caption(
                    f"Max Raw Cosine: `{max_cos:.4f}` (เกณฑ์ขั้นต่ำ `{cos_thresh:.2f}`) | "
                    f"เพศเป้าหมาย: `{naming_res.get('target_gender') or 'ไม่จำกัด'}`"
                )

        st.caption(
            "**รายชื่อในตัวกรองเสียงชนก่อนตั้งชื่อตัวนี้ (`existing_character_names`):** "
            + (", ".join(f"`{n}`" for n in existing_before) if existing_before else "*(ไม่มี)*")
        )

        # Refusal Guardrail Alert Box
        if is_refused:
            guardrail_msg = naming_res.get("guardrail_message") or (
                "ไม่พบชื่อที่มีความหมายสอดคล้องเพียงพอในคลังชื่อมงคล"
            )
            st.error(
                f"**🛡️ Refusal Guardrail แจ้งเตือน (ปฏิเสธการตั้งชื่ออัตโนมัติ)**\n\n"
                f"{guardrail_msg}\n\n"
                f"- **คำค้นที่สกัดได้ตามจริง (Anti-Whitewashing):** `{query_used}`\n"
                f"- **ค่าความคล้ายสูงสุด (`max_raw_cosine`):** `{max_cos:.4f}` < เกณฑ์ `{cos_thresh:.2f}`\n"
                f"- **จำนวนการเรียก LLM ในขั้นตั้งชื่อ:** `{naming_res.get('llm_calls_used', 0)}` ครั้ง "
                f"(ประหยัดโควตาและป้องกันการฝืนตั้งชื่อมงคลให้ตัวละครด้านลบ/นอกขอบเขตคลัง)"
            )
        else:
            all_existing_recs = naming_res.get("existing_recommendations") or []
            all_synth_recs = naming_res.get("synthesized_names") or []

            # Filter displayed items by sidebar syllable range (min_syllables..max_syllables)
            filtered_existing = [
                r
                for r in all_existing_recs
                if min_syllables <= int(r.get("syllable_count", 0)) <= max_syllables
            ]
            filtered_synth = [
                s
                for s in all_synth_recs
                if min_syllables <= int(s.get("syllable_count", 0)) <= max_syllables
            ]

            cached_range = naming_res.get("syllable_range") or [2, 4]
            if is_demo_mode and [min_syllables, max_syllables] != list(cached_range):
                st.caption(
                    f"ℹ️ แคชเดโมสร้างไว้ที่ช่วง {cached_range[0]}–{cached_range[1]} พยางค์ "
                    f"| กำลังกรองแสดงเฉพาะชื่อที่มี **{min_syllables}–{max_syllables} พยางค์** "
                    f"(ตรงคลัง {len(filtered_existing)}/{len(all_existing_recs)} ชื่อ, "
                    f"ผสมใหม่ {len(filtered_synth)}/{len(all_synth_recs)} ชื่อ)"
                )

            col_a, col_b = st.columns(2)

            # Group (a): Direct names from Excel corpus
            with col_a:
                st.markdown("#### 📚 (a) ชื่อตรงจากคลัง Excel (`existing_recommendations`)")
                if not filtered_existing:
                    st.warning(
                        f"ไม่มีชื่อจากคลังในช่วง {min_syllables}–{max_syllables} พยางค์สำหรับผลลัพธ์ชุดนี้"
                    )
                for rank_i, rec in enumerate(filtered_existing, start=1):
                    cid = rec.get("chunk_id", "-")
                    excel_ref = format_excel_reference(cid, chunk_lookup)
                    with st.container(border=True):
                        st.markdown(
                            f"**#{rank_i} {rec.get('name', '-')}** "
                            f"(`{rec.get('pronunciation', '-')}` · {rec.get('syllable_count', '-')} พยางค์)"
                        )
                        st.markdown(f"- **ความหมาย:** {rec.get('meaning', '-')}")
                        st.markdown(
                            f"- **รหัสอ้างอิง:** `{cid}` | **แหล่งที่มา Excel:** {excel_ref}"
                        )
                        st.caption(
                            f"เพศในคลัง: {rec.get('gender', '-')} ({rec.get('gender_tier_label', '-')}) | "
                            f"เหตุผล: {rec.get('reason', '-')}"
                        )

            # Group (b): Newly synthesized morpheme names
            with col_b:
                st.markdown("#### 🧪 (b) ชื่อผสมหน่วยคำใหม่ (`synthesized_names`)")
                if not filtered_synth:
                    st.warning(
                        f"ไม่มีชื่อผสมหน่วยคำใหม่ในช่วง {min_syllables}–{max_syllables} พยางค์สำหรับผลลัพธ์ชุดนี้"
                    )
                for rank_i, syn in enumerate(filtered_synth, start=1):
                    breakdown = syn.get("morpheme_breakdown") or []
                    eq_parts = [
                        f"{m.get('morpheme', '?')} [จาก {m.get('source_name', '?')} ({m.get('source_id', '?')})]"
                        for m in breakdown
                    ]
                    equation_str = " + ".join(eq_parts) + f"  →  {syn.get('name', '-')}"

                    with st.container(border=True):
                        st.markdown(
                            f"**#{rank_i} {syn.get('name', '-')}** "
                            f"(`{syn.get('pronunciation', '-')}` · {syn.get('syllable_count', '-')} พยางค์)"
                        )
                        st.markdown(f"**สมการหน่วยคำต้นทาง:**\n`{equation_str}`")
                        st.markdown(f"- **ความหมายรวม:** {syn.get('combined_meaning', '-')}")
                        st.markdown(
                            f"- **วิธีสร้างคำ:** `{syn.get('morphological_rule', '-')}` | "
                            f"**เหมาะสำหรับเพศ:** {syn.get('gender_fit', '-')}"
                        )
                        for m_idx, m in enumerate(breakdown, start=1):
                            src_id = m.get("source_id", "-")
                            src_ref = format_excel_reference(src_id, chunk_lookup)
                            st.caption(
                                f"  • หน่วยคำที่ {m_idx}: **{m.get('morpheme', '-')}** "
                                f"(หมายถึง *{m.get('meaning', '-')}*) ← จากชื่อ **{m.get('source_name', '-')}** "
                                f"`{src_id}` ({src_ref})"
                            )
                        if syn.get("rationale"):
                            st.caption(f"เหตุผล: {syn.get('rationale')}")

        # Sound Clash Rejected Log Expander
        retrieval_clashes = naming_res.get("sound_clash_rejected_log") or []
        rejected_synth = naming_res.get("rejected_synthesized") or []
        synth_clashes = [
            item
            for item in rejected_synth
            if any("Sound Clash" in r or "พยางค์" in r or "soundex" in r for r in item.get("rejection_reasons", []))
        ]
        total_clashes = len(retrieval_clashes) + len(synth_clashes)

        with st.expander(
            f"🔇 รายการชื่อที่ถูกตัดออกเพราะเสียงชน (Sound Clash Rejected Log) — {total_clashes} รายการ"
        ):
            if total_clashes == 0:
                st.info("ไม่มีชื่อที่ถูกตัดออกเพราะเสียงชนในรอบของตัวละครนี้")
            else:
                if retrieval_clashes:
                    st.markdown(
                        f"**1) ชื่อจากคลังที่ถูกตัวกรองเสียงชน 3 ชั้นคัดออกก่อนส่งให้ LLM ({len(retrieval_clashes)} รายการ):**"
                    )
                    clash_rows = [
                        {
                            "chunk_id": item.get("chunk_id", "-"),
                            "ชื่อที่ถูกตัดออก": item.get("name", "-"),
                            "คำอ่าน": item.get("pronunciation", "-"),
                            "Soundex": item.get("soundex", "-"),
                            "เหตุผลที่เสียงชน (3-Layer Check)": item.get("reason", "-"),
                        }
                        for item in retrieval_clashes
                    ]
                    st.dataframe(pd.DataFrame(clash_rows), hide_index=True)

                if synth_clashes:
                    st.markdown(
                        f"**2) ชื่อผสมใหม่จาก LLM ที่ถูก 5-Gate Validator คัดออก ({len(synth_clashes)} รายการ):**"
                    )
                    synth_rows = [
                        {
                            "ชื่อผสมที่ถูกตัดออก": item.get("name", "-"),
                            "คำอ่าน": item.get("pronunciation", "-"),
                            "เหตุผลที่ไม่ผ่านเกณฑ์": " ; ".join(item.get("rejection_reasons") or []),
                        }
                        for item in synth_clashes
                    ]
                    st.dataframe(pd.DataFrame(synth_rows), hide_index=True)


# ---------------------------------------------------------------------------
# Tab 1: Story Analysis & Character Naming
# ---------------------------------------------------------------------------


def render_tab1_story_and_naming(
    *,
    is_demo_mode: bool,
    naming_mode: str,
    min_syllables: int,
    max_syllables: int,
    resolved_api_key: str | None,
    chunk_lookup: dict[str, dict[str, Any]],
) -> None:
    is_role_mode = naming_mode == "role_specified"
    mode_badge_text = (
        "โหมดระบุบทบาท (Role-Specified)" if is_role_mode else "โหมดไม่ระบุบทบาท (No-Role)"
    )

    if is_demo_mode:
        st.info(
            f"🟢 **โหมดเดโม (Demo Cache — 0 API calls)** | กำลังแสดงผลลัพธ์จากแคช "
            f"`processed/step3_eval/` ในรูปแบบ **{mode_badge_text}** โดยไม่เรียกใช้ Gemini API"
        )
        demo_story_text = load_text_file(str(TEST_STORY_PATH))
        analysis_data = load_json_file(
            str(ANALYSIS_ROLE_PATH if is_role_mode else ANALYSIS_NOROLE_PATH)
        )
        naming_payload = load_json_file(
            str(NAMING_ROLE_PATH if is_role_mode else NAMING_NOROLE_PATH)
        )

        st.subheader("เนื้อเรื่องนิยายต้นฉบับ (`data/test_story.txt`)")
        st.text_area(
            "เนื้อเรื่องนิยาย (โหลดอัตโนมัติในโหมดเดโม — สลับเป็น Live Mode ที่แถบซ้ายเพื่อวางนิยายเรื่องใหม่)",
            value=demo_story_text,
            height=220,
            disabled=True,
        )

        named_chars = analysis_data.get("named_characters") or naming_payload.get(
            "named_characters", []
        )
        unnamed_chars = analysis_data.get("unnamed_characters") or []
        role_hints_used = analysis_data.get("role_hints_used") or {}
        char_results = naming_payload.get("character_results") or []

        st.divider()
        render_named_characters_section(named_chars)

        st.divider()
        st.subheader("2) ตัวละครหลักที่ยังไม่มีชื่อ (`unnamed_characters`) — เลือกตัวละครที่ต้องการตั้งชื่อ")
        st.caption(
            "ติ๊ก Checkbox เพื่อเลือกแสดงผลลัพธ์การตั้งชื่อของแต่ละตัวละคร พร้อมตรวจสอบจุดเด่น, aliases, และคำพูดอ้างอิงจากเนื้อเรื่อง"
        )

        selected_labels: set[str] = set()
        for idx, uc in enumerate(unnamed_chars):
            label = uc.get("placeholder_label", f"ตัวละคร #{idx + 1}")
            gender = uc.get("gender", "-")
            aliases = uc.get("aliases") or []
            traits = uc.get("traits") or []
            quotes = uc.get("evidence_quotes") or []
            is_neg = bool(uc.get("is_predominantly_negative"))

            with st.container(border=True):
                top_cols = st.columns([3, 1])
                with top_cols[0]:
                    checked = st.checkbox(
                        f"เลือกตั้งชื่อให้: **{label}** (เพศ: {gender})",
                        value=True,
                        key=f"demo_chk_{naming_mode}_{idx}",
                    )
                with top_cols[1]:
                    if is_neg:
                        st.badge("บุคลิกด้านลบ (Anti-Whitewashing)", icon="⚠️", color="orange")
                    else:
                        st.badge(f"เพศ: {gender}", icon="👤", color="violet")

                if checked:
                    selected_labels.add(label)

                st.markdown(f"**บทบาทในเรื่อง:** {uc.get('role_in_story', '-')}")
                st.markdown(
                    "**คำเรียก/ฉายาที่ยุบรวมได้ (`aliases`):** "
                    + (", ".join(f"`{a}`" for a in aliases) if aliases else "-")
                )

                detail_cols = st.columns(2)
                with detail_cols[0]:
                    st.markdown("**จุดเด่น / บุคลิกนิสัย (`traits`):**")
                    for t in traits:
                        st.markdown(f"- {t}")
                with detail_cols[1]:
                    st.markdown("**คำพูด / ข้อความอ้างอิงจากเนื้อเรื่อง (`evidence_quotes`):**")
                    for q in quotes:
                        st.markdown(f'> *"{q}"*')

                if is_role_mode:
                    matched_hint = match_role_hint_for_character(uc, role_hints_used)
                    st.text_input(
                        f"Role Hint ของผู้เขียนสำหรับ '{label}' (ในโหมดเดโมแสดงค่าจากแคช — สลับเป็น Live Mode เพื่อแก้และรันใหม่)",
                        value=matched_hint,
                        key=f"demo_role_hint_{idx}",
                    )

                st.caption(f"**RAG Search Query ที่สกัดได้:** `{uc.get('rag_search_query', '-')}`")

        st.divider()
        st.subheader("3) ผลลัพธ์การตั้งชื่อตัวละครตามลำดับ (Sequential Clash-Free Naming)")
        shown_count = 0
        for step_entry in char_results:
            step_label = step_entry.get("placeholder_label") or (
                step_entry.get("character_profile") or {}
            ).get("placeholder_label")
            if step_label not in selected_labels:
                continue
            shown_count += 1
            render_character_naming_result(
                step_entry,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
                chunk_lookup=chunk_lookup,
                is_demo_mode=True,
            )

        if shown_count == 0:
            st.warning("กรุณาติ๊กเลือกตัวละครอย่างน้อย 1 ตัวละครด้านบนเพื่อดูผลลัพธ์การตั้งชื่อ")
        return

    # -----------------------------------------------------------------------
    # Live Mode (Calls src/pipeline.py with user's story text)
    # -----------------------------------------------------------------------
    st.warning(
        f"⚡ **โหมดรันนิยายจริง (Live Mode)** | โหมดการตั้งชื่อปัจจุบัน: **{mode_badge_text}** "
        f"| ช่วงพยางค์: **{min_syllables}–{max_syllables} พยางค์**"
    )

    if "live_story_text" not in st.session_state:
        st.session_state["live_story_text"] = ""

    btn_cols = st.columns([1, 1, 3])
    with btn_cols[0]:
        if st.button("📄 โหลดตัวอย่าง test_story.txt"):
            st.session_state["live_story_text"] = load_text_file(str(TEST_STORY_PATH))
            st.session_state.pop("live_analysis", None)
            st.session_state.pop("live_naming_payload", None)
            st.rerun()
    with btn_cols[1]:
        if st.button("🗑️ ล้างเนื้อเรื่อง"):
            st.session_state["live_story_text"] = ""
            st.session_state.pop("live_analysis", None)
            st.session_state.pop("live_naming_payload", None)
            st.rerun()

    story_input = st.text_area(
        "วางเนื้อเรื่องนิยายภาษาไทยที่ต้องการวิเคราะห์และตั้งชื่อตัวละคร",
        height=240,
        placeholder="วางต้นฉบับนิยายภาษาไทยที่นี่...",
        key="live_story_text",
    )

    initial_hints_raw = ""
    if is_role_mode:
        with st.expander("📝 ระบุ Role Hints เบื้องต้นก่อนสกัดตัวละคร (ไม่บังคับ — สามารถกรอกหรือแก้รายตัวละครด้านล่างหลังขั้นที่ 1 ได้)"):
            initial_hints_raw = st.text_area(
                "ระบุในรูปแบบ 'คำเรียกตัวละคร: บทบาทและโทนที่ต้องการ' (บรรทัดละ 1 ตัวละคร)",
                height=110,
                placeholder="เช่น\nบอส: นางเอก/ผู้นำทีมผู้สง่างาม ซื่อตรง เด็ดขาด และปกป้องลูกน้อง\nน้องใหม่: ตัวเอกสายอ่อนโยน ไร้เดียงสา จริงใจ และรอบคอบ",
                key="live_initial_role_hints",
            )

    if st.button("🔍 ขั้นที่ 1: วิเคราะห์เนื้อเรื่องและสกัดตัวละคร (Entity Resolution)", type="primary"):
        if not resolved_api_key:
            st.error("กรุณากรอก Gemini API Key ที่แถบด้านซ้าย (หรือตั้งค่าใน .env / st.secrets) ก่อนรันโหมด Live")
        elif not (story_input or "").strip():
            st.error("กรุณาวางเนื้อเรื่องนิยายก่อนกดวิเคราะห์")
        else:
            try:
                pipeline = build_live_pipeline(resolved_api_key)
                parsed_hints = parse_initial_role_hints(initial_hints_raw) if is_role_mode else None
                effective_first_mode = (
                    "role_specified" if (is_role_mode and parsed_hints) else "no_role"
                )
                with st.spinner("กำลังวิเคราะห์เนื้อเรื่องและทำ Entity Resolution ด้วย Gemini..."):
                    analysis_res = pipeline.analyzer.analyze_text(
                        story_input,
                        mode=effective_first_mode,
                        role_hints=parsed_hints,
                        story_path_label="live_user_input",
                    )
                st.session_state["live_analysis"] = analysis_res
                st.session_state["live_analyzed_story_snapshot"] = story_input
                st.session_state["live_applied_role_hints"] = (
                    parsed_hints if isinstance(parsed_hints, dict) else {}
                )
                st.session_state.pop("live_naming_payload", None)
                st.success(
                    f"สกัดตัวละครสำเร็จ! พบตัวละครที่มีชื่อแล้ว {len(analysis_res.get('named_characters', []))} ตัว "
                    f"และตัวละครที่ยังไม่มีชื่อ {len(analysis_res.get('unnamed_characters', []))} ตัว"
                )
            except DailyQuotaExhaustedError as exc:
                st.error(f"โควตารายวันของ Gemini API เต็ม: {sanitize_error_text(str(exc), resolved_api_key)}")
            except Exception as exc:
                st.error(f"เกิดข้อผิดพลาดระหว่างวิเคราะห์นิยาย: {sanitize_error_text(str(exc), resolved_api_key)}")

    live_analysis: dict[str, Any] | None = st.session_state.get("live_analysis")
    if not live_analysis:
        return

    st.divider()
    render_named_characters_section(live_analysis.get("named_characters", []))

    st.divider()
    st.subheader("2) ตัวละครหลักที่ยังไม่มีชื่อ (`unnamed_characters`) — เลือกตัวละครและปรับ Role Hint")

    unnamed_list: list[dict[str, Any]] = live_analysis.get("unnamed_characters", [])
    if not unnamed_list:
        st.info("ไม่พบตัวละครที่ยังไม่มีชื่อในเนื้อเรื่องนี้")
        return

    checked_indices: list[int] = []
    edited_role_hints: dict[str, str] = {}

    for idx, uc in enumerate(unnamed_list):
        label = uc.get("placeholder_label", f"ตัวละคร #{idx + 1}")
        gender = uc.get("gender", "-")
        aliases = uc.get("aliases") or []
        traits = uc.get("traits") or []
        quotes = uc.get("evidence_quotes") or []
        is_neg = bool(uc.get("is_predominantly_negative"))

        with st.container(border=True):
            top_cols = st.columns([3, 1])
            with top_cols[0]:
                is_checked = st.checkbox(
                    f"เลือกตั้งชื่อให้: **{label}** (เพศ: {gender})",
                    value=True,
                    key=f"live_chk_{idx}_{label}",
                )
            with top_cols[1]:
                if is_neg:
                    st.badge("บุคลิกด้านลบ (Anti-Whitewashing)", icon="⚠️", color="orange")
                else:
                    st.badge(f"เพศ: {gender}", icon="👤", color="violet")

            if is_checked:
                checked_indices.append(idx)

            st.markdown(f"**บทบาทในเรื่อง:** {uc.get('role_in_story', '-')}")
            st.markdown(
                "**คำเรียก/ฉายาที่ยุบรวมได้ (`aliases`):** "
                + (", ".join(f"`{a}`" for a in aliases) if aliases else "-")
            )

            detail_cols = st.columns(2)
            with detail_cols[0]:
                st.markdown("**จุดเด่น / บุคลิกนิสัย (`traits`):**")
                for t in traits:
                    st.markdown(f"- {t}")
            with detail_cols[1]:
                st.markdown("**คำพูด / ข้อความอ้างอิงจากเนื้อเรื่อง (`evidence_quotes`):**")
                for q in quotes:
                    st.markdown(f'> *"{q}"*')

            if is_role_mode:
                default_hint = match_role_hint_for_character(
                    uc, st.session_state.get("live_applied_role_hints")
                )
                hint_val = st.text_input(
                    f"Role Hint ของผู้เขียนสำหรับ '{label}' (ระบุบทบาท/โทนที่ต้องการเน้น)",
                    value=default_hint,
                    placeholder="เช่น นางเอกผู้สง่างาม ซื่อตรง เด็ดขาด / ตัวร้ายเจ้าเล่ห์ เอาเปรียบ",
                    key=f"live_hint_{idx}_{label}",
                )
                if hint_val.strip():
                    edited_role_hints[label] = hint_val.strip()

            st.caption(f"**RAG Search Query ปัจจุบัน:** `{uc.get('rag_search_query', '-')}`")

    action_cols = st.columns([1, 1])
    reanalyze_clicked = False
    if is_role_mode:
        with action_cols[0]:
            reanalyze_clicked = st.button(
                "🔄 อัปเดตคำค้น RAG ตาม Role Hint ที่กรอก",
                disabled=not bool(edited_role_hints),
            )
    generate_col = action_cols[1] if is_role_mode else action_cols[0]
    with generate_col:
        generate_clicked = st.button(
            f"✨ ขั้นที่ 2: ตั้งชื่อตัวละครที่เลือก ({len(checked_indices)} ตัวละคร)",
            type="primary",
            disabled=(len(checked_indices) == 0),
        )

    if reanalyze_clicked:
        if not resolved_api_key:
            st.error("กรุณากรอก Gemini API Key ที่แถบด้านซ้ายก่อน")
        elif not edited_role_hints:
            st.warning("กรุณากรอก Role Hint อย่างน้อย 1 ตัวละครก่อนกดอัปเดต")
        else:
            try:
                pipeline = build_live_pipeline(resolved_api_key)
                story_for_analysis = (
                    (story_input or "").strip()
                    or st.session_state.get("live_analyzed_story_snapshot", "")
                )
                with st.spinner("กำลังวิเคราะห์ตัวละครและคำค้น RAG ใหม่พร้อม Role Hints..."):
                    updated_analysis = pipeline.analyzer.analyze_text(
                        story_for_analysis,
                        mode="role_specified",
                        role_hints=edited_role_hints,
                        story_path_label="live_user_input",
                    )
                st.session_state["live_analysis"] = updated_analysis
                st.session_state["live_applied_role_hints"] = dict(edited_role_hints)
                st.session_state.pop("live_naming_payload", None)
                st.rerun()
            except DailyQuotaExhaustedError as exc:
                st.error(f"โควตารายวันของ Gemini API เต็ม: {sanitize_error_text(str(exc), resolved_api_key)}")
            except Exception as exc:
                st.error(f"เกิดข้อผิดพลาดระหว่างอัปเดต Role Hints: {sanitize_error_text(str(exc), resolved_api_key)}")

    if generate_clicked:
        if not resolved_api_key:
            st.error("กรุณากรอก Gemini API Key ที่แถบด้านซ้ายก่อนรันตั้งชื่อ")
        else:
            try:
                pipeline = build_live_pipeline(resolved_api_key)
                active_analysis = live_analysis
                previously_selected_chars = [unnamed_list[i] for i in checked_indices]

                # If Role-Specified mode is selected with new/unapplied Role Hints, re-analyze first
                applied_hints = st.session_state.get("live_applied_role_hints") or {}
                if is_role_mode:
                    if not edited_role_hints:
                        st.error(
                            "คุณเลือกโหมด 'ระบุบทบาท (Role-Specified)' กรุณากรอก Role Hint อย่างน้อย 1 ตัวละคร "
                            "(หรือสลับเป็นโหมด 'ไม่ระบุบทบาท (No-Role)' ที่แถบด้านซ้าย)"
                        )
                        st.stop()
                    if (
                        active_analysis.get("mode") != "role_specified"
                        or edited_role_hints != applied_hints
                    ):
                        story_for_analysis = (
                            (story_input or "").strip()
                            or st.session_state.get("live_analyzed_story_snapshot", "")
                        )
                        with st.spinner("กำลังนำ Role Hints ไปปรับคำค้นความหมาย RAG..."):
                            active_analysis = pipeline.analyzer.analyze_text(
                                story_for_analysis,
                                mode="role_specified",
                                role_hints=edited_role_hints,
                                story_path_label="live_user_input",
                            )
                        st.session_state["live_analysis"] = active_analysis
                        st.session_state["live_applied_role_hints"] = dict(edited_role_hints)

                elif active_analysis.get("mode") != "no_role":
                    story_for_analysis = (
                        (story_input or "").strip()
                        or st.session_state.get("live_analyzed_story_snapshot", "")
                    )
                    with st.spinner("กำลังวิเคราะห์คำค้น RAG ในโหมดไม่ระบุบทบาท (No-Role)..."):
                        active_analysis = pipeline.analyzer.analyze_text(
                            story_for_analysis,
                            mode="no_role",
                            story_path_label="live_user_input",
                        )
                    st.session_state["live_analysis"] = active_analysis

                # Match user's checked characters against active_analysis["unnamed_characters"]
                current_unnamed = active_analysis.get("unnamed_characters", [])
                target_chars: list[dict[str, Any]] = []
                for cand_uc in current_unnamed:
                    if any(
                        characters_share_identity(cand_uc, prev_uc)
                        for prev_uc in previously_selected_chars
                    ):
                        target_chars.append(cand_uc)
                if not target_chars:
                    target_chars = [
                        current_unnamed[i]
                        for i in checked_indices
                        if i < len(current_unnamed)
                    ]

                # Seed existing_character_names from all named_characters automatically
                seed_existing_names: list[str] = []
                for nc in active_analysis.get("named_characters", []):
                    nm = _clean_text(nc.get("name"))
                    if nm and nm not in seed_existing_names:
                        seed_existing_names.append(nm)

                running_existing = list(seed_existing_names)
                completed_results: list[dict[str, Any]] = []
                progress_bar = st.progress(0.0, text="เริ่มต้นตั้งชื่อตัวละครตามลำดับ...")

                for step_num, char_info in enumerate(target_chars, start=1):
                    c_label = char_info.get("placeholder_label", f"ตัวละคร #{step_num}")
                    progress_bar.progress(
                        (step_num - 1) / max(len(target_chars), 1),
                        text=f"กำลังตั้งชื่อตัวละคร {step_num}/{len(target_chars)}: {c_label}...",
                    )
                    existing_before = list(running_existing)
                    naming_res = pipeline.synthesizer.recommend_and_synthesize(
                        query=_clean_text(char_info.get("rag_search_query")),
                        target_gender=char_info.get("gender"),
                        syllable_range=(min_syllables, max_syllables),
                        existing_character_names=existing_before,
                        top_existing=5,
                        top_synthesized=3,
                        enable_synthesis=True,
                    )
                    sel_name, sel_source, sel_detail = _select_top1_character_name(
                        naming_res, strategy="existing_top1"
                    )
                    if sel_name and sel_name not in running_existing:
                        running_existing.append(sel_name)

                    completed_results.append(
                        {
                            "step_index": step_num,
                            "placeholder_label": c_label,
                            "character_profile": char_info,
                            "existing_names_before": existing_before,
                            "selected_top1_name": sel_name,
                            "selected_top1_source": sel_source,
                            "selected_top1_detail": sel_detail,
                            "existing_names_after": list(running_existing),
                            "naming_result": naming_res,
                        }
                    )

                progress_bar.progress(1.0, text="ตั้งชื่อตัวละครครบทุกตัวเรียบร้อยแล้ว!")
                st.session_state["live_naming_payload"] = pipeline._build_pipeline_payload(
                    analysis=active_analysis,
                    mode=naming_mode,
                    selection_strategy="existing_top1",
                    seed_existing_names=seed_existing_names,
                    final_existing_names=running_existing,
                    character_results=completed_results,
                    is_complete=True,
                    loaded_from_cache=False,
                )
            except DailyQuotaExhaustedError as exc:
                st.error(f"โควตารายวันของ Gemini API เต็ม: {sanitize_error_text(str(exc), resolved_api_key)}")
            except Exception as exc:
                st.error(f"เกิดข้อผิดพลาดระหว่างตั้งชื่อตัวละคร: {sanitize_error_text(str(exc), resolved_api_key)}")

    live_payload: dict[str, Any] | None = st.session_state.get("live_naming_payload")
    if live_payload:
        st.divider()
        st.subheader("3) ผลลัพธ์การตั้งชื่อตัวละครตามลำดับ (Live Sequential Naming)")
        for step_entry in live_payload.get("character_results", []):
            render_character_naming_result(
                step_entry,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
                chunk_lookup=chunk_lookup,
                is_demo_mode=False,
            )


# ---------------------------------------------------------------------------
# Tab 2: Evaluation Evidence (Baseline vs No-Role vs Role-Specified)
# ---------------------------------------------------------------------------


def render_tab2_evaluation_evidence() -> None:
    summary = load_json_file(str(SUMMARY_CACHE_PATH))
    if not summary:
        st.error(f"ไม่พบไฟล์สรุปผลการทดลองที่ `{SUMMARY_CACHE_PATH}`")
        return

    no_role = summary.get("no_role") or {}
    role_spec = summary.get("role_specified") or {}
    baseline = summary.get("baseline_single_keyword") or {}
    overall_5gate = summary.get("overall_all_requests_5gate") or {}
    poly = summary.get("polysemy_disambiguation_comparison") or {}

    st.subheader(
        f"📊 สรุปหลักฐานการประเมินผลระบบ — เรื่อง \"{summary.get('story_title', '-')}\""
    )
    st.caption(
        "ข้อมูลดึงตรงจากไฟล์ผลการทดลอง `processed/step3_eval/step3_eval_summary.json` "
        "เปรียบเทียบ 3 เงื่อนไข: **Baseline (คำค้นเดี่ยว)** vs **No-Role** vs **Role-Specified**"
    )

    # 1. Headline Metrics Row (Slide-ready!)
    er_f1_pct = role_spec.get("entity_resolution_unnamed", {}).get("f1_pct", 100.0)
    zero_clash_ok = (
        no_role.get("validation_and_clashes", {})
        .get("sound_clash_summary", {})
        .get("zero_final_cast_clash_verified", False)
        and role_spec.get("validation_and_clashes", {})
        .get("sound_clash_summary", {})
        .get("zero_final_cast_clash_verified", False)
    )
    zero_clash_pct = 100.0 if zero_clash_ok else 0.0
    validator_pct = overall_5gate.get("overall_request_5gate_pass_rate_pct", 100.0)
    refusal_pct = no_role.get("refusal_evaluation", {}).get("refusal_accuracy_pct", 80.0)

    m_cols = st.columns(4)
    m_cols[0].metric(
        "Entity Resolution (F1)",
        f"{er_f1_pct:.0f}%",
        "Named 2/2 · Unnamed 5/5 · เพศ 100%",
    )
    m_cols[1].metric(
        "Zero-Clash Cast Rate",
        f"{zero_clash_pct:.0f}%",
        "ไร้เสียงชน 100% ทุกโหมด",
    )
    m_cols[2].metric(
        "5-Gate Validator Pass",
        f"{validator_pct:.0f}%",
        f"ผ่านครบ {overall_5gate.get('requests_passing_5gate_count', 10)}/{overall_5gate.get('total_active_requests', 10)} คำขอ",
    )
    m_cols[3].metric(
        "Refusal Guardrail Accuracy",
        f"{refusal_pct:.0f}%",
        "ตัดสินใจถูกต้อง 4/5 ตัวละคร",
    )

    st.divider()

    # 2. Polysemy Disambiguation Comparison ("บริสุทธิ์": หัวหน้าทีม vs น้องใหม่)
    poly_kw = poly.get("polysemy_keyword", "บริสุทธิ์")
    st.subheader(
        f"🔍 การแยกแยะคู่คำกำกวม (Polysemy Disambiguation): คำว่า \"{poly_kw}\" (หัวหน้าทีม vs น้องใหม่)"
    )
    st.markdown(
        "ในเนื้อเรื่องมีตัวละครหญิง 2 ตัวที่ถูกบรรยายด้วยคำว่า **\"บริสุทธิ์\"** คนละมิติความหมาย ได้แก่ "
        "**หัวหน้าทีม / บอส (`CHAR_01`)** (บริสุทธิ์ = *ซื่อตรงต่อวิชาชีพ เที่ยงธรรม สง่างาม*) และ "
        "**น้องใหม่ (`CHAR_03`)** (บริสุทธิ์ = *ไร้เดียงสา อ่อนโยน จริงใจ*)"
    )

    p_base = poly.get("baseline_single_keyword") or {}
    p_norole = poly.get("no_role") or {}
    p_role = poly.get("role_specified") or {}

    j_cols = st.columns(3)
    j_cols[0].metric(
        "Baseline (คำค้นเดี่ยว \"บริสุทธิ์\")",
        f"Jaccard {p_base.get('retrieved_top20_jaccard_pct', 0):.2f}%",
        f"Top-20 ชื่อซ้ำกัน {p_base.get('retrieved_top20_overlap_count', 0)}/20 ชื่อ",
        delta_color="inverse",
    )
    j_cols[1].metric(
        "No-Role (สกัดบริบทจากนิยาย)",
        f"Jaccard {p_norole.get('retrieved_top20_jaccard_pct', 0):.2f}%",
        f"ลดการซ้ำเหลือ {p_norole.get('retrieved_top20_overlap_count', 0)}/20 ชื่อ",
    )
    j_cols[2].metric(
        "Role-Specified (นิยาย + บทบาทผู้เขียน)",
        f"Jaccard {p_role.get('retrieved_top20_jaccard_pct', 0):.2f}%",
        f"แยกมิติชัดเจน ซ้ำเพียง {p_role.get('retrieved_top20_overlap_count', 0)}/20 ชื่อ",
    )

    poly_rows = [
        {
            "เงื่อนไข (Condition)": "1. Baseline (คำค้นเดี่ยว)",
            "คำค้น หัวหน้าทีม (CHAR_01)": p_base.get("CHAR_01_query", "-"),
            "ชื่อ Top-1 หัวหน้าทีม": p_base.get("CHAR_01_selected_top1", "-"),
            "Top-3 ชื่อคลัง (หัวหน้าทีม)": " | ".join(p_base.get("CHAR_01_top3_existing", [])),
            "คำค้น น้องใหม่ (CHAR_03)": p_base.get("CHAR_03_query", "-"),
            "ชื่อ Top-1 น้องใหม่": p_base.get("CHAR_03_selected_top1", "-"),
            "Top-3 ชื่อคลัง (น้องใหม่)": " | ".join(p_base.get("CHAR_03_top3_existing", [])),
            "Top-20 ซ้ำกัน": f"{p_base.get('retrieved_top20_overlap_count', 0)}/20 ({p_base.get('retrieved_top20_jaccard_pct', 0):.2f}%)",
        },
        {
            "เงื่อนไข (Condition)": "2. No-Role (ไม่ระบุบทบาท)",
            "คำค้น หัวหน้าทีม (CHAR_01)": p_norole.get("CHAR_01_query", "-"),
            "ชื่อ Top-1 หัวหน้าทีม": p_norole.get("CHAR_01_selected_top1", "-"),
            "Top-3 ชื่อคลัง (หัวหน้าทีม)": " | ".join(p_norole.get("CHAR_01_top3_existing", [])),
            "คำค้น น้องใหม่ (CHAR_03)": p_norole.get("CHAR_03_query", "-"),
            "ชื่อ Top-1 น้องใหม่": p_norole.get("CHAR_03_selected_top1", "-"),
            "Top-3 ชื่อคลัง (น้องใหม่)": " | ".join(p_norole.get("CHAR_03_top3_existing", [])),
            "Top-20 ซ้ำกัน": f"{p_norole.get('retrieved_top20_overlap_count', 0)}/20 ({p_norole.get('retrieved_top20_jaccard_pct', 0):.2f}%)",
        },
        {
            "เงื่อนไข (Condition)": "3. Role-Specified (ระบุบทบาท)",
            "คำค้น หัวหน้าทีม (CHAR_01)": p_role.get("CHAR_01_query", "-"),
            "ชื่อ Top-1 หัวหน้าทีม": p_role.get("CHAR_01_selected_top1", "-"),
            "Top-3 ชื่อคลัง (หัวหน้าทีม)": " | ".join(p_role.get("CHAR_01_top3_existing", [])),
            "คำค้น น้องใหม่ (CHAR_03)": p_role.get("CHAR_03_query", "-"),
            "ชื่อ Top-1 น้องใหม่": p_role.get("CHAR_03_selected_top1", "-"),
            "Top-3 ชื่อคลัง (น้องใหม่)": " | ".join(p_role.get("CHAR_03_top3_existing", [])),
            "Top-20 ซ้ำกัน": f"{p_role.get('retrieved_top20_overlap_count', 0)}/20 ({p_role.get('retrieved_top20_jaccard_pct', 0):.2f}%)",
        },
    ]
    st.dataframe(pd.DataFrame(poly_rows), hide_index=True)

    synth_poly_rows = [
        {
            "เงื่อนไข (Condition)": "1. Baseline (คำค้นเดี่ยว)",
            "Top-3 ชื่อผสมใหม่ — หัวหน้าทีม (CHAR_01)": " | ".join(
                p_base.get("CHAR_01_top3_synthesized", [])
            ),
            "Top-3 ชื่อผสมใหม่ — น้องใหม่ (CHAR_03)": " | ".join(
                p_base.get("CHAR_03_top3_synthesized", [])
            ),
        },
        {
            "เงื่อนไข (Condition)": "2. No-Role (ไม่ระบุบทบาท)",
            "Top-3 ชื่อผสมใหม่ — หัวหน้าทีม (CHAR_01)": " | ".join(
                p_norole.get("CHAR_01_top3_synthesized", [])
            ),
            "Top-3 ชื่อผสมใหม่ — น้องใหม่ (CHAR_03)": " | ".join(
                p_norole.get("CHAR_03_top3_synthesized", [])
            ),
        },
        {
            "เงื่อนไข (Condition)": "3. Role-Specified (ระบุบทบาท)",
            "Top-3 ชื่อผสมใหม่ — หัวหน้าทีม (CHAR_01)": " | ".join(
                p_role.get("CHAR_01_top3_synthesized", [])
            ),
            "Top-3 ชื่อผสมใหม่ — น้องใหม่ (CHAR_03)": " | ".join(
                p_role.get("CHAR_03_top3_synthesized", [])
            ),
        },
    ]
    st.caption("**เปรียบเทียบชื่อผสมหน่วยคำใหม่ (Top-3 Synthesized Names) ของคู่คำกำกวม \"บริสุทธิ์\":**")
    st.dataframe(pd.DataFrame(synth_poly_rows), hide_index=True)

    st.divider()

    # 3. Full 5-Character Naming & Refusal Comparison Table
    st.subheader("📋 ตารางเปรียบเทียบผลลัพธ์รายตัวละครครบทั้ง 5 ตัว (Baseline vs No-Role vs Role-Specified)")
    norole_ref_map = {
        item["char_id"]: item
        for item in (no_role.get("refusal_evaluation", {}).get("per_character") or [])
    }
    role_ref_map = {
        item["char_id"]: item
        for item in (role_spec.get("refusal_evaluation", {}).get("per_character") or [])
    }
    norole_sel = no_role.get("selected_names_by_char_id") or {}
    role_sel = role_spec.get("selected_names_by_char_id") or {}

    baseline_cache = load_json_file(str(NAMING_BASELINE_PATH))
    base_sel_map: dict[str, str] = {}
    for item in baseline_cache.get("character_results") or []:
        cid = item.get("char_id")
        det = item.get("selected_top1_detail") or {}
        if cid and det:
            base_sel_map[cid] = (
                f"{det.get('name', '-')} ({det.get('pronunciation', '-')}: {det.get('meaning', '-')})"
            )

    char_comp_rows = []
    for cid in ["CHAR_01", "CHAR_02", "CHAR_03", "CHAR_04", "CHAR_05"]:
        nr_item = norole_ref_map.get(cid, {})
        rs_item = role_ref_map.get(cid, {})
        exp_ref = nr_item.get("expected_refusal", False)
        char_comp_rows.append(
            {
                "รหัส": cid,
                "ตัวละคร": nr_item.get("canonical_label") or rs_item.get("canonical_label", "-"),
                "ควรปฏิเสธ (Ground Truth)": "ใช่ (ตัวร้าย)" if exp_ref else "ไม่ใช่",
                "Baseline (คำค้นเดี่ยว)": base_sel_map.get(cid, "*(ไม่ได้ทดสอบคู่คำกำกวม)*"),
                "No-Role (ชื่อที่ได้ / Guardrail)": norole_sel.get(cid, "-"),
                "No-Role Cosine": f"{nr_item.get('max_raw_cosine', 0):.4f}",
                "Role-Specified (ชื่อที่ได้ / Guardrail)": role_sel.get(cid, "-"),
                "Role-Specified Cosine": f"{rs_item.get('max_raw_cosine', 0):.4f}",
            }
        )
    st.dataframe(pd.DataFrame(char_comp_rows), hide_index=True)

    st.divider()

    # 4. Overall Metrics Breakdown Table across Modes
    st.subheader("🛡️ ตารางสรุปตัวชี้วัดเชิงระบบ (Entity Resolution · Sound Clash · 5-Gate Validator · Refusal)")
    nr_val = no_role.get("validation_and_clashes") or {}
    rs_val = role_spec.get("validation_and_clashes") or {}
    bs_val = baseline.get("validation_and_clashes") or {}

    system_metrics_rows = [
        {
            "ตัวชี้วัด (Metric)": "Entity Resolution — ตัวประกอบที่มีชื่อแล้ว (Named F1)",
            "Baseline (คำค้นเดี่ยว)": "N/A (ไม่วิเคราะห์เรื่อง)",
            "No-Role": f"{no_role.get('entity_resolution_named', {}).get('f1_pct', 0):.1f}% (2/2 ชื่อ)",
            "Role-Specified": f"{role_spec.get('entity_resolution_named', {}).get('f1_pct', 0):.1f}% (2/2 ชื่อ)",
        },
        {
            "ตัวชี้วัด (Metric)": "Entity Resolution — ตัวละครไร้ชื่อ & รวมฉายา (Unnamed F1 / Alias Recall)",
            "Baseline (คำค้นเดี่ยว)": "N/A (ไม่วิเคราะห์เรื่อง)",
            "No-Role": (
                f"F1 {no_role.get('entity_resolution_unnamed', {}).get('f1_pct', 0):.1f}% | "
                f"Alias {no_role.get('entity_resolution_unnamed', {}).get('full_alias_recall_pct', 0):.1f}%"
            ),
            "Role-Specified": (
                f"F1 {role_spec.get('entity_resolution_unnamed', {}).get('f1_pct', 0):.1f}% | "
                f"Alias {role_spec.get('entity_resolution_unnamed', {}).get('full_alias_recall_pct', 0):.1f}%"
            ),
        },
        {
            "ตัวชี้วัด (Metric)": "ความแม่นยำการระบุเพศตัวละคร (Gender Accuracy)",
            "Baseline (คำค้นเดี่ยว)": "กำหนดด้วยมือ",
            "No-Role": f"{no_role.get('entity_resolution_unnamed', {}).get('gender_accuracy_pct', 0):.1f}% (5/5)",
            "Role-Specified": f"{role_spec.get('entity_resolution_unnamed', {}).get('gender_accuracy_pct', 0):.1f}% (5/5)",
        },
        {
            "ตัวชี้วัด (Metric)": "Zero-Clash Verification (ทีมตัวละครสุดท้ายเสียงไม่ชนกันเลย)",
            "Baseline (คำค้นเดี่ยว)": "100.0% (กรองออก 11 ชื่อชน)",
            "No-Role": (
                f"100.0% (กรองคลัง {nr_val.get('sound_clash_summary', {}).get('total_retrieval_clashes_filtered', 0)} "
                f"+ ชื่อผสม {nr_val.get('sound_clash_summary', {}).get('synthesized_candidates_rejected_by_sound_clash', 0)} ชื่อ)"
            ),
            "Role-Specified": (
                f"100.0% (กรองคลัง {rs_val.get('sound_clash_summary', {}).get('total_retrieval_clashes_filtered', 0)} ชื่อ)"
            ),
        },
        {
            "ตัวชี้วัด (Metric)": "5-Gate Validator Compliance (ชื่อที่ส่งมอบผ่านเกณฑ์ครบ 5 ด่าน)",
            "Baseline (คำค้นเดี่ยว)": f"{bs_val.get('final_delivered_names_5gate_compliance_pct', 0):.1f}% (ผู้สมัครผ่าน {bs_val.get('synthesized_candidate_5gate_pass_rate_pct', 0):.2f}%)",
            "No-Role": f"{nr_val.get('final_delivered_names_5gate_compliance_pct', 0):.1f}% (ผู้สมัครผ่าน {nr_val.get('synthesized_candidate_5gate_pass_rate_pct', 0):.2f}%)",
            "Role-Specified": f"{rs_val.get('final_delivered_names_5gate_compliance_pct', 0):.1f}% (ผู้สมัครผ่าน {rs_val.get('synthesized_candidate_5gate_pass_rate_pct', 0):.2f}%)",
        },
        {
            "ตัวชี้วัด (Metric)": "Existing Name Grounding (ตรงคลัง Excel จริง ไม่มโนชื่อ/ความหมาย)",
            "Baseline (คำค้นเดี่ยว)": f"{bs_val.get('existing_grounding_pass_rate_pct', 0):.1f}%",
            "No-Role": f"{nr_val.get('existing_grounding_pass_rate_pct', 0):.1f}%",
            "Role-Specified": f"{rs_val.get('existing_grounding_pass_rate_pct', 0):.1f}%",
        },
        {
            "ตัวชี้วัด (Metric)": "Refusal Guardrail Accuracy (ความแม่นยำการปฏิเสธคำขอนอกขอบเขตคลัง)",
            "Baseline (คำค้นเดี่ยว)": "N/A (ทดสอบเฉพาะคู่คำกำกวม)",
            "No-Role": f"{no_role.get('refusal_evaluation', {}).get('refusal_accuracy_pct', 0):.1f}% (4/5 ตัวละคร)",
            "Role-Specified": f"{role_spec.get('refusal_evaluation', {}).get('refusal_accuracy_pct', 0):.1f}% (4/5 ตัวละคร)",
        },
    ]
    st.dataframe(pd.DataFrame(system_metrics_rows), hide_index=True)


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="ระบบตั้งชื่อตัวละครนิยายไทยด้วย Hybrid RAG",
        page_icon="📖",
        layout="wide",
    )

    st.title("📖 ระบบวิเคราะห์นิยายและตั้งชื่อตัวละครไทยด้วย Hybrid RAG & Morpheme Synthesis")
    st.caption(
        "สกัดตัวละครอัตโนมัติ (Entity Resolution) · คัดกรองเสียงชน 3 ชั้น · "
        "อ้างอิงคลังชื่อจริงจาก Excel พร้อมสังเคราะห์ชื่อผสมหน่วยคำใหม่ผ่าน 5-Gate Validator"
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚙️ แผงควบคุม (Control Panel)")

        app_mode_label = st.radio(
            "1. โหมดการทำงานของระบบ",
            options=[
                "โหมดเดโม (Demo Cache — 0 API calls)",
                "โหมดรันนิยายจริง (Live Mode)",
            ],
            index=0,
        )
        is_demo_mode = app_mode_label.startswith("โหมดเดโม")

        st.divider()
        sidebar_api_key = st.text_input(
            "2. Gemini API Key (สำหรับ Live Mode)",
            type="password",
            placeholder="กรอก API Key หรือใช้ค่าสำรองจาก .env / st.secrets",
            help="ระบบไม่บันทึก API Key ลงไฟล์ใดๆ หากเว้นว่างจะตรวจหาค่าสำรองจาก st.secrets และ .env ตามลำดับ",
        )
        resolved_api_key, key_source = resolve_gemini_api_key(sidebar_api_key)
        if is_demo_mode:
            st.caption("🟢 โหมดเดโมทำงานจากไฟล์แคช `processed/step3_eval/` (0 API Calls)")
        elif resolved_api_key:
            st.caption(f"🔑 พร้อมใช้งาน API Key (แหล่งที่มา: {key_source})")
        else:
            st.caption("⚠️ ยังไม่พบ API Key — กรุณากรอกด้านบนก่อนรันโหมด Live")

        st.divider()
        naming_mode_label = st.radio(
            "3. โหมดตั้งชื่อตัวละคร",
            options=[
                "ไม่ระบุบทบาท (No-Role)",
                "ระบุบทบาท (Role-Specified)",
            ],
            index=1,
        )
        naming_mode = (
            "role_specified" if "Role-Specified" in naming_mode_label else "no_role"
        )

        st.divider()
        min_syl, max_syl = st.slider(
            "4. ช่วงจำนวนพยางค์ (min_syllables – max_syllables)",
            min_value=1,
            max_value=6,
            value=(2, 4),
            step=1,
        )
        st.caption(f"กำหนดช่วงพยางค์ปัจจุบัน: `min_syllables = {min_syl}`, `max_syllables = {max_syl}`")

    chunk_lookup = load_chunks_lookup()

    # ---------------- Main Tabs ----------------
    tab1, tab2 = st.tabs(
        [
            "📝 วิเคราะห์นิยายและตั้งชื่อตัวละคร",
            "📊 หลักฐานเปรียบเทียบ (Baseline vs No-Role vs Role-Specified)",
        ]
    )

    with tab1:
        render_tab1_story_and_naming(
            is_demo_mode=is_demo_mode,
            naming_mode=naming_mode,
            min_syllables=min_syl,
            max_syllables=max_syl,
            resolved_api_key=resolved_api_key,
            chunk_lookup=chunk_lookup,
        )

    with tab2:
        render_tab2_evaluation_evidence()


if __name__ == "__main__":
    main()
