"""Grounded Name Recommender & Morpheme Synthesizer (Step 2.2).

Pipeline:
1. Retrieve Top-20 candidates via HybridNameRetriever (BM25 + Gemini Embedding + RRF)
   with Syllable Filter, 3-Layer Sound Clash Filter, and Tiered Gender Filter.
2. Refusal Guardrail (Zero LLM Call): if max_raw_cosine < 0.65 (is_low_confidence=True),
   immediately return a refusal response with llm_calls_used=0.
3. Single-Call Structured Generation: call gemini-3.5-flash ONCE per query via google-genai
   with Pydantic Structured JSON output to produce:
     - top_existing recommendations anchored to Top-20 chunks
     - 6 synthesized candidates grounded strictly in Top-20 morphemes
4. Anti-Hallucination & Linguistic Validation (src/name_validator.py):
   validates both existing recommendations and synthesized candidates, selecting up to
   top_synthesized passing names while transparently logging rejected candidates.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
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

from dotenv import load_dotenv
from google import genai
from pythainlp.util import normalize
from pydantic import BaseModel, Field

from src.linguistic_filter import estimate_name_profile
from src.llm_client import (
    PRIMARY_LLM_MODEL,
    GeminiLLMClient,
    is_daily_quota_error as _is_daily_quota_error,
    is_rate_limit_429 as _is_rate_limit_429,
    is_transient_503 as _is_transient_503,
    mark_embedding_api_call,
    sanitize_error_text,
    wait_before_api_call,
)
from src.name_validator import (
    _clean,
    validate_existing_recommendations,
    validate_synthesized_candidates,
)
from src.retriever import HybridNameRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLM_MODEL_NAME = PRIMARY_LLM_MODEL
SYNTHESIS_CANDIDATE_POOL = 6
RETRIEVAL_TOP_K = 20
RETRIEVAL_POOL_SIZE = 80


class ExistingRecommendationSchema(BaseModel):
    chunk_id: str = Field(description="Exact chunk_id from the Top-20 retrieved list")
    name: str = Field(description="Exact Thai name matching chunk_id")
    reason: str = Field(
        description="Concise Thai rationale grounded strictly in the chunk's meaning"
    )


class MorphemeBreakdownSchema(BaseModel):
    morpheme: str = Field(description="Morpheme/root extracted from source_name")
    meaning: str = Field(description="Meaning of this morpheme in Thai")
    source_id: str = Field(description="Exact chunk_id from the Top-20 retrieved list")
    source_name: str = Field(description="Exact name matching source_id")


class SynthesizedCandidateSchema(BaseModel):
    name: str = Field(description="Newly synthesized Thai name (pure Thai letters, no spaces)")
    pronunciation: str = Field(
        description="Hyphen-separated Thai pronunciation (e.g. 'กะ-มน-ภา')"
    )
    combined_meaning: str = Field(
        description="Thai meaning combining the meanings of the chosen morphemes"
    )
    gender_fit: str = Field(
        description="Target gender suitability: 'ชาย', 'หญิง', or 'ได้ทั้งชายและหญิง'"
    )
    morphological_rule: str = Field(
        description="Thai word formation rule used, e.g. 'ประสมคำไทย', 'สมาส', 'สนธิ', or 'สมาส-สนธิ'"
    )
    morpheme_breakdown: list[MorphemeBreakdownSchema] = Field(
        description="At least 2 morphemes grounded strictly in the Top-20 list"
    )
    rationale: str = Field(
        description="Concise Thai explanation of why this synthesized name fits the query"
    )


class SynthesizerLLMResponseSchema(BaseModel):
    existing_recommendations: list[ExistingRecommendationSchema]
    synthesized_candidates: list[SynthesizedCandidateSchema]


class NameSynthesizer:
    """Grounded Thai character name recommender and morpheme synthesizer."""

    def __init__(
        self,
        retriever: HybridNameRetriever | None = None,
        api_key: str | None = None,
        model_name: str = LLM_MODEL_NAME,
        llm_client: GeminiLLMClient | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.retriever = retriever if retriever is not None else HybridNameRetriever(api_key=api_key)
        self.model_name = model_name
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        self._llm_client: GeminiLLMClient = (
            llm_client
            if llm_client is not None
            else GeminiLLMClient(api_key=resolved_key, default_model=model_name)
        )
        self._client: genai.Client | None = self._llm_client.client
        self._last_model_used: str | None = None
        self._last_api_attempts: int = 0
        self._corpus_names: set[str] = {
            _clean(c["name"]) for c in self.retriever.chunks if _clean(c.get("name"))
        }

    def _build_prompt(
        self,
        *,
        query: str,
        target_gender: str | None,
        syllable_range: tuple[int, int],
        existing_character_names: list[str] | None,
        top_existing: int,
        retrieved_chunks: list[dict[str, Any]],
        enable_synthesis: bool,
        filter_mode: str = "phonetic",
        check_prefix: bool = True,
        check_suffix: bool = True,
    ) -> str:
        min_syl, max_syl = syllable_range
        gender_text = target_gender if target_gender else "ไม่จำกัดเพศ"

        chunks_payload = [
            {
                "id": c["chunk_id"],
                "name": c["name"],
                "pronunciation": c["pronunciation"],
                "syllable_count": c["syllable_count"],
                "meaning": c["meaning"],
                "gender": c["gender"],
                "gender_tier": c.get("gender_tier_label", ""),
            }
            for c in retrieved_chunks
        ]

        mode_norm = (filter_mode or "phonetic").strip().lower()
        if mode_norm not in ("phonetic", "orthographic", "none"):
            raise ValueError(
                f"Unsupported filter_mode '{filter_mode}'. Choose 'phonetic', 'orthographic', or 'none'."
            )

        avoid_block = "ไม่มีตัวละครเดิมในเรื่อง"
        if existing_character_names:
            avoid_lines = []
            for ex_name in existing_character_names:
                prof = estimate_name_profile(
                    ex_name, name_lookup=self.retriever.name_lookup
                )
                pos_rules: list[str] = [f"ห้ามใช้ชื่อซ้ำตรงตัวกับ '{prof['name']}'"]
                if mode_norm == "phonetic":
                    if prof["first_syllable"]:
                        pos_rules.append(f"ห้ามขึ้นต้นด้วยพยางค์ '{prof['first_syllable']}'")
                    if prof["last_syllable"]:
                        pos_rules.append(f"ห้ามลงท้ายด้วยพยางค์ '{prof['last_syllable']}'")
                    if prof["soundex"]:
                        pos_rules.append(f"soundex={prof['soundex']}")
                elif mode_norm == "orthographic":
                    if check_prefix and prof["first_syllable"]:
                        pos_rules.append(f"ห้ามขึ้นต้นด้วยพยางค์ '{prof['first_syllable']}'")
                    elif not check_prefix:
                        pos_rules.append(f"อนุญาตให้ตั้งชื่อขึ้นต้นคล้องจองกับ '{prof['name']}' ได้")
                    if check_suffix and prof["last_syllable"]:
                        pos_rules.append(f"ห้ามลงท้ายด้วยพยางค์ '{prof['last_syllable']}'")
                    elif not check_suffix:
                        pos_rules.append(f"อนุญาตให้ตั้งชื่อลงท้ายคล้องจองกับ '{prof['name']}' ได้")
                else:
                    pos_rules.append("อนุญาตให้มีเสียงหรือพยางค์ซ้ำได้ตามความเหมาะสมของบริบท")
                avoid_lines.append(
                    f"- {prof['name']} (คำอ่าน: {prof['pronunciation']}, {', '.join(pos_rules)})"
                )
            avoid_block = "\n".join(avoid_lines)

        if mode_norm == "phonetic":
            clash_instruction = (
                "ห้ามมีพยางค์แรก พยางค์สุดท้าย หรือเสียงพ้องตาม soundex ซ้ำกับตัวละครเดิมในเรื่อง"
            )
        elif mode_norm == "none":
            clash_instruction = (
                "ห้ามใช้ชื่อซ้ำตรงตัวกับตัวละครเดิมในเรื่อง "
                "(โหมดไม่กันเสียงชน: สามารถตั้งชื่อที่มีเสียงพ้อง พยางค์ต้น กลาง หรือท้ายซ้ำกับตัวละครเดิมได้ตามความเหมาะสมของบริบท)"
            )
        elif not check_prefix and check_suffix:
            clash_instruction = (
                "ห้ามใช้ชื่อซ้ำตรงตัว และห้ามลงท้ายซ้ำกับตัวละครเดิมในเรื่อง "
                "(อนุญาตให้ตั้งชื่อขึ้นต้นคล้องจองกับตัวละครเดิมในครอบครัวได้ แต่ห้ามลงท้ายซ้ำ)"
            )
        elif check_prefix and not check_suffix:
            clash_instruction = (
                "ห้ามใช้ชื่อซ้ำตรงตัว และห้ามขึ้นต้นซ้ำกับตัวละครเดิมในเรื่อง "
                "(อนุญาตให้ตั้งชื่อลงท้ายคล้องจองกับตัวละครเดิมได้ แต่ห้ามขึ้นต้นซ้ำ)"
            )
        elif check_prefix and check_suffix:
            clash_instruction = (
                "ห้ามใช้ชื่อซ้ำตรงตัว และห้ามขึ้นต้นหรือลงท้ายซ้ำกับตัวละครเดิมในเรื่อง"
            )
        else:
            clash_instruction = (
                "ห้ามใช้ชื่อซ้ำตรงตัวกับตัวละครเดิมในเรื่อง "
                "(อนุญาตให้ตั้งชื่อคล้องจองพยางค์ต้น/ท้ายร่วมกันได้)"
            )

        synthesis_instructions = (
            f"""2) **synthesized_candidates**: สร้างชื่อตัวละครใหม่จำนวน **{SYNTHESIS_CANDIDATE_POOL} ตัวเลือก** (สร้างเผื่อการคัดกรอง) โดยปฏิบัติตามกฎเหล่านี้อย่างเคร่งครัด:
   - **Ground-Truth Morphemes เท่านั้น:** หน่วยคำ (morpheme) ทุกตัวต้องดึงมาจากชื่อในรายการ Top-{len(retrieved_chunks)} ด้านล่างนี้เท่านั้น และระบุ `source_id` + `source_name` ให้ตรงเป๊ะ ห้ามมโนรหัส ID เองเด็ดขาด
   - **ต้องเป็นชื่อใหม่ (Novelty):** ห้ามซ้ำกับชื่อที่มีอยู่ในรายการ Top-{len(retrieved_chunks)} หรือชื่อที่มีใช้ทั่วไปอยู่แล้วในคลัง ให้เลือกหน่วยคำอย่างน้อย 2 หน่วยคำ (นิยมดึงจาก 2 ชื่อคนละ `source_id`) มาประสม/สมาส/สนธิกันอย่างไพเราะและมีความหมายลงตัว
   - **อักขรวิธีและจำนวนพยางค์:** ต้องเป็นตัวอักษรไทยล้วน ไม่มีช่องว่างหรือเครื่องหมาย และมีจำนวนพยางค์อยู่ในช่วง **{min_syl}–{max_syl} พยางค์** เท่านั้น โดยระบุคำอ่าน `pronunciation` คั่นด้วยขีด `-` ให้จำนวนพยางค์ตรงกับ `{min_syl}–{max_syl}` พยางค์จริง
   - **หลีกเลี่ยงเสียงชนและคำต้องห้าม:** {clash_instruction} และหลีกเลี่ยงคำ/เสียงที่ไม่เป็นมงคล
   - **ระบุรายละเอียดครบถ้วน:** `name`, `pronunciation`, `combined_meaning`, `gender_fit`, `morphological_rule` (เช่น ประสมคำไทย / สมาส / สนธิ), `morpheme_breakdown` (อย่างน้อย 2 หน่วยคำ พร้อม `morpheme`, `meaning`, `source_id`, `source_name`), และ `rationale`"""
            if enable_synthesis
            else "2) **synthesized_candidates**: ให้คืนค่าเป็นลิสต์ว่าง `[]` (ปิดโหมดสร้างชื่อใหม่)"
        )

        return f"""คุณคือผู้เชี่ยวชาญด้านภาษาไทย บาลี-สันสกฤต และการตั้งชื่อตัวละครนิยาย
จงทำงานจากข้อมูล Top-{len(retrieved_chunks)} ชื่อที่ระบบ RAG ดึงมาให้ด้านล่างนี้เท่านั้น ห้ามสร้างข้อมูลหรืออ้างอิงชื่อนอกเหนือจากรายการนี้เด็ดขาด

ข้อมูลคำขอของผู้ใช้:
- ความหมาย / บุคลิกที่ต้องการ: "{query}"
- เพศเป้าหมาย: {gender_text}
- ช่วงจำนวนพยางค์ที่อนุญาตสำหรับชื่อใหม่: {min_syl}–{max_syl} พยางค์
- ข้อจำกัดเสียงชนกับตัวละครเดิมในเรื่อง:
{avoid_block}

คลังชื่อ Top-{len(retrieved_chunks)} ที่ผ่านการคัดกรองเบื้องต้นแล้ว:
{json.dumps(chunks_payload, ensure_ascii=False, indent=2)}

คำสั่งงาน (ตอบเป็น JSON ตาม Schema ที่กำหนด):
1) **existing_recommendations**: คัดเลือกชื่อจริงที่ดีที่สุดจากรายการด้านบนจำนวน **{top_existing} ชื่อ** (ให้ความสำคัญกับชื่อที่ตรงเพศเป้าหมายหรือ Tier 1 ก่อน) พร้อมระบุ `chunk_id`, `name` ให้ตรงกับคลังจริงทุกตัวอักษร และเขียน `reason` ภาษาไทยกระชับโดยอ้างอิงเฉพาะความหมายที่มีอยู่จริงในรายการด้านบน ห้ามแต่งความหมายเพิ่ม
{synthesis_instructions}"""

    def _call_llm_structured(self, prompt: str) -> SynthesizerLLMResponseSchema:
        """Invoke Gemini via shared GeminiLLMClient (retry/backoff + model auto-fallback)."""
        if self._client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env to run synthesis."
            )

        call_result = self._llm_client.generate_structured(
            prompt=prompt,
            response_schema=SynthesizerLLMResponseSchema,
            temperature=0.3,
            preferred_model=self.model_name,
        )
        self._last_model_used = call_result.model_used
        self._last_api_attempts = call_result.api_attempts
        return call_result.parsed

    def recommend_and_synthesize(
        self,
        query: str,
        target_gender: str | None = None,
        syllable_range: tuple[int, int] = (2, 4),
        existing_character_names: list[str] | None = None,
        top_existing: int = 5,
        top_synthesized: int = 3,
        enable_synthesis: bool = True,
        filter_mode: str = "phonetic",
        check_prefix: bool = True,
        check_suffix: bool = True,
    ) -> dict[str, Any]:
        """Retrieve Top-20 chunks, enforce Refusal Guardrail, call Gemini once, and validate outputs."""
        min_syl, max_syl = int(syllable_range[0]), int(syllable_range[1])
        if min_syl > max_syl:
            raise ValueError(
                f"Invalid syllable_range {syllable_range}: min > max."
            )

        # Step 1: Hybrid RAG + Syllable Filter + 3-Layer Sound Clash + Tiered Gender Filter
        cache_before = len(self.retriever._query_embedding_cache)
        if normalize(query.strip()) not in self.retriever._query_embedding_cache:
            wait_before_api_call()

        retrieval = self.retriever.search(
            query,
            mode="hybrid",
            top_k=RETRIEVAL_TOP_K,
            target_gender=target_gender,
            existing_names=existing_character_names,
            min_syllables=min_syl,
            max_syllables=max_syl,
            candidate_pool_size=RETRIEVAL_POOL_SIZE,
            filter_mode=filter_mode,
            check_prefix=check_prefix,
            check_suffix=check_suffix,
        )
        new_embed_calls = len(self.retriever._query_embedding_cache) - cache_before
        if new_embed_calls > 0:
            mark_embedding_api_call(new_embed_calls)

        # Step 2: Refusal Guardrail (Zero LLM Call)
        if retrieval.is_low_confidence:
            return {
                "query": query,
                "target_gender": target_gender,
                "syllable_range": [min_syl, max_syl],
                "existing_character_names": list(existing_character_names or []),
                "max_raw_cosine": retrieval.max_raw_cosine_score,
                "min_cosine_threshold": retrieval.min_cosine_threshold,
                "is_low_confidence": True,
                "guardrail_message": retrieval.guardrail_message,
                "is_rag_fallback": False,
                "rag_fallback_reason": None,
                "llm_calls_used": 0,
                "model_used": None,
                "retrieved_top_k_count": 0,
                "retrieved_chunk_ids": [],
                "existing_recommendations": [],
                "rejected_existing_recommendations": [],
                "synthesized_names": [],
                "rejected_synthesized": [],
                "extra_valid_synthesized_count": 0,
                "sound_clash_rejected_log": retrieval.sound_clash_rejected_log,
                "syllable_rejected_log": retrieval.syllable_rejected_log,
            }

        retrieved_chunks = retrieval.results
        allowed_chunk_ids = [c["chunk_id"] for c in retrieved_chunks]
        allowed_chunks_by_id = {c["chunk_id"]: c for c in retrieved_chunks}

        # Step 3: Single-Call Structured Generation via GeminiLLMClient (with auto-fallback)
        prompt = self._build_prompt(
            query=query,
            target_gender=target_gender,
            syllable_range=(min_syl, max_syl),
            existing_character_names=existing_character_names,
            top_existing=top_existing,
            retrieved_chunks=retrieved_chunks,
            enable_synthesis=enable_synthesis,
            filter_mode=filter_mode,
            check_prefix=check_prefix,
            check_suffix=check_suffix,
        )
        try:
            llm_output = self._call_llm_structured(prompt)
        except Exception as exc:
            safe_err = sanitize_error_text(
                str(exc), getattr(getattr(self, "llm_client", None), "_api_key", None)
            )
            print(
                f"  [Synthesizer] All LLM models failed ({safe_err[:160]}); "
                "activating Graceful RAG Fallback.",
                flush=True,
            )
            fallback_existing = [
                {
                    "chunk_id": c.get("chunk_id"),
                    "name": c.get("name"),
                    "pronunciation": c.get("pronunciation"),
                    "syllable_count": c.get("syllable_count"),
                    "meaning": c.get("meaning"),
                    "gender": c.get("gender"),
                    "gender_tier_label": c.get("gender_tier_label", ""),
                    "reason": "คัดเลือกจากคลังข้อมูล RAG โดยตรง (ผ่านการกรองเสียงชนและช่วงพยางค์แล้ว)",
                }
                for c in retrieved_chunks[:top_existing]
            ]
            return {
                "query": query,
                "target_gender": target_gender,
                "syllable_range": [min_syl, max_syl],
                "existing_character_names": list(existing_character_names or []),
                "max_raw_cosine": retrieval.max_raw_cosine_score,
                "min_cosine_threshold": retrieval.min_cosine_threshold,
                "is_low_confidence": False,
                "guardrail_message": None,
                "is_rag_fallback": True,
                "rag_fallback_reason": safe_err,
                "llm_calls_used": 0,
                "model_used": None,
                "retrieved_top_k_count": len(retrieved_chunks),
                "retrieved_chunk_ids": allowed_chunk_ids,
                "existing_recommendations": fallback_existing,
                "rejected_existing_recommendations": [],
                "synthesized_names": [],
                "rejected_synthesized": [],
                "extra_valid_synthesized_count": 0,
                "sound_clash_rejected_log": retrieval.sound_clash_rejected_log,
                "syllable_rejected_log": retrieval.syllable_rejected_log,
            }

        llm_calls_used = 1
        actual_model_used = self._last_model_used or self.model_name

        # Step 4a: Validate existing recommendations against Top-20 ground truth
        raw_existing = [item.model_dump() for item in llm_output.existing_recommendations]
        existing_val = validate_existing_recommendations(
            raw_existing,
            allowed_chunks_by_id=allowed_chunks_by_id,
            allowed_chunk_ids=allowed_chunk_ids,
        )
        valid_existing = existing_val["valid_recommendations"][:top_existing]

        # Step 4b: Validate synthesized candidates against all 5 checks
        if enable_synthesis:
            raw_synth = [item.model_dump() for item in llm_output.synthesized_candidates]
            valid_synth_all, rejected_synth = validate_synthesized_candidates(
                raw_synth,
                allowed_chunk_ids=allowed_chunk_ids,
                allowed_chunks_by_id=allowed_chunks_by_id,
                existing_character_names=existing_character_names,
                syllable_range=(min_syl, max_syl),
                corpus_names=self._corpus_names,
                name_lookup=self.retriever.name_lookup,
                filter_mode=filter_mode,
                check_prefix=check_prefix,
                check_suffix=check_suffix,
            )
            selected_synth = valid_synth_all[:top_synthesized]
            extra_valid_count = max(0, len(valid_synth_all) - len(selected_synth))
        else:
            selected_synth = []
            rejected_synth = []
            extra_valid_count = 0

        return {
            "query": query,
            "target_gender": target_gender,
            "syllable_range": [min_syl, max_syl],
            "existing_character_names": list(existing_character_names or []),
            "max_raw_cosine": retrieval.max_raw_cosine_score,
            "min_cosine_threshold": retrieval.min_cosine_threshold,
            "is_low_confidence": False,
            "guardrail_message": None,
            "is_rag_fallback": False,
            "rag_fallback_reason": None,
            "llm_calls_used": llm_calls_used,
            "model_used": actual_model_used,
            "retrieved_top_k_count": len(retrieved_chunks),
            "retrieved_chunk_ids": allowed_chunk_ids,
            "existing_recommendations": valid_existing,
            "rejected_existing_recommendations": existing_val["rejected_recommendations"],
            "synthesized_names": selected_synth,
            "rejected_synthesized": rejected_synth,
            "extra_valid_synthesized_count": extra_valid_count,
            "sound_clash_rejected_log": retrieval.sound_clash_rejected_log,
            "syllable_rejected_log": retrieval.syllable_rejected_log,
        }


_DEFAULT_SYNTHESIZER: NameSynthesizer | None = None


def recommend_and_synthesize(
    query: str,
    target_gender: str | None = None,
    syllable_range: tuple[int, int] = (2, 4),
    existing_character_names: list[str] | None = None,
    top_existing: int = 5,
    top_synthesized: int = 3,
    enable_synthesis: bool = True,
    *,
    synthesizer: NameSynthesizer | None = None,
    filter_mode: str = "phonetic",
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> dict[str, Any]:
    """Module-level entrypoint matching Step 2.2 specification, reusing a cached NameSynthesizer."""
    global _DEFAULT_SYNTHESIZER
    if synthesizer is not None:
        return synthesizer.recommend_and_synthesize(
            query=query,
            target_gender=target_gender,
            syllable_range=syllable_range,
            existing_character_names=existing_character_names,
            top_existing=top_existing,
            top_synthesized=top_synthesized,
            enable_synthesis=enable_synthesis,
            filter_mode=filter_mode,
            check_prefix=check_prefix,
            check_suffix=check_suffix,
        )
    if _DEFAULT_SYNTHESIZER is None:
        _DEFAULT_SYNTHESIZER = NameSynthesizer()
    return _DEFAULT_SYNTHESIZER.recommend_and_synthesize(
        query=query,
        target_gender=target_gender,
        syllable_range=syllable_range,
        existing_character_names=existing_character_names,
        top_existing=top_existing,
        top_synthesized=top_synthesized,
        enable_synthesis=enable_synthesis,
        filter_mode=filter_mode,
        check_prefix=check_prefix,
        check_suffix=check_suffix,
    )
