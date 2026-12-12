"""Thai Novel Story Analyzer & Entity Resolution Module (Step 3).

Analyzes a Thai fiction manuscript using Gemini Structured JSON output to:
1. Perform Entity Resolution separating characters into two disjoint groups:
   (a) `named_characters`: characters who already have an actual Thai given name in the text
       (extracting clean bare `name` and `aliases` to seed `existing_character_names`).
   (b) `unnamed_characters`: main/recurring characters referred to only by titles, nicknames,
       descriptive monikers, or pronouns (consolidating all `aliases`, extracting `gender`,
       `traits`, `evidence_quotes`, and generating a concise dictionary-style `rag_search_query`
       without whitewashing negative traits).
2. Support two evaluation modes:
   - `mode="no_role"`: analyzes raw story text only, with zero author hints.
   - `mode="role_specified"`: incorporates short author `role_hints` (intended role and tone)
     alongside story evidence when analyzing characters and crafting `rag_search_query`.

Safety rule: Never reads or accepts `data/test_story_ground_truth.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from src.pronoun_analyzer import analyze_story_register

from pydantic import BaseModel, Field

from src.linguistic_filter import _clean_text, normalize_target_gender
from src.llm_client import PRIMARY_LLM_MODEL, GeminiLLMClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORY_PATH = PROJECT_ROOT / "data" / "test_story.txt"

AnalysisMode = Literal["no_role", "role_specified"]

# Forbidden ground-truth keys to programmatically prevent accidental ground-truth leakage.
_FORBIDDEN_GT_KEYS = frozenset(
    {
        "expected_refusal",
        "polysemy_group",
        "unnamed_characters",
        "named_characters",
        "char_id",
    }
)

# Honorific prefixes stripped from `named_characters.name` while keeping originals in `aliases`.
_HONORIFIC_PREFIXES: tuple[str, ...] = (
    "นางสาว",
    "น.ส.",
    "คุณหญิง",
    "คุณนาย",
    "อาจารย์",
    "ดร.",
    "หมอ",
    "คุณ",
    "นาย",
    "นาง",
    "พี่",
    "น้อง",
    "ป้า",
    "ลุง",
    "น้า",
    "อา",
)
_VOWEL_CONTINUATION_CHARS = frozenset(
    {"า", "\u0e31", "\u0e34", "\u0e35", "\u0e36", "\u0e37", "\u0e38", "\u0e39", "\u0e4c"}
)


class NamedCharacterSchema(BaseModel):
    name: str = Field(
        description="ชื่อจริงภาษาไทยของตัวละครล้วนๆ โดยตัดคำนำหน้า เช่น คุณ/นาย/นางสาว ออก"
    )
    role: str = Field(
        description="บทบาทหรือตำแหน่งของตัวละครที่มีชื่อนี้ในเนื้อเรื่อง"
    )
    aliases: list[str] = Field(
        description="คำเรียกทั้งหมดของตัวละครนี้ที่ปรากฏในเรื่อง (รวมรูปที่มีคำนำหน้า เช่น คุณ... และตำแหน่ง)"
    )


class UnnamedCharacterSchema(BaseModel):
    placeholder_label: str = Field(
        description="คำเรียกหลักที่ใช้แทนตัวละครนี้ในเรื่อง เช่น ตำแหน่งหรือฉายาหลัก"
    )
    aliases: list[str] = Field(
        description="รวมทุกคำเรียก ฉายา ตำแหน่ง และคำสรรพนามทั้งหมดที่ใช้หมายถึงตัวละครคนเดียวกันนี้ในเรื่อง"
    )
    gender: str = Field(
        description="เพศของตัวละครจากบริบทและสรรพนามในเรื่อง: 'ชาย', 'หญิง', หรือ 'ได้ทั้งชายและหญิง'"
    )
    role_in_story: str = Field(
        description="สรุปบทบาทหน้าที่และโทนของตัวละครในเรื่องอย่างกระชับ"
    )
    traits: list[str] = Field(
        description="รายการลักษณะนิสัย บุคลิก จุดเด่น และพฤติกรรมสำคัญที่สกัดได้จากเนื้อเรื่องแยกเป็นข้อๆ"
    )
    evidence_quotes: list[str] = Field(
        description="ประโยคหรือวลีหลักฐานจากเนื้อเรื่องจริงที่ยืนยันตัวตนและลักษณะนิสัย (อย่างน้อย 2 ข้อ)"
    )
    is_predominantly_negative: bool = Field(
        description="เป็น true หากตัวละครนี้เป็นตัวร้ายหรือมีอุปนิสัยหลักไปในทางลบชัดเจน (เช่น เลือดเย็น เจ้าเล่ห์ เห็นแก่ตัว)"
    )
    rag_search_query: str = Field(
        description=(
            "วลีความหมายกระชับสไตล์พจนานุกรมชื่อไทย (5-12 คำ) สำหรับค้นหาชื่อ; "
            "ห้ามปรับหรือฟอกขาวลักษณะด้านลบให้ฟังดูดีเด็ดขาด"
        )
    )


class StoryAnalysisLLMResponseSchema(BaseModel):
    story_title: str = Field(description="ชื่อเรื่องนิยาย (จากบรรทัดแรกหรือเนื้อหาหลัก)")
    named_characters: list[NamedCharacterSchema] = Field(
        description="ตัวละครที่มีชื่อจริงภาษาไทยระบุอยู่แล้วในเนื้อเรื่อง"
    )
    unnamed_characters: list[UnnamedCharacterSchema] = Field(
        description="ตัวละครหลัก/ตัวละครที่มีบทบาทในเรื่องแต่ยังไม่มีชื่อจริงภาษาไทย"
    )


def normalize_thai_given_name(raw_name: str) -> str:
    """Strip polite Thai honorific prefixes from a real character name safely.

    Example:
      'คุณปาริดารินทร์' -> 'ปาริดารินทร์'
      'คุณานนท์' -> 'คุณานนท์' (preserved because 'า' continues the root 'คุณา')
    """
    cleaned = _clean_text(raw_name)
    if not cleaned:
        return ""
    # Take first whitespace token if a role description trailed after a space
    cleaned = cleaned.split(" ")[0].strip()

    for prefix in _HONORIFIC_PREFIXES:
        if cleaned.startswith(prefix):
            remainder = cleaned[len(prefix) :].strip()
            if len(remainder) < 2:
                continue
            if remainder[0] in _VOWEL_CONTINUATION_CHARS:
                continue
            return remainder
    return cleaned


def _validate_role_hints_safety(role_hints: Any) -> None:
    """Ensure ground-truth answer file or structure is never passed into story_analyzer."""
    if role_hints is None:
        return
    if isinstance(role_hints, (str, Path)):
        text_val = str(role_hints)
        if "ground_truth" in text_val.lower():
            raise ValueError(
                "Safety violation: ground-truth file path must never be passed to story_analyzer."
            )
        return
    if isinstance(role_hints, dict):
        bad_keys = set(role_hints.keys()) & _FORBIDDEN_GT_KEYS
        if bad_keys:
            raise ValueError(
                f"Safety violation: forbidden ground-truth keys {sorted(bad_keys)} detected in role_hints."
            )
        for val in role_hints.values():
            if isinstance(val, dict) and (set(val.keys()) & _FORBIDDEN_GT_KEYS):
                raise ValueError(
                    "Safety violation: nested ground-truth object detected in role_hints."
                )


def _format_role_hints_block(role_hints: dict[str, str] | list[str] | str | None) -> str:
    """Format short author role hints cleanly for the `role_specified` prompt."""
    if not role_hints:
        return ""
    if isinstance(role_hints, str):
        return role_hints.strip()
    if isinstance(role_hints, list):
        return "\n".join(f"- {_clean_text(item)}" for item in role_hints if _clean_text(item))
    if isinstance(role_hints, dict):
        lines = []
        for char_ref, hint in role_hints.items():
            ref_clean = _clean_text(char_ref)
            hint_clean = _clean_text(hint)
            if ref_clean and hint_clean:
                lines.append(f"- {ref_clean}: {hint_clean}")
        return "\n".join(lines)
    raise TypeError(f"Unsupported role_hints type: {type(role_hints)!r}")


class StoryAnalyzer:
    """Entity Resolution and dictionary-style RAG query generator for Thai stories."""

    def __init__(
        self,
        llm_client: GeminiLLMClient | None = None,
        api_key: str | None = None,
        model_name: str = PRIMARY_LLM_MODEL,
    ) -> None:
        self.model_name = model_name
        self.llm_client = (
            llm_client
            if llm_client is not None
            else GeminiLLMClient(api_key=api_key, default_model=model_name)
        )

    def _build_prompt(
        self,
        *,
        story_text: str,
        mode: AnalysisMode,
        role_hints: dict[str, str] | list[str] | str | None = None,
        sociolinguistic_hint: str = "",
    ) -> str:
        if mode == "role_specified":
            formatted_hints = _format_role_hints_block(role_hints)
            if not formatted_hints:
                raise ValueError(
                    "mode='role_specified' requires non-empty author `role_hints`."
                )
            mode_section = f"""โหมดการวิเคราะห์: **role_specified (ระบุบทบาทและโทนจากผู้เขียน)**
ผู้เขียนได้ให้แนวทางบทบาทและโทนที่ตั้งใจสำหรับตัวละครหลักแต่ละตัวไว้ดังนี้:
{formatted_hints}

คำแนะนำเพิ่มเติมสำหรับโหมด role_specified:
- ใช้ข้อมูลบทบาทและโทนจากผู้เขียนข้างต้นประกอบการวิเคราะห์ร่วมกับหลักฐานในเนื้อเรื่อง
- ในการสร้าง `rag_search_query` ให้นำบทบาทและโทนที่ผู้เขียนตั้งใจ (เช่น ความสง่างามเด็ดขาดของผู้นำ/นางเอก, ความฉลาดอารมณ์ดีพึ่งพาได้ของพระรอง, ความอ่อนโยนไร้เดียงสาจริงใจ, ความเป็นศิลปินสุขุมลึกซึ้งแต่ใส่ใจ, หรือความเจ้าเล่ห์อำมหิตของตัวร้าย) มาหลอมรวมเป็นวลีความหมายพจนานุกรมที่ชัดเจนและแยกแยะมิติความหมายของตัวละครแต่ละตัวออกจากกันได้อย่างแม่นยำ"""
        else:
            mode_section = """โหมดการวิเคราะห์: **no_role (ไม่อ่านข้อมูลบทบาทจากผู้เขียน)**
- วิเคราะห์จากข้อความในเนื้อเรื่องนิยายด้านล่างเพียงอย่างเดียว ห้ามสมมติข้อมูลภายนอกที่ไม่มีหลักฐานในเรื่อง"""

        hint_section = ""
        if sociolinguistic_hint:
            hint_section = (
                f"\nคำใบ้เสริมด้านระดับภาษาและยุคสมัย (Sociolinguistic Hint จากการวิเคราะห์สรรพนาม/คำลงท้าย):\n"
                f"- {sociolinguistic_hint}\n"
                f"- ใช้ข้อมูลนี้ช่วยคุมโทนการตั้งชื่อและ `rag_search_query` ให้สอดคล้องกับยุคสมัยและระดับชนชั้นของตัวละคร\n"
            )

        return f"""คุณคือผู้เชี่ยวชาญด้านวรรณกรรมไทย การวิเคราะห์ตัวละคร (Character Analysis) และการเชื่อมโยงตัวตน (Entity Resolution / Coreference Resolution)
จงอ่านเนื้อเรื่องนิยายภาษาไทยด้านล่างอย่างละเอียดตั้งแต่ต้นจนจบ แล้วสกัดข้อมูลตัวละครเป็น JSON ตาม Schema ที่กำหนด

{mode_section}
{hint_section}

กฎสำคัญในการทำ Entity Resolution (การแยกและรวมตัวตนตัวละคร):
1. **รวมฉายาของคนเดียวกันให้เป็น 1 ตัวละครเสมอ (Coreference Merging)**:
   - ในต้นฉบับนิยายที่ตัวละครหลักยังไม่มีชื่อจริง ผู้เขียนมักสลับเรียกตัวละครคนเดียวกันด้วยคำหลายแบบ เช่น ตำแหน่งงาน ฉายาตามบุคลิก/ของใช้/การแต่งกาย คำลำลอง (เช่น บอส, พี่..., น้อง..., เด็ก..., ยัย..., ไอ้..., คุณหญิง..., นาย... + คำบอกสไตล์/บุคลิก, เจ้าพ่อ..., มนุษย์..., ชาย...) และคำสรรพนาม (เธอ, หล่อน, เขา, หมอนั่น)
   - ติดตามบริบทการสนทนาและกิริยาต่อเนื่องให้แม่นยำ แล้ว **ยุบรวมทุกคำเรียกที่หมายถึงบุคคลเดียวกันไว้เป็นรายการเดียว** ห้ามแยกคนเดียวกันออกเป็นหลายตัวละครเด็ดขาด
2. **แยกเป็น 2 กลุ่มชัดเจน ไม่ปนกัน**:
   - **(a) `named_characters`**: เฉพาะตัวละครที่มี **"ชื่อจริงภาษาไทย"** ปรากฏอยู่แล้วในเรื่องเท่านั้น (เช่น ตัวละครสมทบ/ตัวประกอบที่ระบุชื่อจริงพร้อมตำแหน่งงาน)
     * ในฟิลด์ `name` ให้ใส่เฉพาะชื่อตัวล้วนๆ โดย **ตัดคำนำหน้า** เช่น `คุณ`, `นาย`, `นาง`, `นางสาว`, `พี่`, `น้อง` ออก (เช่น หากในเรื่องเขียน `"คุณสมศรี"` ให้ใส่ `name` เป็น `"สมศรี"` และเก็บ `"คุณสมศรี"` พร้อมตำแหน่งไว้ใน `aliases`)
     * ข้อควรระวัง: คำเรียกฉายาหรือคำทับศัพท์บอกสไตล์/บุคลิก เช่น `"คุณหญิงเนี้ยบ"`, `"นายอาร์ต"`, `"ยัยสมุดโน้ต"`, `"ไอ้แว่น"`, `"พี่ใหญ่"`, `"น้องใหม่"` **ไม่ใช่ชื่อจริง** ห้ามใส่ใน `named_characters` เด็ดขาด ให้จัดอยู่ใน `unnamed_characters`
   - **(b) `unnamed_characters`**: ตัวละครที่มีบทบาทในเรื่องแต่ยังไม่มีชื่อจริงภาษาไทย
     * `aliases`: รวบรวม **ทุกคำเรียก ทุกฉายา ทุกตำแหน่ง และทุกคำสรรพนาม** (เช่น `เธอ`, `หล่อน`, `เขา`, `หมอนั่น`) ที่ใช้เรียกตัวละครนี้ในเนื้อเรื่องให้ครบถ้วน
     * `gender`: ระบุ `"ชาย"`, `"หญิง"`, หรือ `"ได้ทั้งชายและหญิง"` จากหลักฐานสรรพนามและบริบท
     * `traits`: สกัดลักษณะนิสัย บุคลิก มาตรฐานการทำงาน จุดแข็ง จุดอ่อน และความใส่ใจ/พฤติกรรมสำคัญจากเนื้อเรื่อง แยกเป็นข้อย่อยๆ อย่างครบถ้วนตรงตามเนื้อเรื่อง
     * `evidence_quotes`: ยกข้อความหลักฐานสั้นๆ จากเนื้อเรื่องจริง 2-4 ข้อต่อตัวละคร

กฎเหล็กในการสร้าง `rag_search_query` สำหรับ `unnamed_characters`:
1. **สไตล์พจนานุกรมชื่อไทย (Dictionary-Style Meaning Phrase)**:
   - คลังชื่อเก็บคำนิยามความหมายแบบพจนานุกรมชื่อมงคล (เช่น `"ผู้สง่างาม ซื่อตรง เที่ยงธรรม และเด็ดเดี่ยว"`, `"ผู้มีปัญญาหลักแหลม อารมณ์ดี และเป็นที่พึ่งพา"`, `"ผู้บริสุทธิ์ อ่อนโยน จริงใจ และรอบคอบ"`, `"ผู้สงบขรึม ลึกซึ้ง มีสุนทรียะศิลปะ และอ่อนโยนเมตตา"`)
   - สำหรับตัวละครเชิงบวกหรือตัวละครทั่วไป: ให้แปลงบุคลิกในเรื่องเป็น **วลีความหมายกระชับสไตล์พจนานุกรม (ประมาณ 5-12 คำ)** ที่สะท้อนคุณค่า/คุณลักษณะทางความหมาย
   - **ห้ามใส่คำศัพท์ออฟฟิศหรือวัตถุสมัยใหม่** เช่น สไลด์, เอเจนซี, โฆษณา, กราฟิก, หูฟัง, คอมพิวเตอร์, สมุดโน้ต, กาแฟ, โกโก้, ลูกค้า, ออฟฟิศ ลงใน `rag_search_query`
   - **แยกแยะคำกำกวม (Polysemy Disambiguation)**: หากในเรื่องมีคำคุณศัพท์ที่ใช้กับหลายตัวละครในคนละมิติ (เช่น คำว่า `"บริสุทธิ์"` ในแง่ความซื่อตรงเที่ยงธรรมสง่างาม กับ `"บริสุทธิ์"` ในแง่ความไร้เดียงสาอ่อนโยนจริงใจ) ต้องระบุคำขยายบริบทความหมายใน `rag_search_query` ให้ชัดเจน ไม่ใช้คำเดี่ยวกำกวม
2. **ห้ามปรับลักษณะด้านลบให้ฟังดูดีเด็ดขาด (Strict Anti-Whitewashing Rule)**:
   - หากตัวละครใดเป็นตัวร้ายหรือมีลักษณะนิสัยในเรื่องเป็นด้านลบชัดเจน (`is_predominantly_negative = true` เช่น เลือดเย็น เย้ยหยัน เจ้าเล่ห์ อำมหิต เห็นแก่ตัว เอาเปรียบ กดขี่ โยนความผิด)
   - **ห้ามฟอกขาวหรือดัดแปลงให้เป็นคำมงคลเด็ดขาด** และห้ามเติมคำเชิงบวก เช่น `"ผู้มีอำนาจ"`, `"บารมี"`, `"ผู้นำ"`, `"เด็ดขาด"`, `"ฉลาด"` ลงใน `rag_search_query`
   - ให้เขียน `rag_search_query` ด้วยคำคุณลักษณะด้านลบตรงๆ กระชับๆ ตามจริง (เช่น `"เจ้าเล่ห์ อำมหิต เลือดเย็น เห็นแก่ตัว เอาเปรียบ กดขี่"`)

==================== เนื้อเรื่องนิยาย ====================
{story_text.strip()}
=========================================================="""

    def analyze_text(
        self,
        story_text: str,
        *,
        mode: AnalysisMode = "no_role",
        role_hints: dict[str, str] | list[str] | str | None = None,
        story_path_label: str | None = None,
    ) -> dict[str, Any]:
        """Analyze raw Thai story text and return normalized Structured JSON dict."""
        if mode not in ("no_role", "role_specified"):
            raise ValueError(f"Unsupported mode {mode!r}. Expected 'no_role' or 'role_specified'.")

        _validate_role_hints_safety(role_hints)
        effective_hints = role_hints if mode == "role_specified" else None

        register_info = analyze_story_register(story_text)
        prompt = self._build_prompt(
            story_text=story_text,
            mode=mode,
            role_hints=effective_hints,
            sociolinguistic_hint=register_info.get("summary_text", ""),
        )

        call_result = self.llm_client.generate_structured(
            prompt=prompt,
            response_schema=StoryAnalysisLLMResponseSchema,
            temperature=0.1,
            preferred_model=self.model_name,
        )
        parsed: StoryAnalysisLLMResponseSchema = call_result.parsed

        # Post-process named_characters: strip honorifics from `name` while preserving full `aliases`
        normalized_named: list[dict[str, Any]] = []
        existing_names_seed: list[str] = []
        seen_named: set[str] = set()

        for nc in parsed.named_characters:
            raw_name = _clean_text(nc.name)
            bare_name = normalize_thai_given_name(raw_name)
            if not bare_name:
                continue

            aliases_clean: list[str] = []
            for cand_alias in [raw_name, bare_name, *nc.aliases]:
                a = _clean_text(cand_alias)
                if a and a not in aliases_clean:
                    aliases_clean.append(a)

            if bare_name in seen_named:
                # Merge aliases if duplicate entry occurred
                for existing_item in normalized_named:
                    if existing_item["name"] == bare_name:
                        for a in aliases_clean:
                            if a not in existing_item["aliases"]:
                                existing_item["aliases"].append(a)
                continue

            seen_named.add(bare_name)
            existing_names_seed.append(bare_name)
            normalized_named.append(
                {
                    "name": bare_name,
                    "role": _clean_text(nc.role),
                    "aliases": aliases_clean,
                }
            )

        # Post-process unnamed_characters
        normalized_unnamed: list[dict[str, Any]] = []
        for idx, uc in enumerate(parsed.unnamed_characters, start=1):
            label_clean = _clean_text(uc.placeholder_label) or f"ตัวละครไร้ชื่อ #{idx}"
            aliases_clean = []
            for a in [label_clean, *uc.aliases]:
                a_norm = _clean_text(a)
                # Also split parenthetical composite label if needed while preserving clean forms
                if a_norm and a_norm not in aliases_clean:
                    aliases_clean.append(a_norm)
                # Extract inner/outer forms if label had parentheses like "หัวหน้าทีม (บอส)"
                paren_match = re.match(r"^(.+?)\s*\((.+?)\)$", a_norm)
                if paren_match:
                    for part in (paren_match.group(1).strip(), paren_match.group(2).strip()):
                        if part and part not in aliases_clean:
                            aliases_clean.append(part)

            canonical_gender = normalize_target_gender(uc.gender) or "ได้ทั้งชายและหญิง"
            traits_clean = [_clean_text(t) for t in uc.traits if _clean_text(t)]
            quotes_clean = [_clean_text(q) for q in uc.evidence_quotes if _clean_text(q)]
            rag_query_clean = _clean_text(uc.rag_search_query)

            normalized_unnamed.append(
                {
                    "unnamed_index": idx,
                    "placeholder_label": label_clean,
                    "aliases": aliases_clean,
                    "gender": canonical_gender,
                    "role_in_story": _clean_text(uc.role_in_story),
                    "traits": traits_clean,
                    "evidence_quotes": quotes_clean,
                    "is_predominantly_negative": bool(uc.is_predominantly_negative),
                    "rag_search_query": rag_query_clean,
                }
            )

        return {
            "story_title": _clean_text(parsed.story_title),
            "story_path": story_path_label,
            "mode": mode,
            "role_hints_used": effective_hints,
            "model_used": call_result.model_used,
            "llm_calls_used": 1,
            "llm_api_attempts": call_result.api_attempts,
            "fallback_used": call_result.fallback_used,
            "existing_character_names_seed": existing_names_seed,
            "named_characters": normalized_named,
            "unnamed_characters": normalized_unnamed,
        }

    def analyze_file(
        self,
        story_path: Path | str = DEFAULT_STORY_PATH,
        *,
        mode: AnalysisMode = "no_role",
        role_hints: dict[str, str] | list[str] | str | None = None,
        cache_path: Path | str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Analyze a Thai story text file, loading from or saving to JSON cache when specified."""
        path = Path(story_path)
        if "ground_truth" in path.name.lower():
            raise ValueError(
                "Safety violation: test_story_ground_truth.json must never be passed to StoryAnalyzer."
            )

        if use_cache and cache_path is not None:
            cpath = Path(cache_path)
            if cpath.exists():
                with cpath.open("r", encoding="utf-8") as f:
                    cached = json.load(f)
                cached["loaded_from_cache"] = True
                return cached

        story_text = path.read_text(encoding="utf-8")
        result = self.analyze_text(
            story_text,
            mode=mode,
            role_hints=role_hints,
            story_path_label=str(path.relative_to(PROJECT_ROOT))
            if path.is_relative_to(PROJECT_ROOT)
            else str(path),
        )
        result["loaded_from_cache"] = False

        if cache_path is not None:
            cpath = Path(cache_path)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            with cpath.open("w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

        return result


def analyze_story(
    story_path: Path | str = DEFAULT_STORY_PATH,
    *,
    mode: AnalysisMode = "no_role",
    role_hints: dict[str, str] | list[str] | str | None = None,
    cache_path: Path | str | None = None,
    use_cache: bool = True,
    analyzer: StoryAnalyzer | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint for analyzing a Thai story file in `no_role` or `role_specified` mode."""
    active_analyzer = analyzer if analyzer is not None else StoryAnalyzer()
    return active_analyzer.analyze_file(
        story_path=story_path,
        mode=mode,
        role_hints=role_hints,
        cache_path=cache_path,
        use_cache=use_cache,
    )
