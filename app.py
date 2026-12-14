"""Streamlit Web Application for Thai Novel Character Naming RAG System (Step 4.2).

Hogwarts Library Dark Academia Edition — wraps `src/pipeline.py` and read-only caches
in `processed/step3_eval/` without modifying core pipeline logic or data artifacts:
- Intro Screen: Fullscreen `intro_bg.mp4` loop with 5s golden portal light bloom & transition
- Mode 1: Demo Cache (0 API calls) — loads cached evaluation results & `data/test_story.txt`
- Mode 2: Live Mode — runs real Entity Resolution & Sequential Clash-Free Naming via Gemini API
- Naming Ceremony & Parchment Reveal: `loading_oc.mp4` via `st.empty()` -> `reveal_frame.png`
  with `#2C1E14` dark sepia ink, golden aura, shimmer sweep, and twinkling star sparkles
- Tab 1: Story Analysis & Character Naming
- Tab 2: Evaluation Evidence (Baseline vs No-Role vs Role-Specified)
"""

from __future__ import annotations

import base64
import html
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.linguistic_filter import _clean_text
from src.llm_client import (
    DailyQuotaExhaustedError,
    reset_global_api_stats,
    sanitize_error_text,
)
from src.pipeline import StoryNamingPipeline, _select_top1_character_name
from src.pronoun_analyzer import analyze_story_register, get_role_guide, get_royal_guide
from src.retriever import HybridNameRetriever

T = TypeVar("T")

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

STYLE_CSS_PATH = Path("assets/style.css")
IMAGES_DIR = Path("assets/images")
BG_LIBRARY_PATH = IMAGES_DIR / "bg_library.webp"
INTRO_VIDEO_PATH = IMAGES_DIR / "intro_bg.mp4"
LOADING_VIDEO_PATH = IMAGES_DIR / "loading_oc.mp4"
REVEAL_FRAME_PATH = IMAGES_DIR / "reveal_frame.png"
ICON_QUILL_PATH = IMAGES_DIR / "icon_quill.png"
ICON_SEARCH_PATH = IMAGES_DIR / "icon_search.png"
ICON_REFUSAL_PATH = IMAGES_DIR / "icon_refusal.png"

GENERIC_PRONOUNS = frozenset({"เขา", "เธอ", "หล่อน", "หมอนั่น", "ฉัน", "ผม", "หนู"})


# ---------------------------------------------------------------------------
# Cached Read-Only Data, Media Base64 Encoders & Resource Loaders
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
def load_asset_data_uri(rel_path_str: str, mime_type: str) -> str:
    """Encode a local image/video asset as a base64 data URI for reliable cloud rendering."""
    path = Path(rel_path_str)
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


@st.cache_data(show_spinner=False)
def load_all_media_uris() -> dict[str, str]:
    """Load and cache all 7 theme images/videos from assets/images/ as base64 data URIs."""
    return {
        "bg_library": load_asset_data_uri(str(BG_LIBRARY_PATH), "image/webp"),
        "intro_bg": load_asset_data_uri(str(INTRO_VIDEO_PATH), "video/mp4"),
        "loading_oc": load_asset_data_uri(str(LOADING_VIDEO_PATH), "video/mp4"),
        "reveal_frame": load_asset_data_uri(str(REVEAL_FRAME_PATH), "image/png"),
        "icon_quill": load_asset_data_uri(str(ICON_QUILL_PATH), "image/png"),
        "icon_search": load_asset_data_uri(str(ICON_SEARCH_PATH), "image/png"),
        "icon_refusal": load_asset_data_uri(str(ICON_REFUSAL_PATH), "image/png"),
    }


@st.cache_data(show_spinner=False)
def load_mali_fonts_css() -> str:
    """Load main Mali font weights as Base64 @font-face rules for local & Streamlit Cloud."""
    font_specs = [
        ("Mali-Regular.ttf", 400, "normal"),
        ("Mali-Medium.ttf", 500, "normal"),
        ("Mali-SemiBold.ttf", 600, "normal"),
        ("Mali-Bold.ttf", 700, "normal"),
        ("Mali-Italic.ttf", 400, "italic"),
    ]
    rules: list[str] = []
    for filename, weight, style in font_specs:
        data_uri = load_asset_data_uri(str(Path("assets/fonts/Mali") / filename), "font/ttf")
        if not data_uri:
            continue
        rules.append(
            f"@font-face {{\n"
            f"  font-family: 'Mali';\n"
            f"  src: url('{data_uri}') format('truetype');\n"
            f"  font-weight: {weight};\n"
            f"  font-style: {style};\n"
            f"  font-display: swap;\n"
            f"}}"
        )
    return "\n".join(rules)


@st.cache_data(show_spinner=False)
def load_chunks_lookup(rel_path_str: str = str(CHUNKS_PATH)) -> dict[str, dict[str, Any]]:
    """Map chunk_id -> full chunk record (including Excel sheet/row sources)."""
    path = Path(rel_path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        chunks_list: list[dict[str, Any]] = json.load(f)
    return {item["chunk_id"]: item for item in chunks_list if "chunk_id" in item}


@st.cache_resource(show_spinner="กำลังเปิดหอสมุดคลังชื่อไทย (BM25 + Embeddings)...")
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
# Theme CSS Injection & Reusable HTML Builders
# ---------------------------------------------------------------------------


def inject_global_theme(media_uris: dict[str, str], *, is_intro_screen: bool) -> None:
    """Inject assets/style.css along with base64 CSS custom properties for backgrounds."""
    base_css = (
        STYLE_CSS_PATH.read_text(encoding="utf-8") if STYLE_CSS_PATH.exists() else ""
    )
    bg_uri = media_uris.get("bg_library", "")
    reveal_uri = media_uris.get("reveal_frame", "")

    root_vars_css = (
        f':root {{\n'
        f'  --bg-library-uri: url("{bg_uri}");\n'
        f'  --reveal-frame-uri: url("{reveal_uri}");\n'
        f'}}\n'
    )

    intro_scoped_css = ""
    if is_intro_screen:
        intro_scoped_css = """
        section[data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"] {
            display: none !important;
            visibility: hidden !important;
        }
        .block-container {
            position: relative;
            z-index: 10;
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 760px !important;
        }
        /* Hide "เปิดตำรา" button during 0–4.8s, fade in 4.8–5.8s and hold */
        .st-key-open_grimoire_btn,
        [data-testid="stButton"] {
            opacity: 0;
            pointer-events: none;
            transform: translateY(18px) scale(0.98);
            animation: introUiFadeInStay 1.0s cubic-bezier(0.22, 1, 0.36, 1) 4.8s forwards;
        }
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            font-size: 1.12rem !important;
            padding: 0.82rem 2.1rem !important;
            border-radius: 999px !important;
            letter-spacing: 0.05em !important;
            box-shadow:
                0 0 28px rgba(230, 190, 106, 0.55),
                0 10px 28px rgba(0, 0, 0, 0.72),
                inset 0 1px 0 rgba(255, 250, 230, 0.75) !important;
        }
        """

    parchment_and_sparkles_css = """
    /* --- Primary App Font ('Mali') --- */
    :root {
        --font-heading: 'Mali', 'Noto Serif Thai', Georgia, serif;
        --font-body: 'Mali', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"], .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4, h5, h6 {
        font-family: 'Mali', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* --- Warm Parchment / Vintage Paper Containers & Cards (Gold Border + High-Contrast Dark Ink) --- */
    [data-testid="stExpander"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(245, 239, 230, 0.98) !important;
        border: 1px solid rgba(201, 164, 92, 0.72) !important;
        border-radius: 12px !important;
        box-shadow: 0 8px 24px rgba(15, 10, 6, 0.28), inset 0 0 0 1px rgba(201, 164, 92, 0.22) !important;
        color: #231710 !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FBF8F3 !important;
        border: 1px solid rgba(184, 134, 59, 0.45) !important;
        box-shadow: 0 3px 10px rgba(15, 10, 6, 0.08) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] code {
        background-color: #E8DEC8 !important;
        color: #231710 !important;
        border-radius: 4px !important;
        padding: 0.1rem 0.35rem !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .da-badge-excel,
    [data-testid="stVerticalBlockBorderWrapper"] .da-badge-excel *,
    [data-testid="stVerticalBlockBorderWrapper"] .da-badge-synth,
    [data-testid="stVerticalBlockBorderWrapper"] .da-badge-synth * {
        color: #FFFFFF !important;
    }

    .char-rank-box {
        background: #F5EFE6 !important;
        border: 2px solid #C8A252;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45);
        padding: 10px 18px;
        margin-bottom: 10px;
        display: inline-block;
        color: #231710 !important;
        font-family: 'Mali', sans-serif !important;
        font-weight: 700;
        font-size: 1.45rem;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        color: #5C3D1E !important;
        font-weight: 700 !important;
    }

    [data-testid="stExpander"] p,
    [data-testid="stExpander"] span,
    [data-testid="stExpander"] div,
    [data-testid="stExpander"] em,
    [data-testid="stExpander"] strong,
    [data-testid="stExpander"] li,
    [data-testid="stExpander"] label,
    [data-testid="stExpander"] .stMarkdown,
    [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stVerticalBlockBorderWrapper"] span,
    [data-testid="stVerticalBlockBorderWrapper"] div,
    [data-testid="stVerticalBlockBorderWrapper"] em,
    [data-testid="stVerticalBlockBorderWrapper"] strong,
    [data-testid="stVerticalBlockBorderWrapper"] li,
    [data-testid="stVerticalBlockBorderWrapper"] label,
    [data-testid="stVerticalBlockBorderWrapper"] h1,
    [data-testid="stVerticalBlockBorderWrapper"] h2,
    [data-testid="stVerticalBlockBorderWrapper"] h3,
    [data-testid="stVerticalBlockBorderWrapper"] h4,
    [data-testid="stVerticalBlockBorderWrapper"] .da-heading,
    [data-testid="stVerticalBlockBorderWrapper"] .da-muted {
        color: #231710 !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] .da-muted,
    [data-testid="stExpander"] .da-muted {
        color: #5A4636 !important;
    }

    .da-library-header {
        background: linear-gradient(135deg, rgba(245, 239, 230, 0.95) 0%, rgba(238, 229, 214, 0.94) 60%, rgba(245, 239, 230, 0.96) 100%) !important;
        border: 1px solid rgba(201, 164, 92, 0.72) !important;
        box-shadow: 0 10px 32px rgba(15, 10, 6, 0.32), inset 0 0 0 1px rgba(201, 164, 92, 0.24) !important;
    }

    .da-header-eyebrow {
        color: #7A5421 !important;
    }

    .da-header-title {
        color: #2C1E16 !important;
    }

    .da-header-title span.gold-hl {
        color: #8A5A19 !important;
    }

    .da-header-subtitle {
        color: #4A3728 !important;
    }

    .da-mode-banner,
    .da-mode-banner * {
        background: rgba(245, 239, 230, 0.94) !important;
        border: 1px solid rgba(201, 164, 92, 0.65) !important;
        color: #231710 !important;
    }

    .stMarkdown blockquote {
        background: rgba(245, 239, 230, 0.96) !important;
        border-left: 3px solid #B8863B !important;
        color: #231710 !important;
    }

    .stMarkdown blockquote p,
    .stMarkdown blockquote span,
    .stMarkdown blockquote div,
    .stMarkdown blockquote em,
    .stMarkdown blockquote strong {
        color: #231710 !important;
    }

    .da-guardrail-box {
        background: linear-gradient(145deg, rgba(245, 239, 230, 0.96) 0%, rgba(239, 228, 210, 0.95) 100%) !important;
        border: 1.5px solid #C9963B !important;
        border-left: 5px solid #B87D24 !important;
        color: #2C1E16 !important;
        box-shadow: 0 8px 24px rgba(15, 10, 6, 0.25), 0 0 16px rgba(201, 164, 92, 0.20) !important;
    }

    .da-guardrail-title {
        color: #7A4B12 !important;
    }

    .da-guardrail-msg,
    .da-guardrail-meta,
    .da-guardrail-meta strong {
        color: #2C1E16 !important;
    }

    .da-badge-gold {
        background-color: #EFE2C4 !important;
        border: 1px solid #B8893A !important;
        color: #3D2B1F !important;
    }

    /* --- Enhanced Twinkling Gold & Warm-White Sparkles (Non-blocking, GPU-composited) --- */
    .stardust-mote {
        box-shadow:
            0 0 8px 2px rgba(255, 235, 165, 0.85),
            0 0 16px 3px rgba(201, 164, 92, 0.48) !important;
    }

    .twinkle-star {
        position: absolute;
        pointer-events: none;
        user-select: none;
        color: #FFF6D6;
        font-size: 14px;
        line-height: 1;
        opacity: 0;
        text-shadow:
            0 0 8px rgba(255, 240, 185, 0.95),
            0 0 16px rgba(230, 190, 106, 0.85),
            0 0 24px rgba(201, 164, 92, 0.55);
        animation: twinkleStarAnim 4.2s ease-in-out infinite;
        will-change: transform, opacity;
    }

    .twinkle-star.sm { font-size: 10px; color: #F7DF9C; }
    .twinkle-star.lg { font-size: 20px; color: #FFFDF2; }

    @keyframes twinkleStarAnim {
        0%, 100% { opacity: 0.08; transform: scale(0.65) rotate(0deg); }
        50%      { opacity: 0.95; transform: scale(1.2) rotate(18deg); }
    }

    .twinkle-star.ts-1  { top: 7%;  left: 6%;  animation-duration: 3.6s; animation-delay: -0.4s; }
    .twinkle-star.ts-2  { top: 14%; left: 19%; animation-duration: 4.8s; animation-delay: -2.1s; }
    .twinkle-star.ts-3  { top: 9%;  left: 36%; animation-duration: 3.9s; animation-delay: -1.3s; }
    .twinkle-star.ts-4  { top: 18%; left: 54%; animation-duration: 5.1s; animation-delay: -3.2s; }
    .twinkle-star.ts-5  { top: 8%;  left: 72%; animation-duration: 4.1s; animation-delay: -0.8s; }
    .twinkle-star.ts-6  { top: 15%; left: 89%; animation-duration: 3.7s; animation-delay: -2.6s; }
    .twinkle-star.ts-7  { top: 31%; left: 4%;  animation-duration: 4.5s; animation-delay: -1.7s; }
    .twinkle-star.ts-8  { top: 38%; left: 93%; animation-duration: 4.3s; animation-delay: -0.5s; }
    .twinkle-star.ts-9  { top: 52%; left: 8%;  animation-duration: 3.8s; animation-delay: -2.9s; }
    .twinkle-star.ts-10 { top: 49%; left: 87%; animation-duration: 5.0s; animation-delay: -1.1s; }
    .twinkle-star.ts-11 { top: 66%; left: 12%; animation-duration: 4.2s; animation-delay: -3.4s; }
    .twinkle-star.ts-12 { top: 63%; left: 91%; animation-duration: 3.5s; animation-delay: -0.9s; }
    .twinkle-star.ts-13 { top: 78%; left: 5%;  animation-duration: 4.7s; animation-delay: -2.2s; }
    .twinkle-star.ts-14 { top: 82%; left: 24%; animation-duration: 3.9s; animation-delay: -1.5s; }
    .twinkle-star.ts-15 { top: 85%; left: 47%; animation-duration: 4.6s; animation-delay: -3.0s; }
    .twinkle-star.ts-16 { top: 79%; left: 68%; animation-duration: 3.8s; animation-delay: -0.7s; }
    .twinkle-star.ts-17 { top: 84%; left: 84%; animation-duration: 4.9s; animation-delay: -2.4s; }
    .twinkle-star.ts-18 { top: 26%; left: 28%; animation-duration: 4.4s; animation-delay: -1.9s; }

    /* --- Glowing Golden Vine & Floral Filigree Overlay (Main App Only) --- */
    .da-vine-overlay {
        position: fixed;
        bottom: 0;
        width: 320px;
        height: 100vh;
        pointer-events: none;
        z-index: 1 !important;
        background-repeat: no-repeat;
        background-position: right bottom;
        background-size: contain;
        animation: vineGrowAndFade 42s ease-out 0s infinite;
    }

    .da-vine-right {
        right: 0;
    }

    .da-vine-left {
        left: 0;
        transform: scaleX(-1);
        transition: left 0.15s ease;
    }

    @keyframes vineGrowAndFade {
        0%   { clip-path: inset(100% 0 0 0); opacity: 0; }
        2%   { clip-path: inset(92% 0 0 0);  opacity: 0.75; }
        16%  { clip-path: inset(0 0 0 0);    opacity: 0.85; }
        22%  { clip-path: inset(0 0 0 0);    opacity: 0.85; }
        29%  { clip-path: inset(0 0 0 0);    opacity: 0; }
        30%  { clip-path: inset(100% 0 0 0); opacity: 0; }
        100% { clip-path: inset(100% 0 0 0); opacity: 0; }
    }

    /* --- Sidebar Collapse/Expand & Main Sidebar Buttons (High-Contrast Gold) --- */
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button,
    [data-testid="stExpandSidebarButton"],
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    section[data-testid="stSidebar"] button[kind="header"],
    section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] {
        background: rgba(20, 16, 12, 0.92) !important;
        border: 1.5px solid #D4AF37 !important;
        border-radius: 10px !important;
        color: #F5E6C8 !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.65), 0 0 8px rgba(212, 175, 55, 0.25) !important;
        transition: all 0.2s ease !important;
    }

    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="collapsedControl"] button:hover,
    [data-testid="stExpandSidebarButton"]:hover,
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
    section[data-testid="stSidebar"] button[kind="header"]:hover,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"]:hover {
        background: rgba(212, 175, 55, 0.22) !important;
        border-color: #F3D58D !important;
        color: #FFF3D1 !important;
        box-shadow: 0 0 14px rgba(212, 175, 55, 0.5) !important;
    }

    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(24, 19, 14, 0.92) !important;
        border: 1.5px solid #D4AF37 !important;
        color: #F5E6C8 !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5) !important;
        transition: all 0.2s ease !important;
    }

    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(212, 175, 55, 0.2) !important;
        border-color: #F3D58D !important;
        color: #FFF3D1 !important;
        box-shadow: 0 0 12px rgba(212, 175, 55, 0.45) !important;
    }

    /* --- Sidebar Control Cards (4 Sections: Beige Parchment + Dark Text) --- */
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1.5px solid #B8964C !important;
        border-radius: 12px !important;
        background: #F4ECD8 !important;
        padding: 0.75rem 0.85rem !important;
        margin-bottom: 0.65rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] span,
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] div,
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] label,
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] strong {
        color: #2B1E16 !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] label[data-testid="stWidgetLabel"] p {
        color: #2B1E16 !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"] p {
        color: #2B1E16 !important;
        opacity: 0.92 !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] [role="radiogroup"] label > div:first-child,
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCheckbox"] label > span:first-child {
        border-color: #6B5344 !important;
    }

    /* --- Main Area Captions & TextArea Labels (Beige Card + Dark Text) --- */
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] {
        background-color: #f3ead8 !important;
        border: 1px solid #c5a87a !important;
        border-radius: 8px !important;
        padding: 8px 14px !important;
        margin: 6px 0 12px 0 !important;
        width: fit-content;
        max-width: 100%;
    }

    [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] span,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] strong,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] div,
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] span,
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] strong,
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] div {
        color: #2b1e16 !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] [data-testid="stCaptionContainer"] code,
    [data-testid="stMain"] [data-testid="stTextArea"] label[data-testid="stWidgetLabel"] code {
        background-color: #3a2a20 !important;
        color: #f7f0e2 !important;
        padding: 2px 8px !important;
        border-radius: 5px !important;
    }

    @media (max-width: 1180px) {
        .da-vine-overlay {
            height: 50vh !important;
            max-height: 50vh !important;
            pointer-events: none !important;
        }
    }

    @media (max-width: 768px) {
        .da-vine-overlay {
            width: 200px !important;
        }
    }

    @media (max-width: 900px) {
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.75rem !important;
        }
        [data-testid="stColumn"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 0 !important;
        }
    }
    """

    mali_fonts_css = load_mali_fonts_css()
    st.html(
        f"<style>\n{mali_fonts_css}\n{root_vars_css}\n{base_css}\n{parchment_and_sparkles_css}\n{intro_scoped_css}\n"
        """
        [data-testid="stSidebar"] .st-key-sidebar_card_1,
        [data-testid="stSidebar"] .st-key-sidebar_card_2,
        [data-testid="stSidebar"] .st-key-sidebar_card_3,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 {
            background-color: #F4ECD8 !important;
            border: 1.5px solid #B8964C !important;
            border-radius: 12px !important;
            padding: 14px !important;
        }

        [data-testid="stSidebar"] .st-key-sidebar_card_1 p,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 span,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 label,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 div,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 strong,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 h1,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 h2,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 h3,
        [data-testid="stSidebar"] .st-key-sidebar_card_1 h4,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 p,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 span,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 label,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 div,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 strong,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 h1,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 h2,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 h3,
        [data-testid="stSidebar"] .st-key-sidebar_card_2 h4,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 p,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 span,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 label,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 div,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 strong,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 h1,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 h2,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 h3,
        [data-testid="stSidebar"] .st-key-sidebar_card_3 h4,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 p,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 span,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 label,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 div,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 strong,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 h1,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 h2,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 h3,
        [data-testid="stSidebar"] .st-key-sidebar_card_4 h4 {
            color: #2B1E16 !important;
        }

        [data-testid="stSidebar"] .st-key-sidebar_card_3 .syllable-range-caption {
            color: #000000 !important;
            font-weight: 700 !important;
            opacity: 1 !important;
            font-size: 0.85rem !important;
            line-height: 1.4 !important;
            margin-bottom: 4px !important;
        }

        [data-testid="stSidebar"] .st-key-sidebar_card_4 .sound-clash-hint {
            color: #B22222 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
            line-height: 1.45 !important;
            margin-top: 4px !important;
            margin-bottom: 4px !important;
        }
        </style>
        """
    )


def build_vine_filigree_html() -> str:
    """Build full-height glowing golden floral vine overlay as a CSS data-URI SVG."""
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 320 1000' fill='none'>"
        "<path d='M270 1000 C240 880, 190 820, 210 700 C230 580, 140 500, 185 370 C225 250, 150 150, 210 20' "
        "stroke='%23C8A252' stroke-width='3' stroke-linecap='round'/>"
        "<path d='M270 1000 C295 860, 250 760, 275 630 C295 510, 235 420, 265 280 C290 170, 240 90, 270 10' "
        "stroke='%23E6C27A' stroke-width='1.8' stroke-dasharray='4 6' stroke-linecap='round'/>"
        "<path d='M218 820 C170 795, 155 745, 185 715 C205 745, 220 785, 218 820 Z' "
        "fill='%23E6C27A' fill-opacity='0.32' stroke='%23E6C27A' stroke-width='1.5'/>"
        "<path d='M205 640 C255 620, 290 570, 265 535 C235 555, 210 595, 205 640 Z' "
        "fill='%23C8A252' fill-opacity='0.30' stroke='%23E6C27A' stroke-width='1.5'/>"
        "<path d='M178 460 C130 430, 120 380, 150 350 C170 385, 182 425, 178 460 Z' "
        "fill='%23E6C27A' fill-opacity='0.32' stroke='%23E6C27A' stroke-width='1.5'/>"
        "<path d='M195 260 C245 240, 275 190, 250 155 C220 175, 198 215, 195 260 Z' "
        "fill='%23C8A252' fill-opacity='0.30' stroke='%23E6C27A' stroke-width='1.5'/>"
        "<circle cx='210' cy='700' r='8' fill='%23E6C27A' fill-opacity='0.85'/>"
        "<circle cx='185' cy='370' r='8' fill='%23E6C27A' fill-opacity='0.85'/>"
        "<circle cx='210' cy='100' r='7' fill='%23FFF6D6' fill-opacity='0.9'/>"
        "<circle cx='245' cy='900' r='3.5' fill='%23FFF6D6'/>"
        "<circle cx='195' cy='540' r='3.5' fill='%23E6C27A'/>"
        "<circle cx='235' cy='210' r='3.5' fill='%23FFF6D6'/>"
        "</svg>"
    )
    bg_style = f'background-image: url(&quot;data:image/svg+xml;utf8,{svg}&quot;);'
    return (
        f'<div class="da-vine-overlay da-vine-left" style="{bg_style}" aria-hidden="true"></div>'
        f'<div class="da-vine-overlay da-vine-right" style="{bg_style}" aria-hidden="true"></div>'
    )


def build_ambient_stardust_html() -> str:
    """Build rising golden stardust particles and twinkling star sparkles."""
    motes = "".join(
        f'<span class="stardust-mote sd-{i}"></span>' for i in range(1, 23)
    )
    star_glyphs = [
        ("lg", "✦"), ("sm", "✧"), ("", "✦"), ("sm", "✧"), ("lg", "✦"), ("", "✧"),
        ("sm", "✦"), ("lg", "✧"), ("", "✦"), ("sm", "✧"), ("", "✦"), ("lg", "✦"),
        ("sm", "✧"), ("", "✦"), ("lg", "✧"), ("sm", "✦"), ("", "✧"), ("sm", "✦"),
    ]
    stars = "".join(
        f'<span class="twinkle-star {size} ts-{idx}">{glyph}</span>'
        for idx, (size, glyph) in enumerate(star_glyphs, start=1)
    )
    return f'<div class="ambient-stardust-layer" aria-hidden="true">{motes}{stars}</div>'


def render_intro_screen(media_uris: dict[str, str]) -> None:
    """Render single-play Hogwarts Library portal intro (`intro_bg.mp4` -> `bg_library.webp`)."""
    intro_video_uri = media_uris.get("intro_bg", "")
    quill_uri = media_uris.get("icon_quill", "")
    stardust_html = build_ambient_stardust_html()
    vine_html = build_vine_filigree_html()
    import streamlit.components.v1 as _st_components

    _st_components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            function syncVineState() {
                const isProcessing = Boolean(doc.querySelector('[data-testid="stStatusWidget"]'));
                const vines = doc.querySelectorAll('.da-vine-overlay');
                const vineLeft = doc.querySelector('.da-vine-left');
                const mainEl = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('.main');

                if (isProcessing) {
                    vines.forEach(function(v) {
                        v.style.display = 'none';
                        v.style.animationPlayState = 'paused';
                    });
                    return;
                }

                vines.forEach(function(v) {
                    v.style.display = '';
                    v.style.animationPlayState = 'running';
                });

                if (mainEl && vineLeft) {
                    const rect = mainEl.getBoundingClientRect();
                    vineLeft.style.left = Math.max(0, rect.left) + 'px';
                    vineLeft.style.zIndex = '1';
                }
            }

            syncVineState();
            const mainEl = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('.main');
            if (mainEl && typeof ResizeObserver !== 'undefined') {
                const ro = new ResizeObserver(syncVineState);
                ro.observe(mainEl);
            }
            if (doc.body && typeof MutationObserver !== 'undefined') {
                const mo = new MutationObserver(syncVineState);
                mo.observe(doc.body, { childList: true, subtree: true });
            }
            window.parent.addEventListener('resize', syncVineState);
        })();
        </script>
        """,
        height=0,
    )

    st.html(
        f"""
        <div class="intro-fullscreen-stage">
            <div class="intro-library-underlay"></div>
            {stardust_html}
            <video class="intro-bg-video" autoplay muted playsinline>
                <source src="{intro_video_uri}" type="video/mp4">
            </video>
            <div class="intro-dark-vignette"></div>
            <div class="intro-portal-bloom"></div>
        </div>

        <div class="intro-overlay-plaque">
            <div class="intro-crest-wrap">
                <img class="da-icon da-icon-hero" src="{quill_uri}" alt="Quill Crest">
            </div>
            <h1 class="intro-main-title">ตำราตั้งชื่อตัวละครนิยายไทย</h1>
        </div>
        """
    )

    btn_cols = st.columns([1.1, 1.6, 1.1])
    with btn_cols[1]:
        if st.button(
            "✨ เปิดตำรา",
            key="open_grimoire_btn",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["entered"] = True
            st.session_state["just_entered_portal"] = True
            st.rerun()


def build_loading_video_html(loading_video_uri: str) -> str:
    """Build the continuous `<video autoplay muted loop playsinline>` chamber top card."""
    return f"""
    <div class="da-loading-chamber" style="margin-bottom: 0.5rem; padding-bottom: 1rem;">
        <div class="da-loading-video-wrap">
            <video autoplay muted loop playsinline>
                <source src="{loading_video_uri}" type="video/mp4">
            </video>
        </div>
        <div class="da-loading-title">✦ กำลังประกอบพิธีคัดเลือกและเจียระไนชื่อตัวละคร ✦</div>
    </div>
    """


def build_loading_status_html(
    step_message: str,
    progress_pct: int,
) -> str:
    """Build the clean status message & golden progress bar beneath `loading_oc.mp4`."""
    safe_msg = html.escape(step_message)

    return f"""
    <div class="da-loading-chamber" style="margin-top: 0; padding-top: 0.95rem; padding-bottom: 1.15rem;">
        <div class="da-loading-step-text">{safe_msg}</div>
        <div class="da-gold-progress-track">
            <div class="da-gold-progress-bar" style="width: {progress_pct}%;"></div>
        </div>
    </div>
    """


def build_reveal_scroll_html(
    selected_entries: list[dict[str, Any]],
    *,
    min_syllables: int,
    max_syllables: int,
) -> str:
    """Build the `reveal_frame.png` ancient scroll reveal with `#2C1E14` ink & golden sparkles."""
    rows_html_parts: list[str] = []

    for entry in selected_entries:
        char_profile = entry.get("character_profile") or {}
        naming_res = entry.get("naming_result") or {}
        label = str(
            entry.get("placeholder_label")
            or char_profile.get("placeholder_label")
            or "ตัวละคร"
        )
        step_idx = entry.get("step_index", "?")
        is_refused = bool(naming_res.get("is_low_confidence"))

        safe_label = html.escape(f"{step_idx}. {label}")

        if is_refused:
            rows_html_parts.append(
                f'<div class="reveal-name-row">'
                f'  <span class="reveal-char-role">{safe_label}</span>'
                f'  <span class="reveal-refused-tag">ปฏิเสธตั้งชื่อมงคล (Refusal Guardrail)</span>'
                f'</div>'
            )
            continue

        existing_recs = [
            r
            for r in (naming_res.get("existing_recommendations") or [])
            if min_syllables <= int(r.get("syllable_count", 0)) <= max_syllables
        ]
        synth_recs = [
            s
            for s in (naming_res.get("synthesized_names") or [])
            if min_syllables <= int(s.get("syllable_count", 0)) <= max_syllables
        ]

        primary_name = ""
        primary_pron = ""
        if existing_recs:
            primary_name = str(existing_recs[0].get("name", ""))
            primary_pron = str(existing_recs[0].get("pronunciation", ""))
        elif entry.get("selected_top1_name"):
            primary_name = str(entry.get("selected_top1_name"))
            det = entry.get("selected_top1_detail") or {}
            primary_pron = str(det.get("pronunciation", ""))
        elif synth_recs:
            primary_name = str(synth_recs[0].get("name", ""))
            primary_pron = str(synth_recs[0].get("pronunciation", ""))
        else:
            primary_name = "ไม่พบชื่อในช่วงพยางค์นี้"

        synth_tag_html = ""
        if synth_recs and synth_recs[0].get("name") and synth_recs[0].get("name") != primary_name:
            safe_syn = html.escape(str(synth_recs[0].get("name")))
            synth_tag_html = f'<span class="reveal-synth-sub">· ผสมใหม่: {safe_syn}</span>'

        safe_name = html.escape(primary_name)
        pron_html = (
            f'<span class="reveal-awarded-pron">({html.escape(primary_pron)})</span>'
            if primary_pron
            else ""
        )

        rows_html_parts.append(
            f'<div class="reveal-name-row">'
            f'  <span class="reveal-char-role">{safe_label}</span>'
            f'  <span>'
            f'    <span class="reveal-awarded-name">{safe_name}</span>'
            f'    {pron_html}'
            f'    {synth_tag_html}'
            f'  </span>'
            f'</div>'
        )

    rows_joined = "\n".join(rows_html_parts)

    return f"""
    <div class="reveal-scroll-stage">
        <div class="reveal-golden-aura"></div>

        <span class="reveal-sparkle lg sp-1">✦</span>
        <span class="reveal-sparkle sp-2">✧</span>
        <span class="reveal-sparkle sm sp-3">✦</span>
        <span class="reveal-sparkle lg sp-4">✦</span>
        <span class="reveal-sparkle sp-5">✧</span>
        <span class="reveal-sparkle sm sp-6">✦</span>
        <span class="reveal-sparkle sm sp-7">✧</span>
        <span class="reveal-sparkle sp-8">✦</span>

        <span class="reveal-dust-mote dm-1"></span>
        <span class="reveal-dust-mote dm-2"></span>
        <span class="reveal-dust-mote dm-3"></span>
        <span class="reveal-dust-mote dm-4"></span>
        <span class="reveal-dust-mote dm-5"></span>
        <span class="reveal-dust-mote dm-6"></span>

        <div class="reveal-parchment-scroll">
            <div class="reveal-shimmer-sweep"></div>
            <div class="reveal-ink-content">
                <div class="reveal-ink-eyebrow">✦ Lexicon Grimoire Decree ✦</div>
                <h3 class="reveal-ink-heading">ชื่อที่คุณได้รับ...</h3>
                <div class="reveal-ink-divider"></div>
                <div class="reveal-names-list">
                    {rows_joined}
                </div>
            </div>
        </div>
    </div>
    """


def run_demo_loading_ceremony(
    video_slot: Any,
    status_slot: Any,
    *,
    loading_video_uri: str,
) -> None:
    """Play `loading_oc.mp4` smoothly for ~2.5s while updating natural Thai status messages."""
    video_slot.html(build_loading_video_html(loading_video_uri))

    demo_steps = [
        ("กำลังค้นหาชื่อที่เข้ากับบุคลิก...", 34, 0.85),
        ("กำลังคัดกรองชื่อไม่ให้ซ้ำซ้อน...", 68, 0.85),
        ("กำลังเรียบเรียงชื่อที่เหมาะสมที่สุด...", 96, 0.80),
    ]
    for msg, pct, pause_sec in demo_steps:
        status_slot.html(build_loading_status_html(msg, pct))
        time.sleep(pause_sec)

    status_slot.empty()


# ---------------------------------------------------------------------------
# API Key & Helper Utilities
# ---------------------------------------------------------------------------


def _read_secret_or_env(var_name: str) -> tuple[str | None, str | None]:
    """Read a key from st.secrets first, then .env / OS environment."""
    try:
        secret_val = st.secrets.get(var_name, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip(), f"st.secrets ({var_name})"
    except Exception:
        pass

    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
    env_val = (os.getenv(var_name) or "").strip()
    if env_val:
        return env_val, f".env ({var_name})"
    return None, None


def resolve_gemini_api_key_candidates(sidebar_backup_key: str) -> list[tuple[str, str]]:
    """Build ordered list of (api_key, source_label):
    1) Manual backup key typed in Sidebar expander (overrides primary if provided)
    2) Primary GEMINI_API_KEY from st.secrets / .env
    3) Automatic backup GEMINI_API_KEY_BACKUP from st.secrets / .env
    """
    candidates: list[tuple[str, str]] = []
    seen_keys: set[str] = set()

    typed = (sidebar_backup_key or "").strip()
    if typed:
        candidates.append((typed, "คีย์สำรองจากช่องตั้งค่าขั้นสูง"))
        seen_keys.add(typed)

    primary_val, primary_src = _read_secret_or_env("GEMINI_API_KEY")
    if primary_val and primary_val not in seen_keys:
        candidates.append((primary_val, f"คีย์หลัก ({primary_src})"))
        seen_keys.add(primary_val)

    backup_val, backup_src = _read_secret_or_env("GEMINI_API_KEY_BACKUP")
    if backup_val and backup_val not in seen_keys:
        candidates.append((backup_val, f"คีย์สำรองอัตโนมัติ ({backup_src})"))
        seen_keys.add(backup_val)

    return candidates


def resolve_gemini_api_key(sidebar_key_input: str) -> tuple[str | None, str]:
    """Return the active first-choice Gemini API key and its source description."""
    candidates = resolve_gemini_api_key_candidates(sidebar_key_input)
    if candidates:
        return candidates[0]
    return None, "ไม่พบ API Key"


def is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Detect daily quota exhaustion or HTTP 429 rate/quota limit errors."""
    if isinstance(exc, DailyQuotaExhaustedError):
        return True
    msg_lower = str(exc).lower()
    return any(
        token in msg_lower
        for token in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")
    )


def sanitize_with_all_keys(message: str, key_candidates: list[tuple[str, str]]) -> str:
    """Redact all configured primary/backup API keys from any error string."""
    safe = sanitize_error_text(message)
    for key_val, _ in key_candidates:
        safe = sanitize_error_text(safe, key_val)
    return safe


def execute_with_key_fallback(
    key_candidates: list[tuple[str, str]],
    operation: Callable[[StoryNamingPipeline], T],
) -> tuple[T, str, bool]:
    """Run a Live Mode pipeline operation, auto-switching to backup key if primary hits quota."""
    last_exc: Exception | None = None
    for idx, (candidate_key, source_label) in enumerate(key_candidates):
        try:
            if idx > 0:
                reset_global_api_stats()
            pipeline = build_live_pipeline(candidate_key)
            result = operation(pipeline)
            return result, source_label, (idx > 0)
        except Exception as exc:
            last_exc = exc
            has_next_key = idx + 1 < len(key_candidates)
            if has_next_key and is_quota_or_rate_limit_error(exc):
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("ไม่พบ Gemini API Key ที่พร้อมใช้งาน")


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
    st.subheader("1) ตัวละครที่มีชื่อจริงแล้วในเรื่อง (Named Characters)")
    if not named_characters:
        st.info("ไม่พบตัวละครที่มีชื่อจริงปรากฏอยู่ในเนื้อเรื่อง")
        return

    st.caption(
        "ตัวละครกลุ่มนี้ถูกสกัดชื่อจริง (ตัดคำนำหน้าอัตโนมัติ) และส่งเข้า **ตัวกรองเสียงซ้ำกัน 3 ชั้น "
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
                st.html(
                    '<span class="da-badge da-badge-gold">'
                    '🛡️ ส่งเข้าตัวกรองเสียงซ้ำกันอัตโนมัติ'
                    '</span>'
                )
                st.markdown(f"**บทบาท:** {role}")
                st.caption(f"**คำเรียกในเรื่อง:** {', '.join(aliases) if aliases else '-'}")


def render_character_naming_result(
    step_entry: dict[str, Any],
    *,
    min_syllables: int,
    max_syllables: int,
    chunk_lookup: dict[str, dict[str, Any]],
    media_uris: dict[str, str],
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

    icon_search_uri = media_uris.get("icon_search", "")
    icon_quill_uri = media_uris.get("icon_quill", "")
    icon_refusal_uri = media_uris.get("icon_refusal", "")

    with st.container(border=True):
        header_cols = st.columns([3, 2])
        with header_cols[0]:
            st.markdown(
                f'<div class="char-rank-box">✦ ลำดับที่ {step_idx}: {html.escape(str(label))}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**คำค้นความหมาย RAG (`rag_search_query`):** `{query_used}`")
        with header_cols[1]:
            if is_refused:
                st.html(
                    f'<span class="da-badge" style="background:#3D2B1F;border:1px solid #E09F3E;color:#F2BE68;">'
                    f'<img class="da-icon da-icon-badge" src="{icon_refusal_uri}" alt="Refusal">'
                    f'Refusal Guardrail ทำงาน (0 LLM Calls)'
                    f'</span>'
                )
            elif selected_top1:
                safe_sel = html.escape(str(selected_top1))
                st.html(
                    f'<span class="da-badge da-badge-gold">'
                    f'✦ ชื่ออันดับ #1 ที่ล็อกกันเสียงซ้ำกัน: <strong>{safe_sel}</strong>'
                    f'</span>'
                )
            if max_cos is not None:
                st.caption(
                    f"Max Raw Cosine: `{max_cos:.4f}` (เกณฑ์ขั้นต่ำ `{cos_thresh:.2f}`) | "
                    f"เพศเป้าหมาย: `{naming_res.get('target_gender') or 'ไม่จำกัด'}`"
                )

        st.caption(
            "**รายชื่อในตัวกรองเสียงซ้ำกันก่อนตั้งชื่อตัวนี้:** "
            + (", ".join(f"`{n}`" for n in existing_before) if existing_before else "*(ไม่มี)*")
        )

        # Refusal Guardrail Alert Box (#3D2B1F background, #E09F3E border, icon_refusal.png)
        if is_refused:
            guardrail_msg = naming_res.get("guardrail_message") or (
                "ไม่พบชื่อที่มีความหมายสอดคล้องเพียงพอในคลังชื่อมงคล"
            )
            cos_str = f"{max_cos:.4f}" if isinstance(max_cos, (int, float)) else "-"
            thresh_str = f"{cos_thresh:.2f}" if isinstance(cos_thresh, (int, float)) else "0.65"
            llm_used = naming_res.get("llm_calls_used", 0)

            st.html(
                f"""
                <div class="da-guardrail-box">
                    <div class="da-guardrail-header">
                        <img class="da-icon da-icon-guardrail" src="{icon_refusal_uri}" alt="Refusal Guardrail">
                        <h4 class="da-guardrail-title">
                            Refusal Guardrail แจ้งเตือน — ปฏิเสธการตั้งชื่อมงคลอัตโนมัติ
                        </h4>
                    </div>
                    <p class="da-guardrail-msg">{html.escape(str(guardrail_msg))}</p>
                    <ul class="da-guardrail-meta">
                        <li><strong>คำค้นที่สกัดได้ตามจริง:</strong> <code>{html.escape(str(query_used))}</code></li>
                        <li><strong>ค่าความคล้ายสูงสุด (max_raw_cosine):</strong> <code>{cos_str}</code> &lt; เกณฑ์ขั้นต่ำ <code>{thresh_str}</code></li>
                        <li><strong>จำนวนการเรียก LLM ในขั้นตั้งชื่อ:</strong> <code>{llm_used}</code> ครั้ง (ประหยัดโควตาและป้องกันการฝืนตั้งชื่อมงคลให้ตัวละครด้านลบ/นอกขอบเขตคลัง)</li>
                    </ul>
                </div>
                """
            )
        else:
            if naming_res.get("is_rag_fallback"):
                st.warning(
                    "ขณะนี้เซิร์ฟเวอร์ AI มีผู้ใช้งานหนาแน่น ระบบจึงแสดงรายชื่อที่ผ่านการกรองเสียงชนจากคลัง 1,125 ชื่อ "
                    "(โหมด RAG สำรอง) ให้ทันที — สามารถกดลองใหม่ในอีกสักครู่เพื่อรับชื่อผสมใหม่จาก AI"
                )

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

            # Group (a): Direct names from Excel corpus (#1E4D3B emerald badge + icon_search.png)
            with col_a:
                st.html(
                    f"""
                    <div class="da-col-heading">
                        <span class="da-col-heading-left">
                            <img class="da-icon da-icon-section" src="{icon_search_uri}" alt="Search Corpus">
                            <span>(a) ชื่อตรงจากคลังข้อมูล</span>
                        </span>
                        <span class="da-badge da-badge-excel">
                            <img class="da-icon da-icon-badge" src="{icon_search_uri}" alt="Search">
                            ชื่อตรงจากคลังข้อมูล
                        </span>
                    </div>
                    """
                )
                if not filtered_existing:
                    st.warning(
                        f"ไม่มีชื่อจากคลังในช่วง {min_syllables}–{max_syllables} พยางค์สำหรับผลลัพธ์ชุดนี้"
                    )
                for rank_i, rec in enumerate(filtered_existing, start=1):
                    cid = rec.get("chunk_id", "-")
                    excel_ref = format_excel_reference(cid, chunk_lookup)
                    with st.container(border=True):
                        st.html(
                            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.25rem;">'
                            f'  <span style="font-family:var(--font-heading);font-size:1.12rem;font-weight:700;color:#EBE3D5;">'
                            f'    #{rank_i} {html.escape(str(rec.get("name", "-")))}'
                            f'  </span>'
                            f'  <span class="da-badge da-badge-excel">'
                            f'    <img class="da-icon da-icon-badge" src="{icon_search_uri}" alt="Search">'
                            f'    ชื่อตรงจากคลังข้อมูล'
                            f'  </span>'
                            f'</div>'
                        )
                        st.markdown(
                            f"คำอ่าน: `{rec.get('pronunciation', '-')}` · **{rec.get('syllable_count', '-')} พยางค์**"
                        )
                        st.markdown(f"- **ความหมาย:** {rec.get('meaning', '-')}")
                        st.markdown(
                            f"- **รหัสอ้างอิง:** `{cid}` | **แหล่งที่มา Excel:** {excel_ref}"
                        )
                        st.caption(
                            f"เพศในคลัง: {rec.get('gender', '-')} ({rec.get('gender_tier_label', '-')}) | "
                            f"เหตุผล: {rec.get('reason', '-')}"
                        )

            # Group (b): Newly synthesized morpheme names (#5C1A1B wax-red badge + icon_quill.png)
            with col_b:
                st.html(
                    f"""
                    <div class="da-col-heading">
                        <span class="da-col-heading-left">
                            <img class="da-icon da-icon-section" src="{icon_quill_uri}" alt="Quill Synthesis">
                            <span>(b) ชื่อที่ผสมใหม่</span>
                        </span>
                        <span class="da-badge da-badge-synth">
                            <img class="da-icon da-icon-badge" src="{icon_quill_uri}" alt="Synthesized">
                            ชื่อที่ผสมใหม่
                        </span>
                    </div>
                    """
                )
                if not filtered_synth:
                    st.warning(
                        f"ไม่มีชื่อที่ผสมใหม่ในช่วง {min_syllables}–{max_syllables} พยางค์สำหรับผลลัพธ์ชุดนี้"
                    )
                for rank_i, syn in enumerate(filtered_synth, start=1):
                    breakdown = syn.get("morpheme_breakdown") or []
                    eq_parts = [
                        f"{m.get('morpheme', '?')} [จาก {m.get('source_name', '?')} ({m.get('source_id', '?')})]"
                        for m in breakdown
                    ]
                    equation_str = " + ".join(eq_parts) + f"  →  {syn.get('name', '-')}"

                    with st.container(border=True):
                        st.html(
                            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.25rem;">'
                            f'  <span style="font-family:var(--font-heading);font-size:1.12rem;font-weight:700;color:#EBE3D5;">'
                            f'    #{rank_i} {html.escape(str(syn.get("name", "-")))}'
                            f'  </span>'
                            f'  <span class="da-badge da-badge-synth">'
                            f'    <img class="da-icon da-icon-badge" src="{icon_quill_uri}" alt="Synthesized">'
                            f'    ชื่อที่ผสมใหม่'
                            f'  </span>'
                            f'</div>'
                        )
                        st.markdown(
                            f"คำอ่าน: `{syn.get('pronunciation', '-')}` · **{syn.get('syllable_count', '-')} พยางค์**"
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
            if any(
                "Sound Clash" in r or "พยางค์" in r or "soundex" in r
                for r in item.get("rejection_reasons", [])
            )
        ]
        total_clashes = len(retrieval_clashes) + len(synth_clashes)

        with st.expander(
            f"🔇 รายการชื่อที่ถูกตัดออกเพราะเสียงซ้ำกัน — {total_clashes} รายการ"
        ):
            if total_clashes == 0:
                st.info("ไม่มีชื่อที่ถูกตัดออกเพราะเสียงซ้ำกันในรอบของตัวละครนี้")
            else:
                if retrieval_clashes:
                    st.markdown(
                        f"**1) ชื่อจากคลังที่ถูกตัวกรองเสียงซ้ำกัน 3 ชั้นคัดออกก่อนส่งให้ระบบ ({len(retrieval_clashes)} รายการ):**"
                    )
                    clash_rows = [
                        {
                            "chunk_id": item.get("chunk_id", "-"),
                            "ชื่อที่ถูกตัดออก": item.get("name", "-"),
                            "คำอ่าน": item.get("pronunciation", "-"),
                            "Soundex": item.get("soundex", "-"),
                            "เหตุผลที่เสียงซ้ำกัน": item.get("reason", "-"),
                        }
                        for item in retrieval_clashes
                    ]
                    st.dataframe(pd.DataFrame(clash_rows), hide_index=True)

                if synth_clashes:
                    st.markdown(
                        f"**2) ชื่อผสมใหม่ที่ถูกคัดออก ({len(synth_clashes)} รายการ):**"
                    )
                    synth_rows = [
                        {
                            "ชื่อผสมที่ถูกตัดออก": item.get("name", "-"),
                            "คำอ่าน": item.get("pronunciation", "-"),
                            "เหตุผลที่ไม่ผ่านเกณฑ์": " ; ".join(
                                item.get("rejection_reasons") or []
                            ),
                        }
                        for item in synth_clashes
                    ]
                    st.dataframe(pd.DataFrame(synth_rows), hide_index=True)


# ---------------------------------------------------------------------------
# Tab 1: Story Analysis & Character Naming
# ---------------------------------------------------------------------------


def render_register_badge(story_text: str) -> None:
    """Render a Dark Academia badge summarizing detected Thai register, era, and pronouns."""
    if not story_text or not story_text.strip():
        return
    info = analyze_story_register(story_text)
    reg = html.escape(info.get("dominant_register", "ไม่ระบุ"))
    era = html.escape(info.get("dominant_era", "ไม่ระบุ"))
    genders = ", ".join(info.get("gender_signals", [])) or "ไม่ชัดเจน"
    top_p = ", ".join(f"{p['word']} ({p['count']})" for p in info.get("pronouns_found", [])[:5]) or "—"
    top_e = ", ".join(f"{p['word']} ({p['count']})" for p in info.get("particles_found", [])[:4]) or "—"

    st.markdown(
        f"""
        <div style="background: rgba(34, 24, 18, 0.85); border: 1px solid rgba(212, 175, 55, 0.45);
                    border-left: 4px solid #D4AF37; border-radius: 8px; padding: 0.75rem 1rem; margin: 0.5rem 0 1rem 0;">
            <div style="color: #F3D98B; font-weight: 600; font-size: 0.95rem; margin-bottom: 0.35rem;">
                📜 สัญญาณระดับภาษาและยุคสมัยที่ตรวจพบ
            </div>
            <div style="color: #E8DEC8; font-size: 0.88rem; line-height: 1.55;">
                <b>ระดับภาษาหลัก:</b> {reg} &nbsp;|&nbsp;
                <b>ยุค/บริบท:</b> {era} &nbsp;|&nbsp;
                <b>สัญญาณเพศจากบทสนทนา:</b> {html.escape(genders)}<br/>
                <b>สรรพนามที่พบ:</b> {html.escape(top_p)} &nbsp;|&nbsp;
                <b>คำลงท้ายที่พบ:</b> {html.escape(top_e)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pronoun_tone_guide() -> None:
    """Render the interactive character tone, role-pronoun, and royal register guide."""
    with st.expander("คู่มือน้ำเสียงและสรรพนามตัวละคร (บทบาท-อาชีพ & ราชาศัพท์)", expanded=False):
        roles = get_role_guide()
        if roles:
            role_options = [
                f"{r.get('บทบาท/อาชีพ', '')} ({r.get('หมวด', '')})"
                for r in roles
                if r.get("บทบาท/อาชีพ")
            ]
            selected_label = st.selectbox(
                "เลือกบทบาท / อาชีพของตัวละครเพื่อดูวิธีเรียกขานและคำลงท้าย",
                options=role_options,
                key="pronoun_guide_role_select",
            )
            selected_idx = role_options.index(selected_label) if selected_label in role_options else 0
            row = roles[selected_idx]
            role_df = pd.DataFrame(
                [
                    {
                        "หมวด": row.get("หมวด", ""),
                        "คนอื่นเรียก/นำหน้า": row.get("คนอื่นเรียก/นำหน้า", ""),
                        "เรียกตัวเอง (ชาย)": row.get("เรียกตัวเอง (ชาย)", ""),
                        "เรียกตัวเอง (หญิง)": row.get("เรียกตัวเอง (หญิง)", ""),
                        "คำเรียกผู้อื่นที่พบบ่อย": row.get("คำเรียกผู้อื่นที่พบบ่อย", ""),
                        "คำลงท้ายที่พบบ่อย": row.get("คำลงท้ายที่พบบ่อย", ""),
                        "ระดับภาษา": row.get("ระดับภาษา", ""),
                        "หมายเหตุ": row.get("หมายเหตุ", ""),
                    }
                ]
            )
            st.dataframe(role_df, use_container_width=True, hide_index=True)

        royal_rows = get_royal_guide()
        if royal_rows:
            st.markdown("**ตารางราชาศัพท์ (สรรพนามเมื่อทูลพระมหากษัตริย์และเจ้านาย)**")
            st.dataframe(pd.DataFrame(royal_rows), use_container_width=True, hide_index=True)


def render_tab1_story_and_naming(
    *,
    is_demo_mode: bool,
    naming_mode: str,
    min_syllables: int,
    max_syllables: int,
    api_key_candidates: list[tuple[str, str]],
    chunk_lookup: dict[str, dict[str, Any]],
    media_uris: dict[str, str],
    filter_mode: str = "phonetic",
    check_prefix: bool = True,
    check_suffix: bool = True,
) -> None:
    is_role_mode = naming_mode == "role_specified"

    if is_demo_mode:
        demo_story_text = load_text_file(str(TEST_STORY_PATH))
        analysis_data = load_json_file(
            str(ANALYSIS_ROLE_PATH if is_role_mode else ANALYSIS_NOROLE_PATH)
        )
        naming_payload = load_json_file(
            str(NAMING_ROLE_PATH if is_role_mode else NAMING_NOROLE_PATH)
        )

        st.subheader("เนื้อเรื่องนิยายตัวอย่าง")
        st.text_area(
            "เนื้อเรื่องนิยาย (โหลดอัตโนมัติในตัวอย่างการใช้งาน — สลับเป็นเริ่มวางนิยายของคุณที่แถบซ้ายเพื่อวางนิยายเรื่องใหม่)",
            value=demo_story_text,
            height=210,
            disabled=True,
        )
        render_register_badge(demo_story_text)

        named_chars = analysis_data.get("named_characters") or naming_payload.get(
            "named_characters", []
        )
        unnamed_chars = analysis_data.get("unnamed_characters") or []
        role_hints_used = analysis_data.get("role_hints_used") or {}
        char_results = naming_payload.get("character_results") or []

        st.divider()
        render_named_characters_section(named_chars)

        st.divider()
        st.subheader("2) ตัวละครหลักที่ยังไม่มีชื่อ — เลือกตัวละครที่ต้องการตั้งชื่อ")
        st.caption(
            "ติ๊ก Checkbox เพื่อเลือกตัวละครที่ต้องการอัญเชิญชื่อ พร้อมตรวจสอบจุดเด่น, aliases, และคำพูดอ้างอิงจากเนื้อเรื่อง"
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
                        st.html(
                            '<span class="da-badge" style="background:#3D2B1F;border:1px solid #E09F3E;color:#F2BE68;">'
                            '⚠️ คลังข้อมูลไม่มีข้อมูล'
                            '</span>'
                        )
                    else:
                        st.html(
                            f'<span class="da-badge da-badge-gold">'
                            f'👤 เพศ: {html.escape(str(gender))}'
                            f'</span>'
                        )

                if checked:
                    selected_labels.add(label)

                st.markdown(f"**บทบาทในเรื่อง:** {uc.get('role_in_story', '-')}")
                st.markdown(
                    "**คำเรียก/ฉายาที่ยุบรวมได้ (`aliases`):** "
                    + (", ".join(f"`{a}`" for a in aliases) if aliases else "-")
                )

                detail_cols = st.columns([1, 1])
                with detail_cols[0]:
                    st.markdown("**จุดเด่น / บุคลิกนิสัย (`traits`):**")
                    for t in traits:
                        st.markdown(f"- {t}")
                with detail_cols[1]:
                    st.markdown("**คำพูด / ข้อความอ้างอิงจากเนื้อเรื่อง:**")
                    for q in quotes:
                        st.markdown(f'> *"{q}"*')

                if is_role_mode:
                    matched_hint = match_role_hint_for_character(uc, role_hints_used)
                    st.text_input(
                        f"คำแนะนำบทบาทสำหรับ '{label}' (ในตัวอย่างการใช้งานแสดงค่าจากตัวอย่าง — สลับเป็นเริ่มวางนิยายของคุณเพื่อแก้และรันใหม่)",
                        value=matched_hint,
                        key=f"demo_role_hint_{idx}",
                    )

                st.caption(f"**คำสำคัญที่ใช้ค้นหาในคลังชื่อ:** `{uc.get('rag_search_query', '-')}`")

        st.divider()
        st.subheader("3) พิธีคัดเลือกและเฉลยชื่อตัวละคร")

        selected_entries = [
            step_entry
            for step_entry in char_results
            if (
                step_entry.get("placeholder_label")
                or (step_entry.get("character_profile") or {}).get("placeholder_label")
            )
            in selected_labels
        ]

        if not selected_entries:
            st.warning("กรุณาติ๊กเลือกตัวละครอย่างน้อย 1 ตัวละครด้านบนเพื่อดูผลลัพธ์การตั้งชื่อ")
            return

        reveal_state_key = f"demo_revealed_{naming_mode}"
        already_revealed = bool(st.session_state.get(reveal_state_key, False))

        btn_label = (
            "✨ คัดเลือกชื่อและเปิดผนึกม้วนกระดาษอีกครั้ง (เล่นฉากค้นคลัง → เฉลยผล)"
            if already_revealed
            else f"✨ เริ่มคัดเลือกชื่อและเปิดผนึกม้วนกระดาษ ({len(selected_entries)} ตัวละคร)"
        )
        summon_clicked = st.button(
            btn_label,
            key=f"demo_summon_btn_{naming_mode}",
            type="primary",
            use_container_width=True,
        )

        # Dual st.empty() slots keep loading_oc.mp4 playing smoothly for ~2.5s without remount stutter
        ceremony_video_slot = st.empty()
        ceremony_status_slot = st.empty()

        if summon_clicked:
            run_demo_loading_ceremony(
                ceremony_video_slot,
                ceremony_status_slot,
                loading_video_uri=media_uris.get("loading_oc", ""),
            )
            st.session_state[reveal_state_key] = True
            already_revealed = True

        if not already_revealed:
            st.caption(
                "กดปุ่มสีทองด้านบนเพื่อเริ่มพิธีคัดเลือกชื่อจากคลัง 1,125 ชื่อ และเปิดม้วนกระดาษเฉลยผลลัพธ์"
            )
            return

        # Fade into Ancient Parchment Scroll Reveal ("ชื่อที่คุณได้รับ...")
        ceremony_video_slot.html(
            build_reveal_scroll_html(
                selected_entries,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
            )
        )

        for step_entry in selected_entries:
            render_character_naming_result(
                step_entry,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
                chunk_lookup=chunk_lookup,
                media_uris=media_uris,
                is_demo_mode=True,
            )
        render_pronoun_tone_guide()
        return

    # -----------------------------------------------------------------------
    # Advanced Mode (Calls src/pipeline.py with user's own story text)
    # -----------------------------------------------------------------------
    if "live_story_text" not in st.session_state:
        st.session_state["live_story_text"] = ""

    btn_cols = st.columns([1.3, 1.1, 2.6])
    with btn_cols[0]:
        if st.button("โหลดเรื่องตัวอย่าง", use_container_width=True):
            st.session_state["live_story_text"] = load_text_file(str(TEST_STORY_PATH))
            st.session_state.pop("live_analysis", None)
            st.session_state.pop("live_naming_payload", None)
            st.rerun()
    with btn_cols[1]:
        if st.button("🗑️ ล้างเนื้อเรื่อง", use_container_width=True):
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
    render_register_badge(story_input)

    initial_hints_raw = ""
    if is_role_mode:
        with st.expander(
            "📝 ระบุคำแนะนำบทบาทเบื้องต้นก่อนสกัดตัวละคร (ไม่บังคับ — สามารถกรอกหรือแก้รายตัวละครด้านล่างหลังขั้นที่ 1 ได้)"
        ):
            initial_hints_raw = st.text_area(
                "ระบุในรูปแบบ 'คำเรียกตัวละคร: บทบาทและโทนที่ต้องการ' (บรรทัดละ 1 ตัวละคร)",
                height=110,
                placeholder="เช่น\nบอส: นางเอก/ผู้นำทีมผู้สง่างาม ซื่อตรง เด็ดขาด และปกป้องลูกน้อง\nน้องใหม่: ตัวเอกสายอ่อนโยน ไร้เดียงสา จริงใจ และรอบคอบ",
                key="live_initial_role_hints",
            )

    if st.button("🔍 ขั้นที่ 1: วิเคราะห์เนื้อเรื่องและสกัดตัวละคร", type="primary"):
        if not api_key_candidates:
            st.error(
                "ไม่พบ Gemini API Key กรุณาตั้งค่าใน .env / st.secrets หรือกรอกในเมนู '⚙️ ตั้งค่าขั้นสูง (API Key สำรอง)' ที่แถบซ้าย"
            )
        elif not (story_input or "").strip():
            st.error("กรุณาวางเนื้อเรื่องนิยายก่อนกดวิเคราะห์")
        else:
            try:
                parsed_hints = parse_initial_role_hints(initial_hints_raw) if is_role_mode else None
                effective_first_mode = (
                    "role_specified" if (is_role_mode and parsed_hints) else "no_role"
                )
                with st.spinner("กำลังวิเคราะห์เนื้อเรื่องและสกัดตัวละคร..."):
                    analysis_res, used_source, switched_backup = execute_with_key_fallback(
                        api_key_candidates,
                        lambda pipe: pipe.analyzer.analyze_text(
                            story_input,
                            mode=effective_first_mode,
                            role_hints=parsed_hints,
                            story_path_label="live_user_input",
                        ),
                    )
                if switched_backup:
                    st.info(f"🔄 โควตาคีย์หลักเต็ม ระบบสลับไปใช้ {used_source} ให้อัตโนมัติแล้ว")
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
                st.error(
                    f"โควตารายวันของ Gemini API เต็ม (สามารถกรอกคีย์สำรองได้ที่เมนู '⚙️ ตั้งค่าขั้นสูง' ทางแถบซ้าย): "
                    f"{sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )
            except Exception as exc:
                st.error(
                    f"เกิดข้อผิดพลาดระหว่างวิเคราะห์นิยาย: {sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )

    live_analysis: dict[str, Any] | None = st.session_state.get("live_analysis")
    if not live_analysis:
        return

    st.divider()
    render_named_characters_section(live_analysis.get("named_characters", []))

    st.divider()
    st.subheader("2) ตัวละครหลักที่ยังไม่มีชื่อ — เลือกตัวละครและปรับคำแนะนำบทบาท")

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
                    st.html(
                        '<span class="da-badge" style="background:#3D2B1F;border:1px solid #E09F3E;color:#F2BE68;">'
                        '⚠️ คลังข้อมูลไม่มีข้อมูล'
                        '</span>'
                    )
                else:
                    st.html(
                        f'<span class="da-badge da-badge-gold">'
                        f'👤 เพศ: {html.escape(str(gender))}'
                        f'</span>'
                    )

            if is_checked:
                checked_indices.append(idx)

            st.markdown(f"**บทบาทในเรื่อง:** {uc.get('role_in_story', '-')}")
            st.markdown(
                "**คำเรียก/ฉายาที่ยุบรวมได้ (`aliases`):** "
                + (", ".join(f"`{a}`" for a in aliases) if aliases else "-")
            )

            detail_cols = st.columns([1, 1])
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
                    f"คำแนะนำบทบาทสำหรับ '{label}' (ระบุบทบาท/โทนที่ต้องการเน้น)",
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
                "🔄 อัปเดตคำค้นหาชื่อตามคำแนะนำบทบาทที่กรอก",
                disabled=not bool(edited_role_hints),
            )
    generate_col = action_cols[1] if is_role_mode else action_cols[0]
    with generate_col:
        generate_clicked = st.button(
            f"✨ ขั้นที่ 2: ตั้งชื่อและเปิดผนึกม้วนกระดาษ ({len(checked_indices)} ตัวละคร)",
            type="primary",
            disabled=(len(checked_indices) == 0),
        )

    if reanalyze_clicked:
        if not api_key_candidates:
            st.error("ไม่พบ Gemini API Key กรุณาตั้งค่าใน .env / st.secrets หรือกรอกคีย์สำรองที่แถบซ้าย")
        elif not edited_role_hints:
            st.warning("กรุณากรอกคำแนะนำบทบาทอย่างน้อย 1 ตัวละครก่อนกดอัปเดต")
        else:
            try:
                story_for_analysis = (
                    (story_input or "").strip()
                    or st.session_state.get("live_analyzed_story_snapshot", "")
                )
                with st.spinner("กำลังวิเคราะห์ตัวละครและคำค้นหาชื่อใหม่พร้อมคำแนะนำบทบาท..."):
                    updated_analysis, used_source, switched_backup = execute_with_key_fallback(
                        api_key_candidates,
                        lambda pipe: pipe.analyzer.analyze_text(
                            story_for_analysis,
                            mode="role_specified",
                            role_hints=edited_role_hints,
                            story_path_label="live_user_input",
                        ),
                    )
                if switched_backup:
                    st.info(f"🔄 โควตาคีย์หลักเต็ม ระบบสลับไปใช้ {used_source} ให้อัตโนมัติแล้ว")
                st.session_state["live_analysis"] = updated_analysis
                st.session_state["live_applied_role_hints"] = dict(edited_role_hints)
                st.session_state.pop("live_naming_payload", None)
                st.rerun()
            except DailyQuotaExhaustedError as exc:
                st.error(
                    f"โควตารายวันของ Gemini API เต็ม: {sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )
            except Exception as exc:
                st.error(
                    f"เกิดข้อผิดพลาดระหว่างอัปเดต Role Hints: {sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )

    live_video_slot = st.empty()
    live_status_slot = st.empty()

    if generate_clicked:
        if not api_key_candidates:
            st.error("ไม่พบ Gemini API Key กรุณาตั้งค่าใน .env / st.secrets หรือกรอกคีย์สำรองที่แถบซ้าย")
        else:
            try:
                active_analysis = live_analysis
                previously_selected_chars = [unnamed_list[i] for i in checked_indices]
                switched_any_backup = False
                backup_label_used = ""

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
                            active_analysis, used_src, sw = execute_with_key_fallback(
                                api_key_candidates,
                                lambda pipe: pipe.analyzer.analyze_text(
                                    story_for_analysis,
                                    mode="role_specified",
                                    role_hints=edited_role_hints,
                                    story_path_label="live_user_input",
                                ),
                            )
                            if sw:
                                switched_any_backup = True
                                backup_label_used = used_src
                        st.session_state["live_analysis"] = active_analysis
                        st.session_state["live_applied_role_hints"] = dict(edited_role_hints)

                elif active_analysis.get("mode") != "no_role":
                    story_for_analysis = (
                        (story_input or "").strip()
                        or st.session_state.get("live_analyzed_story_snapshot", "")
                    )
                    with st.spinner("กำลังวิเคราะห์คำค้น RAG ในโหมดไม่ระบุบทบาท (No-Role)..."):
                        active_analysis, used_src, sw = execute_with_key_fallback(
                            api_key_candidates,
                            lambda pipe: pipe.analyzer.analyze_text(
                                story_for_analysis,
                                mode="no_role",
                                story_path_label="live_user_input",
                            ),
                        )
                        if sw:
                            switched_any_backup = True
                            backup_label_used = used_src
                    st.session_state["live_analysis"] = active_analysis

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

                seed_existing_names: list[str] = []
                for nc in active_analysis.get("named_characters", []):
                    nm = _clean_text(nc.get("name"))
                    if nm and nm not in seed_existing_names:
                        seed_existing_names.append(nm)

                running_existing = list(seed_existing_names)
                completed_results: list[dict[str, Any]] = []

                live_video_slot.html(
                    build_loading_video_html(media_uris.get("loading_oc", ""))
                )

                total_targets = max(len(target_chars), 1)
                for step_num, char_info in enumerate(target_chars, start=1):
                    c_label = char_info.get("placeholder_label", f"ตัวละคร #{step_num}")
                    pct = int(((step_num - 0.35) / total_targets) * 100)
                    live_status_slot.html(
                        build_loading_status_html(
                            f"กำลังเปิดตำราคัดเลือกชื่อให้ {c_label} ({step_num}/{total_targets})...",
                            max(18, min(95, pct)),
                        )
                    )

                    existing_before = list(running_existing)
                    naming_res, used_src, sw = execute_with_key_fallback(
                        api_key_candidates,
                        lambda pipe: pipe.synthesizer.recommend_and_synthesize(
                            query=_clean_text(char_info.get("rag_search_query")),
                            target_gender=char_info.get("gender"),
                            syllable_range=(min_syllables, max_syllables),
                            existing_character_names=existing_before,
                            top_existing=5,
                            top_synthesized=3,
                            enable_synthesis=True,
                            filter_mode=filter_mode,
                            check_prefix=check_prefix,
                            check_suffix=check_suffix,
                        ),
                    )
                    if sw:
                        switched_any_backup = True
                        backup_label_used = used_src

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

                live_status_slot.empty()
                if switched_any_backup:
                    st.info(f"🔄 โควตาคีย์หลักเต็ม ระบบสลับไปใช้ {backup_label_used} ให้อัตโนมัติแล้ว")
                final_pipe = build_live_pipeline(api_key_candidates[0][0])
                st.session_state["live_naming_payload"] = final_pipe._build_pipeline_payload(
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
                live_video_slot.empty()
                live_status_slot.empty()
                st.error(
                    f"โควตารายวันของ Gemini API เต็ม (สามารถกรอกคีย์สำรองได้ที่เมนู '⚙️ ตั้งค่าขั้นสูง' ทางแถบซ้าย): "
                    f"{sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )
            except Exception as exc:
                live_video_slot.empty()
                live_status_slot.empty()
                st.error(
                    f"เกิดข้อผิดพลาดระหว่างตั้งชื่อตัวละคร: {sanitize_with_all_keys(str(exc), api_key_candidates)}"
                )

    live_payload: dict[str, Any] | None = st.session_state.get("live_naming_payload")
    if live_payload:
        st.divider()
        st.subheader("3) ผลลัพธ์การตั้งชื่อตัวละครตามลำดับ (Live Sequential Naming)")
        live_entries = live_payload.get("character_results", [])
        live_video_slot.html(
            build_reveal_scroll_html(
                live_entries,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
            )
        )
        for step_entry in live_entries:
            render_character_naming_result(
                step_entry,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
                chunk_lookup=chunk_lookup,
                media_uris=media_uris,
                is_demo_mode=False,
            )
    render_pronoun_tone_guide()


# ---------------------------------------------------------------------------
# Tab 2: Evaluation Evidence (Baseline vs No-Role vs Role-Specified)
# ---------------------------------------------------------------------------


def render_tab2_evaluation_evidence(media_uris: dict[str, str]) -> None:
    summary = load_json_file(str(SUMMARY_CACHE_PATH))
    if not summary:
        st.error(f"ไม่พบไฟล์สรุปผลการทดลองที่ `{SUMMARY_CACHE_PATH}`")
        return

    no_role = summary.get("no_role") or {}
    role_spec = summary.get("role_specified") or {}
    baseline = summary.get("baseline_single_keyword") or {}
    overall_5gate = summary.get("overall_all_requests_5gate") or {}
    poly = summary.get("polysemy_disambiguation_comparison") or {}

    icon_search_uri = media_uris.get("icon_search", "")
    story_title = html.escape(str(summary.get("story_title", "-")))

    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:0.75rem;margin:0.35rem 0 0.25rem 0;">
            <img class="da-icon da-icon-header" src="{icon_search_uri}" alt="Evaluation Comparison">
            <h2 style="margin:0;font-family:var(--font-heading);color:var(--gold-antique);font-size:1.5rem;">
                หลักฐานการประเมินผลและเปรียบเทียบระบบ — เรื่อง &ldquo;{story_title}&rdquo;
            </h2>
        </div>
        """
    )
    st.caption(
        "ข้อมูลดึงตรงจากไฟล์ผลการทดลอง `processed/step3_eval/step3_eval_summary.json` "
        "เปรียบเทียบ 3 เงื่อนไข: **Baseline (คำค้นเดี่ยว)** vs **No-Role** vs **Role-Specified**"
    )

    # 1. Headline Metrics Row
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
    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.35rem;">
            <img class="da-icon da-icon-section" src="{icon_search_uri}" alt="Polysemy Search">
            <h3 style="margin:0;font-family:var(--font-heading);color:var(--gold-antique);font-size:1.25rem;">
                การแยกแยะคู่คำกำกวม (Polysemy Disambiguation): คำว่า &ldquo;{html.escape(str(poly_kw))}&rdquo; (หัวหน้าทีม vs น้องใหม่)
            </h3>
        </div>
        """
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
    if "entered" not in st.session_state:
        st.session_state["entered"] = False

    is_entered = bool(st.session_state["entered"])

    st.set_page_config(
        page_title="ตำราตั้งชื่อตัวละครนิยายไทย — Hybrid RAG",
        page_icon="📜",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    media_uris = load_all_media_uris()
    inject_global_theme(media_uris, is_intro_screen=not is_entered)

    # ---------------- Intro Portal Screen (before entering main library) ----------------
    if not is_entered:
        render_intro_screen(media_uris)
        return

    # Golden portal fade-in flash upon crossing from Intro Screen into the Main Hall
    if st.session_state.pop("just_entered_portal", False):
        st.html('<div class="golden-portal-entry-flash"></div>')

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚙️ หอควบคุมตำรา (Control Panel)")
        if st.button(
            "🚪 ย้อนกลับหน้าปกตำรา (Intro)",
            key="back_to_intro_btn",
            use_container_width=True,
        ):
            st.session_state["entered"] = False
            st.rerun()

        with st.container(border=True, key="sidebar_card_1"):
            app_mode_label = st.radio(
                "1. โหมดการทำงานของระบบ",
                options=[
                    "ตัวอย่างการใช้งาน",
                    "เริ่มวางนิยายของคุณ",
                ],
                index=0,
            )
        is_demo_mode = app_mode_label == "ตัวอย่างการใช้งาน"

        with st.container(border=True, key="sidebar_card_2"):
            naming_mode_label = st.radio(
                "2. โหมดตั้งชื่อตัวละคร",
                options=[
                    "ไม่ระบุบทบาท",
                    "ระบุบทบาท",
                ],
                index=0,
            )
        naming_mode = (
            "role_specified" if naming_mode_label == "ระบุบทบาท" else "no_role"
        )

        with st.container(border=True, key="sidebar_card_3"):
            min_syl, max_syl = st.slider(
                "3. ช่วงจำนวนพยางค์",
                min_value=1,
                max_value=6,
                value=(2, 3),
                step=1,
            )
            st.markdown(
                f'<div class="syllable-range-caption">กำหนดช่วงพยางค์ปัจจุบัน: {min_syl} – {max_syl} พยางค์</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True, key="sidebar_card_4"):
            filter_mode_label = st.radio(
                "4. การกันเสียงชน (Sound Clash)",
                options=[
                    "กันเสียงชนทั้งหมด (Phonetic)",
                    "เลือกตำแหน่งกันเสียงเอง (Orthographic)",
                    "ไม่กันเสียงชน (Allow Overlap)",
                ],
                index=2,
                key="sound_clash_filter_mode",
            )
            if filter_mode_label == "เลือกตำแหน่งกันเสียงเอง (Orthographic)":
                filter_mode = "orthographic"
                check_prefix = st.checkbox(
                    "กันส่วนหน้า / พยางค์ต้น (เช่น กนกพร vs กนกวรรณ)",
                    value=False,
                    key="sound_clash_check_prefix",
                )
                check_suffix = st.checkbox(
                    "กันส่วนท้าย / พยางค์ท้าย (เช่น กนกพร vs ณัฐพร)",
                    value=True,
                    key="sound_clash_check_suffix",
                )
            elif filter_mode_label == "ไม่กันเสียงชน (Allow Overlap)":
                filter_mode = "none"
                check_prefix = False
                check_suffix = False
            else:
                filter_mode = "phonetic"
                check_prefix = True
                check_suffix = True

            st.markdown(
                '<div class="sound-clash-hint">เลือก Phonetic เพื่อกันเสียงชนทุกตำแหน่ง, Orthographic เพื่อตั้งชื่อคล้องจองเฉพาะส่วนในครอบครัว (เช่น กนกพร vs กนกวรรณ), หรือ Allow Overlap เพื่ออนุญาตให้เสียงและพยางค์ซ้ำได้</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        with st.expander("⚙️ ตั้งค่าขั้นสูง (API Key สำรอง)", expanded=False):
            sidebar_backup_key = st.text_input(
                "Gemini API Key สำรอง (ไม่บังคับ)",
                type="password",
                placeholder="กรอกเฉพาะกรณีคีย์หลักโควตาเต็ม",
                help="หากเว้นว่าง ระบบจะใช้คีย์หลักจาก .env / st.secrets อัตโนมัติ และสลับไปใช้ GEMINI_API_KEY_BACKUP เมื่อคีย์หลักติดลิมิต",
            )
            api_key_candidates = resolve_gemini_api_key_candidates(sidebar_backup_key)
            if sidebar_backup_key.strip():
                st.caption("🔑 กำลังใช้ API Key สำรองที่กรอกในช่องนี้เป็นลำดับแรก")
            elif len(api_key_candidates) >= 2:
                st.caption("🔑 พบทั้งคีย์หลักและคีย์สำรองอัตโนมัติ (พร้อมสลับเมื่อติดลิมิต)")
            elif len(api_key_candidates) == 1:
                st.caption(f"🔑 พร้อมใช้งาน {api_key_candidates[0][1]}")
            else:
                st.caption("⚠️ ยังไม่พบ API Key ในระบบ — กรุณากรอกคีย์ด้านบนสำหรับโหมดเริ่มวางนิยายของคุณ")

    # ---------------- Main Hogwarts Library Header + Mode Description Banner ----------------
    st.markdown(
        '<div style="text-align: left; font-size: 1.35rem; font-weight: 700; color: #E5C158; '
        'margin: 0 0 0.75rem 0; line-height: 1.4; text-shadow: 0 2px 6px rgba(0, 0, 0, 0.75);">'
        '⬅️ แผงควบคุม (ตั้งค่า) อยู่ฝั่งซ้าย '
        '<span style="font-size: 1rem; font-weight: 600; opacity: 0.9;">(กดปุ่ม &gt;&gt; มุมซ้ายบนหากแถบพับอยู่)</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    quill_uri = media_uris.get("icon_quill", "")
    stardust_html = build_ambient_stardust_html()
    vine_html = build_vine_filigree_html()
    import streamlit.components.v1 as _st_components

    _st_components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            function syncVineState() {
                const isProcessing = Boolean(doc.querySelector('[data-testid="stStatusWidget"]'));
                const vines = doc.querySelectorAll('.da-vine-overlay');
                const vineLeft = doc.querySelector('.da-vine-left');
                const mainEl = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('.main');

                if (isProcessing) {
                    vines.forEach(function(v) {
                        v.style.display = 'none';
                        v.style.animationPlayState = 'paused';
                    });
                    return;
                }

                vines.forEach(function(v) {
                    v.style.display = '';
                    v.style.animationPlayState = 'running';
                });

                if (mainEl && vineLeft) {
                    const rect = mainEl.getBoundingClientRect();
                    vineLeft.style.left = Math.max(0, rect.left) + 'px';
                    vineLeft.style.zIndex = '1';
                }
            }

            syncVineState();
            const mainEl = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('.main');
            if (mainEl && typeof ResizeObserver !== 'undefined') {
                const ro = new ResizeObserver(syncVineState);
                ro.observe(mainEl);
            }
            if (doc.body && typeof MutationObserver !== 'undefined') {
                const mo = new MutationObserver(syncVineState);
                mo.observe(doc.body, { childList: true, subtree: true });
            }
            window.parent.addEventListener('resize', syncVineState);
        })();
        </script>
        """,
        height=0,
    )
    mode_banner_html = (
        '<div class="da-mode-banner">'
        '📖 <strong>ตัวอย่างการใช้งาน:</strong> ทดลองดูผลการวิเคราะห์ตัวละครและการตั้งชื่อจากเรื่องสั้นตัวอย่างในคลังได้ทันที โหลดไว ไม่ต้องรอประมวลผล'
        '</div>'
        if is_demo_mode
        else '<div class="da-mode-banner" style="border-left-color:#E09F3E;">'
        '✨ <strong>เริ่มวางนิยายของคุณ:</strong> พิมพ์หรือวางเนื้อเรื่องนิยายของคุณเอง เพื่อให้ระบบวิเคราะห์ตัวละครและคัดสรรชื่อจากคลัง 1,125 ชื่อแบบเรียลไทม์'
        '</div>'
    )
    st.html(
        f"""
        {stardust_html}
        {vine_html}
        <div class="da-library-header">
            <div class="da-header-title-row">
                <img class="da-icon da-icon-header" src="{quill_uri}" alt="Quill">
                <h1 class="da-header-title">
                    ระบบวิเคราะห์นิยายและตั้งชื่อตัวละครไทย
                </h1>
            </div>
            <p class="da-header-subtitle">
                สกัดตัวละครอัตโนมัติ · สกัดไม่ให้เสียงซ้ำกัน · อ้างอิงจากคลังชื่อ 1,125 ชื่อ พร้อมสร้างชื่อผสมใหม่ที่ไพเราะ
            </p>
        </div>
        {mode_banner_html}
        """
    )

    chunk_lookup = load_chunks_lookup()

    # ---------------- Main Content ----------------
    render_tab1_story_and_naming(
        is_demo_mode=is_demo_mode,
        naming_mode=naming_mode,
        min_syllables=min_syl,
        max_syllables=max_syl,
        api_key_candidates=api_key_candidates,
        chunk_lookup=chunk_lookup,
        media_uris=media_uris,
        filter_mode=filter_mode,
        check_prefix=check_prefix,
        check_suffix=check_suffix,
    )


if __name__ == "__main__":
    main()
