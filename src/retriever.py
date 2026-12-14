"""Hybrid RAG retriever (BM25 + Gemini Vector Embedding + RRF) with Refusal Guardrail.

Key guarantees:
- Shares the exact PyThaiNLP (engine='newmm') tokenizer and stopword filter used during indexing.
- Supports retrieval modes: 'bm25', 'vector', and 'hybrid' (Reciprocal Rank Fusion).
- Always computes and returns raw_cosine_score and bm25_score for each candidate.
- Refusal Guardrail evaluates max(raw_cosine_score) BEFORE RRF (never using RRF score).
- Integrates optional linguistic filtering (syllable range, 3-layer sound clash, tiered gender).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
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

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pythainlp.tokenize import word_tokenize
from pythainlp.util import normalize
from rank_bm25 import BM25Okapi

from src.linguistic_filter import (
    apply_tiered_gender_filter,
    filter_by_syllables,
    filter_sound_clash,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
DEFAULT_CHUNKS_PATH = PROCESSED_DIR / "names_chunks.json"
DEFAULT_BM25_PATH = PROCESSED_DIR / "bm25_corpus.json"
DEFAULT_EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"
DEFAULT_META_PATH = PROCESSED_DIR / "index_meta.json"

TOKENIZER_ENGINE = "newmm"

# Curated basic Thai stopwords for name-meaning retrieval.
# Deliberately excludes semantic words (e.g., ยิ่งใหญ่, สูงส่ง, ไม่, ดี, งาม)
# that appear in PyThaiNLP's full stopword list so meaning queries retain nuance.
BASIC_THAI_STOPWORDS: frozenset[str] = frozenset(
    {
        "ผู้",
        "ที่",
        "อัน",
        "แห่ง",
        "ด้วย",
        "ใน",
        "ของ",
        "และ",
        "หรือ",
        "ซึ่ง",
        "กับ",
        "จาก",
        "โดย",
        "เป็น",
        "มี",
        "ความ",
        "การ",
        "อย่าง",
        "เป็นที่",
        "ได้",
        "ได้รับ",
        "ให้",
        "สิ่ง",
        "ทั้ง",
        "ทั้งหลาย",
        "มา",
        "ไป",
        "อยู่",
        "แล้ว",
        "เพื่อ",
        "บน",
        "แก่",
        "ต่อ",
        "ตาม",
        "ว่า",
        "เช่น",
        "คือ",
        "ก็",
        "แต่",
        "ยัง",
        "จึง",
        "อีก",
        "ดุจ",
        "ดั่ง",
        "ดัง",
        "เหมือน",
        "เสมือน",
        "ราว",
        "ราวกับ",
        "ประดุจ",
        "นัก",
        "คน",
        "จะ",
        "นี้",
        "นั้น",
        "เหล่า",
    }
)

PUNCT_OR_SPACE_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)

# Default refusal guardrail threshold on raw cosine similarity (before RRF).
# Calibrated against gemini-embedding-001 (RETRIEVAL_QUERY vs RETRIEVAL_DOCUMENT).
DEFAULT_MIN_COSINE_THRESHOLD = 0.65
DEFAULT_RRF_K = 60


def tokenize_thai_meaning(text: str | None) -> list[str]:
    """Tokenize Thai name meaning or query using PyThaiNLP newmm + basic stopword removal.

    Used identically during both offline BM25 indexing and online retrieval.
    """
    if not text:
        return []
    cleaned = normalize(str(text).strip())
    if not cleaned:
        return []
    raw_tokens = word_tokenize(cleaned, engine=TOKENIZER_ENGINE, keep_whitespace=False)
    cleaned_tokens = [
        t.strip() for t in raw_tokens if t.strip() and not PUNCT_OR_SPACE_RE.match(t)
    ]
    filtered = [t for t in cleaned_tokens if t not in BASIC_THAI_STOPWORDS]
    # Keep non-empty fallback if a short text consists solely of basic stopwords
    return filtered if filtered else cleaned_tokens


def l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Return unit-L2-normalized float32 vector."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


@dataclass
class RetrievalResponse:
    """Structured output of HybridNameRetriever.search()."""

    query: str
    mode: str
    query_tokens: list[str]
    max_raw_cosine_score: float
    min_cosine_threshold: float
    is_low_confidence: bool
    guardrail_message: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    diagnostic_top_results: list[dict[str, Any]] = field(default_factory=list)
    sound_clash_rejected_log: list[dict[str, Any]] = field(default_factory=list)
    syllable_rejected_log: list[dict[str, Any]] = field(default_factory=list)


class HybridNameRetriever:
    """Hybrid BM25 + Gemini Vector Retriever with Refusal Guardrail and Linguistic Filters."""

    def __init__(
        self,
        chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
        bm25_path: Path | str = DEFAULT_BM25_PATH,
        embeddings_path: Path | str = DEFAULT_EMBEDDINGS_PATH,
        meta_path: Path | str = DEFAULT_META_PATH,
        min_cosine_threshold: float = DEFAULT_MIN_COSINE_THRESHOLD,
        rrf_k: int = DEFAULT_RRF_K,
        api_key: str | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")

        self.chunks_path = Path(chunks_path)
        self.bm25_path = Path(bm25_path)
        self.embeddings_path = Path(embeddings_path)
        self.meta_path = Path(meta_path)
        self.min_cosine_threshold = float(min_cosine_threshold)
        self.rrf_k = int(rrf_k)

        with self.chunks_path.open("r", encoding="utf-8") as f:
            self.chunks: list[dict[str, Any]] = json.load(f)

        with self.bm25_path.open("r", encoding="utf-8") as f:
            bm25_payload = json.load(f)

        with self.meta_path.open("r", encoding="utf-8") as f:
            self.index_meta: dict[str, Any] = json.load(f)

        self.embeddings: np.ndarray = np.load(self.embeddings_path).astype(np.float32)

        # Verify strict alignment across chunks, BM25 corpus, embeddings, and index_meta.
        chunk_ids = [c["chunk_id"] for c in self.chunks]
        meta_ids = self.index_meta.get("chunk_ids", [])
        bm25_docs = bm25_payload.get("documents", [])
        bm25_ids = [d["chunk_id"] for d in bm25_docs]

        if not (len(chunk_ids) == len(meta_ids) == len(bm25_ids) == self.embeddings.shape[0]):
            raise ValueError(
                "Index alignment error: row counts differ across chunks, metadata, BM25, and embeddings."
            )
        if chunk_ids != meta_ids or chunk_ids != bm25_ids:
            raise ValueError(
                "Index alignment error: chunk_id ordering mismatch across artifacts."
            )

        self.tokenized_corpus: list[list[str]] = [d["tokens"] for d in bm25_docs]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.name_lookup: dict[str, dict[str, Any]] = {
            c["name"]: c for c in self.chunks
        }

        self.embedding_model: str = self.index_meta.get(
            "embedding_model", "gemini-embedding-001"
        )
        self.query_task_type: str = self.index_meta.get(
            "query_task_type", "RETRIEVAL_QUERY"
        )
        self.embedding_dim: int = int(
            self.index_meta.get("embedding_dim", self.embeddings.shape[1])
        )

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        self._client: genai.Client | None = (
            genai.Client(api_key=resolved_key) if resolved_key else None
        )
        self._query_embedding_cache: dict[str, np.ndarray] = {}

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a user query using Gemini Embedding API (cached per session)."""
        cache_key = normalize(query.strip())
        if cache_key in self._query_embedding_cache:
            return self._query_embedding_cache[cache_key]

        if self._client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env to run vector/hybrid retrieval."
            )

        config = types.EmbedContentConfig(task_type=self.query_task_type)
        response = self._client.models.embed_content(
            model=self.embedding_model,
            contents=cache_key,
            config=config,
        )
        raw_values = response.embeddings[0].values
        vec = l2_normalize_vector(np.array(raw_values, dtype=np.float32))
        if vec.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dim ({vec.shape[0]}) != index dim ({self.embeddings.shape[1]})."
            )
        self._query_embedding_cache[cache_key] = vec
        return vec

    def _compute_scores(
        self, query: str
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        """Compute BM25 scores, raw cosine scores, and Hybrid RRF scores for all documents."""
        query_tokens = tokenize_thai_meaning(query)
        if query_tokens:
            bm25_scores = np.asarray(
                self.bm25.get_scores(query_tokens), dtype=np.float64
            )
        else:
            bm25_scores = np.zeros(len(self.chunks), dtype=np.float64)

        query_vec = self._embed_query(query)
        # Embeddings and query_vec are unit L2-normalized, so dot product == exact cosine similarity.
        cosine_scores = (self.embeddings @ query_vec).astype(np.float64)

        # Compute RRF: rank vector over all docs, rank BM25 only for docs with bm25_score > 0
        # so zero-overlap docs do not gain arbitrary tie-broken rank boosts.
        n_docs = len(self.chunks)
        rrf_scores = np.zeros(n_docs, dtype=np.float64)

        vector_order = np.argsort(-cosine_scores, kind="mergesort")
        for rank, idx in enumerate(vector_order, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        bm25_positive_indices = np.where(bm25_scores > 0.0)[0]
        if bm25_positive_indices.size > 0:
            sorted_pos = bm25_positive_indices[
                np.argsort(-bm25_scores[bm25_positive_indices], kind="mergesort")
            ]
            for rank, idx in enumerate(sorted_pos, start=1):
                rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        return query_tokens, bm25_scores, cosine_scores, rrf_scores

    def _build_candidate_dict(
        self,
        idx: int,
        mode: str,
        bm25_score: float,
        raw_cosine_score: float,
        rrf_score: float,
        bm25_rank: int | None,
        vector_rank: int,
    ) -> dict[str, Any]:
        chunk = self.chunks[idx]
        if mode == "bm25":
            primary_score = bm25_score
        elif mode == "vector":
            primary_score = raw_cosine_score
        else:
            primary_score = rrf_score

        return {
            "chunk_id": chunk["chunk_id"],
            "name": chunk["name"],
            "meaning": chunk["meaning"],
            "pronunciation": chunk["pronunciation"],
            "syllable_count": chunk["syllable_count"],
            "gender": chunk["gender"],
            "soundex": chunk["soundex"],
            "roman": chunk.get("roman"),
            "numerology": chunk.get("numerology"),
            "raw_cosine_score": round(float(raw_cosine_score), 6),
            "bm25_score": round(float(bm25_score), 6),
            "rrf_score": round(float(rrf_score), 6),
            "score": round(float(primary_score), 6),
            "bm25_rank": bm25_rank,
            "vector_rank": vector_rank,
        }

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 5,
        target_gender: str | None = None,
        existing_names: list[str] | None = None,
        min_syllables: int | None = None,
        max_syllables: int | None = None,
        min_cosine_threshold: float | None = None,
        candidate_pool_size: int = 60,
        check_prefix: bool = True,
        check_middle: bool = True,
        check_suffix: bool = True,
    ) -> RetrievalResponse:
        """Search name meanings with BM25, Vector, or Hybrid RRF + Guardrail + Linguistic Filters.

        Order of operations:
        1. Compute raw BM25 scores and raw cosine similarity scores.
        2. Refusal Guardrail: check max(raw_cosine_score) BEFORE RRF.
           If below threshold, return is_low_confidence=True with limitation notice.
        3. Rank candidates by selected mode ('bm25', 'vector', or 'hybrid' RRF).
        4. Apply Syllable Filter and 3-Layer Sound Clash Filter (recording rejected_log).
        5. Apply Tiered Gender Filter (soft prioritization within the relevant candidate pool).
        6. Return top_k results.
        """
        mode_norm = mode.strip().lower()
        if mode_norm not in ("bm25", "vector", "hybrid"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose 'bm25', 'vector', or 'hybrid'.")

        threshold = (
            self.min_cosine_threshold
            if min_cosine_threshold is None
            else float(min_cosine_threshold)
        )

        query_tokens, bm25_scores, cosine_scores, rrf_scores = self._compute_scores(query)
        max_raw_cosine = float(np.max(cosine_scores))

        # Precompute rank maps for transparent diagnostics.
        vector_order = np.argsort(-cosine_scores, kind="mergesort")
        vector_rank_map = {int(idx): rank for rank, idx in enumerate(vector_order, start=1)}

        bm25_positive = np.where(bm25_scores > 0.0)[0]
        bm25_rank_map: dict[int, int] = {}
        if bm25_positive.size > 0:
            bm25_pos_order = bm25_positive[
                np.argsort(-bm25_scores[bm25_positive], kind="mergesort")
            ]
            bm25_rank_map = {
                int(idx): rank for rank, idx in enumerate(bm25_pos_order, start=1)
            }

        # Step 2: Refusal Guardrail BEFORE RRF (strictly using max raw cosine similarity).
        if max_raw_cosine < threshold:
            diag_top = [
                self._build_candidate_dict(
                    int(idx),
                    mode="vector",
                    bm25_score=float(bm25_scores[idx]),
                    raw_cosine_score=float(cosine_scores[idx]),
                    rrf_score=float(rrf_scores[idx]),
                    bm25_rank=bm25_rank_map.get(int(idx)),
                    vector_rank=vector_rank_map[int(idx)],
                )
                for idx in vector_order[:top_k]
            ]
            msg = (
                f"ไม่พบชื่อที่มีความหมายสอดคล้องเพียงพอในคลังข้อมูล "
                f"(max raw_cosine_score = {max_raw_cosine:.4f} < เกณฑ์ {threshold:.2f}) "
                f"เนื่องจากคลังชื่อนี้รวบรวมเฉพาะชื่อมงคลและความหมายเชิงบวก "
                f"จึงไม่รองรับคำค้นด้านลบหรือความหมายที่อยู่นอกขอบเขตคลังข้อมูล"
            )
            return RetrievalResponse(
                query=query,
                mode=mode_norm,
                query_tokens=query_tokens,
                max_raw_cosine_score=round(max_raw_cosine, 6),
                min_cosine_threshold=threshold,
                is_low_confidence=True,
                guardrail_message=msg,
                results=[],
                diagnostic_top_results=diag_top,
            )

        # Step 3: Rank candidates according to selected mode.
        if mode_norm == "bm25":
            # Sort primarily by BM25 descending, tie-breaking by raw cosine similarity.
            ranked_indices = sorted(
                range(len(self.chunks)),
                key=lambda i: (bm25_scores[i], cosine_scores[i]),
                reverse=True,
            )
        elif mode_norm == "vector":
            ranked_indices = [int(i) for i in vector_order]
        else:
            # Hybrid RRF (tie-break by raw cosine similarity)
            ranked_indices = sorted(
                range(len(self.chunks)),
                key=lambda i: (rrf_scores[i], cosine_scores[i]),
                reverse=True,
            )

        # Determine pool size before linguistic filters and soft gender tiering.
        has_filters = bool(
            target_gender
            or existing_names
            or min_syllables is not None
            or max_syllables is not None
        )
        pool_size = max(top_k, candidate_pool_size) if has_filters else top_k

        candidates = [
            self._build_candidate_dict(
                idx,
                mode=mode_norm,
                bm25_score=float(bm25_scores[idx]),
                raw_cosine_score=float(cosine_scores[idx]),
                rrf_score=float(rrf_scores[idx]),
                bm25_rank=bm25_rank_map.get(idx),
                vector_rank=vector_rank_map[idx],
            )
            for idx in ranked_indices[:pool_size]
        ]

        # Step 4: Syllable Filter & 3-Layer Sound Clash Filter
        candidates, syllable_rejected = filter_by_syllables(
            candidates,
            min_syllables=min_syllables,
            max_syllables=max_syllables,
        )
        candidates, sound_clash_rejected = filter_sound_clash(
            candidates,
            existing_names=existing_names,
            name_lookup=self.name_lookup,
            check_prefix=check_prefix,
            check_middle=check_middle,
            check_suffix=check_suffix,
        )

        # Step 5: Soft Tiered Gender Filter (within relevant pool)
        candidates = apply_tiered_gender_filter(
            candidates,
            target_gender=target_gender,
        )

        # Fallback expansion if hard filters (syllable/sound clash) leave fewer than top_k
        if len(candidates) < top_k and pool_size < len(self.chunks):
            extra_candidates = [
                self._build_candidate_dict(
                    idx,
                    mode=mode_norm,
                    bm25_score=float(bm25_scores[idx]),
                    raw_cosine_score=float(cosine_scores[idx]),
                    rrf_score=float(rrf_scores[idx]),
                    bm25_rank=bm25_rank_map.get(idx),
                    vector_rank=vector_rank_map[idx],
                )
                for idx in ranked_indices[pool_size:]
            ]
            extra_candidates, extra_syl_rej = filter_by_syllables(
                extra_candidates,
                min_syllables=min_syllables,
                max_syllables=max_syllables,
            )
            extra_candidates, extra_sc_rej = filter_sound_clash(
                extra_candidates,
                existing_names=existing_names,
                name_lookup=self.name_lookup,
                check_prefix=check_prefix,
                check_middle=check_middle,
                check_suffix=check_suffix,
            )
            extra_candidates = apply_tiered_gender_filter(
                extra_candidates,
                target_gender=target_gender,
            )
            syllable_rejected.extend(extra_syl_rej)
            sound_clash_rejected.extend(extra_sc_rej)
            candidates.extend(extra_candidates)

        return RetrievalResponse(
            query=query,
            mode=mode_norm,
            query_tokens=query_tokens,
            max_raw_cosine_score=round(max_raw_cosine, 6),
            min_cosine_threshold=threshold,
            is_low_confidence=False,
            guardrail_message=None,
            results=candidates[:top_k],
            diagnostic_top_results=[],
            sound_clash_rejected_log=sound_clash_rejected,
            syllable_rejected_log=syllable_rejected,
        )
