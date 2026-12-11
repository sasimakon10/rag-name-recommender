"""Build Hybrid RAG search index (BM25 + Gemini Vector Embeddings) from processed/names_chunks.json.

Step 2.1:
- Reads processed/names_chunks.json (read-only; never modifies raw/ or names_chunks.json).
- Indexes ONLY the "meaning" field (excluding "ชื่อ:" and "เพศ:" labels).
- BM25: Tokenizes with PyThaiNLP word_tokenize(engine="newmm") + removes whitespace/punctuation/basic stopwords,
  saving tokenized corpus to processed/bm25_corpus.json.
- Vector Embedding: Reads GEMINI_API_KEY from .env, calls Gemini Embedding API in batches with:
  - unique-meaning deduplication (1,065 unique meanings out of 1,125 chunks),
  - per-batch resumable checkpointing (never loses completed vectors on quota/network stop),
  - per-minute rate-limit aware retry, and immediate stop (no waiting) on daily quota exhaustion.
  L2-normalizes to float32 and saves processed/embeddings.npy + processed/index_meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import (
    BASIC_THAI_STOPWORDS,
    TOKENIZER_ENGINE,
    tokenize_thai_meaning,
)

PROCESSED_DIR = PROJECT_ROOT / "processed"
CHUNKS_PATH = PROCESSED_DIR / "names_chunks.json"
BM25_CORPUS_PATH = PROCESSED_DIR / "bm25_corpus.json"
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"
INDEX_META_PATH = PROCESSED_DIR / "index_meta.json"

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"
DEFAULT_BATCH_SIZE = 100
BATCH_DELAY_SECONDS = 1.0
MAX_RETRIES = 10
MAX_RPM_WAIT_SECONDS = 180.0

RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'", re.IGNORECASE)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Gemini API daily quota is reached so the script stops immediately."""


def _checkpoint_paths(model: str) -> tuple[Path, Path]:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    return (
        PROCESSED_DIR / f".checkpoint_{safe_model}.npy",
        PROCESSED_DIR / f".checkpoint_{safe_model}.json",
    )


def _load_checkpoint(
    model: str, expected_unique_meanings: list[str]
) -> list[list[float]]:
    npy_path, meta_path = _checkpoint_paths(model)
    if not (npy_path.exists() and meta_path.exists()):
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if (
        meta.get("model") != model
        or meta.get("task_type") != DOCUMENT_TASK_TYPE
        or meta.get("unique_meanings") != expected_unique_meanings
    ):
        return []
    arr = np.load(npy_path)
    completed = int(meta.get("completed_count", 0))
    if arr.shape[0] != completed or completed <= 0:
        return []
    print(
        f"Resuming from checkpoint ({npy_path.relative_to(PROJECT_ROOT)}): "
        f"{completed}/{len(expected_unique_meanings)} unique meanings already embedded for '{model}'.",
        flush=True,
    )
    return arr.tolist()


def _save_checkpoint(
    model: str, unique_meanings: list[str], vectors: list[list[float]]
) -> Path:
    npy_path, meta_path = _checkpoint_paths(model)
    np.save(npy_path, np.asarray(vectors, dtype=np.float32))
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model,
                "task_type": DOCUMENT_TASK_TYPE,
                "completed_count": len(vectors),
                "total_unique": len(unique_meanings),
                "embedding_dim": len(vectors[0]) if vectors else None,
                "unique_meanings": unique_meanings,
            },
            f,
            ensure_ascii=False,
        )
    return npy_path


def _cleanup_checkpoint(model: str) -> None:
    for path in _checkpoint_paths(model):
        if path.exists():
            path.unlink()


def _extract_retry_delay(exc_text: str, attempt: int) -> float:
    """Extract server-suggested retry delay from Gemini 429 errors, with safe buffer."""
    match = RETRY_IN_RE.search(exc_text) or RETRY_DELAY_RE.search(exc_text)
    if match:
        return float(match.group(1)) + 2.0
    if "429" in exc_text or "RESOURCE_EXHAUSTED" in exc_text:
        return 62.0
    return min(2.0 ** attempt, 30.0)


def _is_daily_quota_error(exc_text: str, wait_sec: float) -> bool:
    lower = exc_text.lower()
    return (
        "perday" in lower
        or "per day" in lower
        or "daily" in lower
        or wait_sec > MAX_RPM_WAIT_SECONDS
    )


def embed_batch_with_retry(
    client: genai.Client,
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    task_type: str = DOCUMENT_TASK_TYPE,
) -> list[list[float]]:
    """Call Gemini embed_content for a batch of texts with RPM-aware retries.

    Immediately raises DailyQuotaExhaustedError (without waiting) on RPD exhaustion.
    """
    config = types.EmbedContentConfig(task_type=task_type)
    # Wrap each text as an explicit Content object so multimodal models like
    # gemini-embedding-2 embed each string independently instead of merging list[str].
    contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=model,
                contents=contents,
                config=config,
            )
            vectors = [list(emb.values) for emb in response.embeddings]
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings, received {len(vectors)}."
                )
            return vectors
        except Exception as exc:
            last_error = exc
            exc_text = str(exc)
            wait_sec = _extract_retry_delay(exc_text, attempt)
            if _is_daily_quota_error(exc_text, wait_sec):
                raise DailyQuotaExhaustedError(exc_text) from exc
            short_err = exc_text.splitlines()[0][:160]
            print(
                f"  [Retry {attempt}/{MAX_RETRIES}] {short_err} -> waiting {wait_sec:.1f}s...",
                flush=True,
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to embed batch after {MAX_RETRIES} attempts: {last_error}")


def _build_batch_ranges(start_offset: int, total: int, batch_size: int) -> list[tuple[int, int]]:
    """Create batch ranges aligned to batch_size boundaries so 1-item probe never misaligns 100-item windows."""
    ranges: list[tuple[int, int]] = []
    pos = start_offset
    if pos < total and pos % batch_size != 0:
        next_boundary = min(((pos // batch_size) + 1) * batch_size, total)
        ranges.append((pos, next_boundary))
        pos = next_boundary
    while pos < total:
        end = min(pos + batch_size, total)
        ranges.append((pos, end))
        pos = end
    return ranges


def build_index(
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    probe_only: bool = False,
) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found in .env or environment variables."
        )

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")

    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks: list[dict[str, Any]] = json.load(f)

    total_docs = len(chunks)
    print(f"Loaded {total_docs} chunks from {CHUNKS_PATH.relative_to(PROJECT_ROOT)}", flush=True)

    # 1. Build BM25 tokenized corpus using ONLY the "meaning" field
    bm25_docs: list[dict[str, Any]] = []
    meanings: list[str] = []
    chunk_ids: list[str] = []
    empty_token_docs = 0

    for chunk in chunks:
        cid = chunk["chunk_id"]
        meaning = str(chunk.get("meaning") or "").strip()
        if not meaning:
            raise ValueError(f"Chunk {cid} has empty 'meaning' field.")
        tokens = tokenize_thai_meaning(meaning)
        if not tokens:
            empty_token_docs += 1
        chunk_ids.append(cid)
        meanings.append(meaning)
        bm25_docs.append({"chunk_id": cid, "tokens": tokens})

    bm25_payload = {
        "source_chunks_file": "processed/names_chunks.json",
        "indexed_field": "meaning",
        "tokenizer": f"pythainlp.word_tokenize(engine='{TOKENIZER_ENGINE}')",
        "stopwords_count": len(BASIC_THAI_STOPWORDS),
        "total_documents": total_docs,
        "documents": bm25_docs,
    }
    with BM25_CORPUS_PATH.open("w", encoding="utf-8") as f:
        json.dump(bm25_payload, f, ensure_ascii=False, indent=2)

    avg_tokens = sum(len(d["tokens"]) for d in bm25_docs) / max(total_docs, 1)
    print(
        f"Saved BM25 corpus -> {BM25_CORPUS_PATH.relative_to(PROJECT_ROOT)} "
        f"(avg {avg_tokens:.2f} tokens/doc, empty={empty_token_docs})",
        flush=True,
    )

    # 2. Deduplicate identical meanings to save API calls while keeping exact per-chunk alignment
    unique_meanings: list[str] = []
    meaning_to_unique_idx: dict[str, int] = {}
    doc_to_unique_idx: list[int] = []

    for meaning in meanings:
        uidx = meaning_to_unique_idx.get(meaning)
        if uidx is None:
            uidx = len(unique_meanings)
            meaning_to_unique_idx[meaning] = uidx
            unique_meanings.append(meaning)
        doc_to_unique_idx.append(uidx)

    num_unique = len(unique_meanings)
    unique_vectors = _load_checkpoint(model, unique_meanings)
    client = genai.Client(api_key=api_key)

    # Optional 1-item probe: verifies model works, prints dimension, and saves to checkpoint
    if probe_only:
        if len(unique_vectors) == 0:
            sample_text = unique_meanings[0]
            print(
                f"Probing model='{model}' with 1 item: \"{sample_text}\"...",
                flush=True,
            )
            probe_vec = embed_batch_with_retry(
                client,
                [sample_text],
                model=model,
                task_type=DOCUMENT_TASK_TYPE,
            )
            unique_vectors.extend(probe_vec)
            ckpt_path = _save_checkpoint(model, unique_meanings, unique_vectors)
            print(
                f"Probe SUCCESS! model='{model}', vector_dim={len(probe_vec[0])}, "
                f"saved 1/{num_unique} to checkpoint ({ckpt_path.relative_to(PROJECT_ROOT)}).",
                flush=True,
            )
        else:
            print(
                f"Checkpoint already has {len(unique_vectors)}/{num_unique} items "
                f"(vector_dim={len(unique_vectors[0])}).",
                flush=True,
            )
        return

    start_offset = len(unique_vectors)
    batch_ranges = _build_batch_ranges(start_offset, num_unique, batch_size)
    total_batches = len(batch_ranges)

    print(
        f"Generating embeddings with model='{model}' "
        f"(task_type='{DOCUMENT_TASK_TYPE}', unique_meanings={num_unique}/{total_docs}, "
        f"already_done={start_offset}, remaining={num_unique - start_offset}, "
        f"batches={total_batches}, batch_size={batch_size})...",
        flush=True,
    )

    t0 = time.perf_counter()
    try:
        for batch_idx, (start, end) in enumerate(batch_ranges, start=1):
            batch_texts = unique_meanings[start:end]
            batch_vecs = embed_batch_with_retry(
                client,
                batch_texts,
                model=model,
                task_type=DOCUMENT_TASK_TYPE,
            )
            unique_vectors.extend(batch_vecs)
            ckpt_path = _save_checkpoint(model, unique_meanings, unique_vectors)

            elapsed = time.perf_counter() - t0
            print(
                f"  Batch {batch_idx}/{total_batches} ({end}/{num_unique} unique meanings, "
                f"dim={len(batch_vecs[0])}) - {elapsed:.1f}s elapsed "
                f"[checkpoint saved: {ckpt_path.name}]",
                flush=True,
            )

            if batch_idx < total_batches:
                time.sleep(BATCH_DELAY_SECONDS)
    except DailyQuotaExhaustedError as exc:
        ckpt_npy, _ = _checkpoint_paths(model)
        print(
            f"\n[STOPPED - DAILY QUOTA EXHAUSTED] Saved {len(unique_vectors)}/{num_unique} "
            f"unique embeddings to {ckpt_npy.relative_to(PROJECT_ROOT)} "
            f"(remaining: {num_unique - len(unique_vectors)}).\n"
            f"Detail: {exc}",
            flush=True,
        )
        sys.exit(2)

    unique_matrix = np.asarray(unique_vectors, dtype=np.float32)
    embeddings = unique_matrix[np.asarray(doc_to_unique_idx, dtype=np.int64)]

    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        raise ValueError("Embeddings contain NaN or Inf values.")

    # L2-normalize rows to unit length in float32
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("One or more embeddings have near-zero L2 norm.")
    embeddings = (embeddings / norms).astype(np.float32)

    np.save(EMBEDDINGS_PATH, embeddings)
    dim = int(embeddings.shape[1])
    norm_check = np.linalg.norm(embeddings, axis=1)
    print(
        f"Saved normalized embeddings -> {EMBEDDINGS_PATH.relative_to(PROJECT_ROOT)} "
        f"(shape={embeddings.shape}, dtype={embeddings.dtype}, "
        f"norm min/max={norm_check.min():.6f}/{norm_check.max():.6f})",
        flush=True,
    )

    # 3. Save index metadata
    index_meta = {
        "source_chunks_file": "processed/names_chunks.json",
        "indexed_field": "meaning",
        "embedding_model": model,
        "document_task_type": DOCUMENT_TASK_TYPE,
        "query_task_type": QUERY_TASK_TYPE,
        "embedding_dim": dim,
        "embedding_dtype": str(embeddings.dtype),
        "normalized": True,
        "bm25_tokenizer": f"pythainlp.word_tokenize(engine='{TOKENIZER_ENGINE}')",
        "num_documents": total_docs,
        "num_unique_meanings": num_unique,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "chunk_ids": chunk_ids,
    }
    with INDEX_META_PATH.open("w", encoding="utf-8") as f:
        json.dump(index_meta, f, ensure_ascii=False, indent=2)

    _cleanup_checkpoint(model)

    total_time = time.perf_counter() - t0
    print(
        f"Saved index metadata -> {INDEX_META_PATH.relative_to(PROJECT_ROOT)} "
        f"(total embedding time: {total_time:.1f}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BM25 + Gemini Vector Embedding index.")
    parser.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Gemini embedding model name (default: {DEFAULT_EMBEDDING_MODEL})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Test embedding 1 item first, report vector dimension, and save to checkpoint.",
    )
    args = parser.parse_args()
    build_index(model=args.model, batch_size=args.batch_size, probe_only=args.probe_only)


if __name__ == "__main__":
    main()
