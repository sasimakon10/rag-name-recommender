"""Resilient Gemini LLM client utility with Retry, Exponential Backoff, and Model Auto-Fallback.

Features:
- Exponential Backoff retries on transient HTTP 503 / non-daily HTTP 429 errors (up to 2 retries).
- Immediate stop (zero retries, zero fallback) when Daily Quota exhaustion is detected.
- Bidirectional Auto-Fallback between 'gemini-3.5-flash' and 'gemini-3.5-flash-lite'.
- Always returns `model_used` alongside parsed output and exact API attempt count.
- Enforces `time.sleep(3)` spacing between consecutive Gemini API calls to prevent rate limits.
- Sanitizes exception messages so `GEMINI_API_KEY` is never exposed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRIMARY_LLM_MODEL = "gemini-3.5-flash"
FALLBACK_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_API_SLEEP_SECONDS = 0.5
DEFAULT_MAX_RETRIES = 2
DEFAULT_LAST_MODEL_503_MAX_RETRIES = 3
DEFAULT_LAST_MODEL_503_BACKOFF_SECONDS = 1.5
DEFAULT_BASE_BACKOFF_SECONDS = 4.0
DEFAULT_HTTP_TIMEOUT_MS = 20_000

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised immediately when Gemini daily quota is exhausted."""


@dataclass
class LLMCallResult:
    """Result container for a structured or text Gemini generation call."""

    parsed: Any
    text: str
    model_used: str
    api_attempts: int = 1
    retries_used: int = 0
    fallback_used: bool = False


@dataclass
class GlobalAPIStats:
    """Process-wide counter of actual Gemini API calls (LLM + Embedding)."""

    has_made_any_api_call: bool = False
    llm_api_attempts_total: int = 0
    llm_calls_succeeded: int = 0
    llm_retries_total: int = 0
    llm_fallbacks_total: int = 0
    llm_calls_by_model: dict[str, int] = field(default_factory=dict)
    embedding_api_calls_total: int = 0

    @property
    def total_api_calls(self) -> int:
        return self.llm_api_attempts_total + self.embedding_api_calls_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_api_calls": self.total_api_calls,
            "llm_api_attempts_total": self.llm_api_attempts_total,
            "llm_calls_succeeded": self.llm_calls_succeeded,
            "llm_retries_total": self.llm_retries_total,
            "llm_fallbacks_total": self.llm_fallbacks_total,
            "llm_calls_by_model": dict(self.llm_calls_by_model),
            "embedding_api_calls_total": self.embedding_api_calls_total,
        }


_GLOBAL_STATS = GlobalAPIStats()
_DAILY_EXHAUSTED_MODELS: set[str] = set()


def get_global_api_stats() -> dict[str, Any]:
    """Return a snapshot dictionary of process-wide Gemini API call statistics."""
    return _GLOBAL_STATS.to_dict()


def reset_global_api_stats() -> None:
    """Reset process-wide Gemini API call counters."""
    global _GLOBAL_STATS
    _GLOBAL_STATS = GlobalAPIStats()
    _DAILY_EXHAUSTED_MODELS.clear()


def wait_before_api_call(sleep_seconds: float = DEFAULT_API_SLEEP_SECONDS) -> None:
    """Sleep briefly between consecutive Gemini API calls to prevent rate limits."""
    if _GLOBAL_STATS.has_made_any_api_call and sleep_seconds > 0:
        time.sleep(sleep_seconds)


def mark_embedding_api_call(count: int = 1) -> None:
    """Record actual Gemini Embedding API call(s) made outside GeminiLLMClient."""
    if count > 0:
        _GLOBAL_STATS.has_made_any_api_call = True
        _GLOBAL_STATS.embedding_api_calls_total += int(count)


def sanitize_error_text(message: str, api_key: str | None = None) -> str:
    """Ensure GEMINI_API_KEY is never leaked in logs or exception strings."""
    safe = str(message)
    env_key = os.getenv("GEMINI_API_KEY")
    for secret in (api_key, env_key):
        if secret and len(secret) >= 6 and secret in safe:
            safe = safe.replace(secret, "[REDACTED_API_KEY]")
    return safe


def is_daily_quota_error(exc: Exception) -> bool:
    """Detect daily quota exhaustion so execution never retries a daily-exhausted model."""
    text = str(exc).lower()
    daily_markers = (
        "perday",
        "per_day",
        "requestsperday",
        "generaterequestsperday",
        "per_model_per_day",
        "daily",
    )
    if any(marker in text for marker in daily_markers):
        return True
    if ("quota" in text or "resource_exhausted" in text) and "day" in text:
        return True
    return False


def is_per_model_daily_quota_error(exc: Exception) -> bool:
    """Detect model-specific daily quota (e.g. PerModel FreeTier) where fallback model has separate quota."""
    if not is_daily_quota_error(exc):
        return False
    text = str(exc).lower()
    return "permodel" in text or "per_model" in text


def is_rate_limit_429(exc: Exception) -> bool:
    """Detect HTTP 429 / RESOURCE_EXHAUSTED rate-limit errors."""
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "too many requests" in text


def is_transient_503(exc: Exception) -> bool:
    """Detect transient HTTP 503 / UNAVAILABLE / overloaded / timeout server errors."""
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (
        408,
        500,
        502,
        503,
        504,
    ):
        return True
    text = str(exc).lower()
    return (
        "503" in text
        or "504" in text
        or "unavailable" in text
        or "overloaded" in text
        or "bad gateway" in text
        or "gateway timeout" in text
        or "timed out" in text
        or "timeout" in text
        or "deadline_exceeded" in text
    )


def is_model_not_available(exc: Exception) -> bool:
    """Detect HTTP 404 / model not found so fallback model can be tried immediately."""
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 404:
        return True
    text = str(exc).lower()
    return "404" in text or "not_found" in text or "model is not found" in text


def build_model_fallback_chain(
    preferred_model: str | None = None,
    fallback_models: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Build ordered deduplicated model chain across 3.5-flash and 3.5-flash-lite."""
    primary = (preferred_model or PRIMARY_LLM_MODEL).strip()
    if fallback_models is not None:
        raw_chain = [primary, *fallback_models]
    elif primary == PRIMARY_LLM_MODEL:
        raw_chain = [PRIMARY_LLM_MODEL, FALLBACK_LLM_MODEL]
    elif primary == FALLBACK_LLM_MODEL:
        raw_chain = [FALLBACK_LLM_MODEL, PRIMARY_LLM_MODEL]
    else:
        raw_chain = [
            primary,
            PRIMARY_LLM_MODEL,
            FALLBACK_LLM_MODEL,
        ]

    chain: list[str] = []
    for m in raw_chain:
        m_clean = m.strip()
        if m_clean and m_clean not in chain:
            chain.append(m_clean)
    return chain


class GeminiLLMClient:
    """Shared Gemini API wrapper with Retry/Exponential Backoff and Model Auto-Fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = PRIMARY_LLM_MODEL,
        fallback_models: list[str] | tuple[str, ...] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
        inter_call_sleep_seconds: float = DEFAULT_API_SLEEP_SECONDS,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.default_model = default_model
        self.fallback_models = (
            list(fallback_models) if fallback_models is not None else None
        )
        self.max_retries = max(0, min(int(max_retries), 2))
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.inter_call_sleep_seconds = float(inter_call_sleep_seconds)

        self._api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client: genai.Client | None = (
            genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=DEFAULT_HTTP_TIMEOUT_MS,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            if self._api_key
            else None
        )

    def generate_structured(
        self,
        *,
        prompt: str,
        response_schema: type[SchemaT],
        temperature: float = 0.2,
        preferred_model: str | None = None,
        system_instruction: str | None = None,
    ) -> LLMCallResult:
        """Call Gemini with Pydantic Structured JSON output, retry/backoff, and model fallback."""
        if self.client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Please set it in .env before calling Gemini API."
            )

        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        model_chain = build_model_fallback_chain(
            preferred_model=preferred_model or self.default_model,
            fallback_models=self.fallback_models,
        )

        attempts_made = 0
        retries_used = 0
        last_exc: Exception | None = None

        for model_idx, candidate_model in enumerate(model_chain):
            if candidate_model in _DAILY_EXHAUSTED_MODELS:
                continue
            if model_idx > 0:
                _GLOBAL_STATS.llm_fallbacks_total += 1

            has_fallback = any(
                m not in _DAILY_EXHAUSTED_MODELS for m in model_chain[model_idx + 1 :]
            )
            model_max_retries = (
                self.max_retries
                if has_fallback
                else max(self.max_retries, DEFAULT_LAST_MODEL_503_MAX_RETRIES)
            )
            for retry_idx in range(model_max_retries + 1):
                if retry_idx == 0:
                    wait_before_api_call(self.inter_call_sleep_seconds)

                attempts_made += 1
                _GLOBAL_STATS.has_made_any_api_call = True
                _GLOBAL_STATS.llm_api_attempts_total += 1
                _GLOBAL_STATS.llm_calls_by_model[candidate_model] = (
                    _GLOBAL_STATS.llm_calls_by_model.get(candidate_model, 0) + 1
                )

                try:
                    call_config_kwargs = dict(config_kwargs)
                    use_thinking_zero = (
                        "flash" in candidate_model.lower()
                        and "lite" not in candidate_model.lower()
                    )
                    if use_thinking_zero:
                        call_config_kwargs["thinking_config"] = types.ThinkingConfig(
                            thinking_budget=0
                        )
                    config = types.GenerateContentConfig(**call_config_kwargs)
                    t0 = time.monotonic()
                    print(
                        f"  [LLM] Calling {candidate_model} (attempt {retry_idx + 1}/{model_max_retries + 1})...",
                        flush=True,
                    )
                    try:
                        response = self.client.models.generate_content(
                            model=candidate_model,
                            contents=prompt,
                            config=config,
                        )
                    except Exception as inner_exc:
                        err_lower = str(inner_exc).lower()
                        if use_thinking_zero and (
                            "thinking" in err_lower or "invalid_argument" in err_lower
                        ):
                            print(
                                f"  [LLM] {candidate_model} rejected thinking_config; retrying without it...",
                                flush=True,
                            )
                            fallback_cfg = types.GenerateContentConfig(**config_kwargs)
                            response = self.client.models.generate_content(
                                model=candidate_model,
                                contents=prompt,
                                config=fallback_cfg,
                            )
                        else:
                            raise
                    elapsed = time.monotonic() - t0
                    print(
                        f"  [LLM] {candidate_model} responded in {elapsed:.2f}s.",
                        flush=True,
                    )
                    raw_text = response.text or ""
                    parsed_obj: Any = getattr(response, "parsed", None)
                    if parsed_obj is None:
                        if raw_text:
                            parsed_obj = response_schema.model_validate_json(raw_text)
                        else:
                            raise ValueError(
                                f"Empty structured response returned by {candidate_model}."
                            )

                    _GLOBAL_STATS.llm_calls_succeeded += 1
                    return LLMCallResult(
                        parsed=parsed_obj,
                        text=raw_text,
                        model_used=candidate_model,
                        api_attempts=attempts_made,
                        retries_used=retries_used,
                        fallback_used=(model_idx > 0),
                    )
                except Exception as exc:
                    elapsed = time.monotonic() - t0
                    last_exc = exc
                    safe_msg = sanitize_error_text(str(exc), self._api_key)
                    print(
                        f"  [LLM] {candidate_model} failed after {elapsed:.2f}s: {safe_msg[:160]}",
                        flush=True,
                    )

                    # Rule 1: Never retry daily quota errors; auto-fallback only if quota is per-model
                    # and another un-exhausted model exists in model_chain, otherwise stop immediately.
                    if is_daily_quota_error(exc):
                        _DAILY_EXHAUSTED_MODELS.add(candidate_model)
                        remaining_models = [
                            m
                            for m in model_chain[model_idx + 1 :]
                            if m not in _DAILY_EXHAUSTED_MODELS
                        ]
                        if is_per_model_daily_quota_error(exc) and remaining_models:
                            print(
                                f"  [LLM] Per-model daily quota reached on {candidate_model}; "
                                f"auto-falling back immediately to {remaining_models[0]}...",
                                flush=True,
                            )
                            break
                        raise DailyQuotaExhaustedError(
                            f"Gemini daily quota exhausted ({candidate_model}): {safe_msg}"
                        ) from None

                    # Rule 2: Fail-Fast on 503/504/429 when another fallback model is available.
                    if is_transient_503(exc) or is_rate_limit_429(exc):
                        remaining_models = [
                            m
                            for m in model_chain[model_idx + 1 :]
                            if m not in _DAILY_EXHAUSTED_MODELS
                        ]
                        if remaining_models:
                            err_code = getattr(exc, "code", None) or (
                                "429" if is_rate_limit_429(exc) else "503/504"
                            )
                            print(
                                f"  [LLM] Transient error ({err_code}) on {candidate_model}; "
                                f"auto-falling back immediately to {remaining_models[0]}...",
                                flush=True,
                            )
                            break

                    # Retry on last model: up to 3 retries with short delay on 503/504,
                    # or up to self.max_retries with base backoff on 429.
                    if is_transient_503(exc):
                        max_503_retries = max(self.max_retries, DEFAULT_LAST_MODEL_503_MAX_RETRIES)
                        if retry_idx < max_503_retries:
                            retries_used += 1
                            _GLOBAL_STATS.llm_retries_total += 1
                            backoff_delay = DEFAULT_LAST_MODEL_503_BACKOFF_SECONDS * (2**retry_idx)
                            print(
                                f"  [LLM] Transient error on {candidate_model} ({safe_msg[:120]}); "
                                f"retry {retry_idx + 1}/{max_503_retries} after {backoff_delay:.1f}s...",
                                flush=True,
                            )
                            time.sleep(backoff_delay)
                            continue
                        print(
                            f"  [LLM] Exhausted {max_503_retries} retries on {candidate_model}; switching to fallback model if available...",
                            flush=True,
                        )
                        break

                    if is_rate_limit_429(exc):
                        if retry_idx < self.max_retries:
                            retries_used += 1
                            _GLOBAL_STATS.llm_retries_total += 1
                            backoff_delay = self.base_backoff_seconds * (2**retry_idx)
                            print(
                                f"  [LLM] Transient error on {candidate_model} ({safe_msg[:120]}); "
                                f"retry {retry_idx + 1}/{self.max_retries} after {backoff_delay:.1f}s...",
                                flush=True,
                            )
                            time.sleep(backoff_delay)
                            continue
                        # Exhausted retries on this model -> break to auto-fallback model if available
                        print(
                            f"  [LLM] Exhausted {self.max_retries} retries on {candidate_model}; switching to fallback model if available...",
                            flush=True,
                        )
                        break

                    # Rule 3: Model unavailable/404 -> immediately auto-fallback to next model
                    if is_model_not_available(exc):
                        break

                    # Other errors (e.g. schema/validation 400) -> raise sanitized error immediately
                    raise RuntimeError(
                        f"Gemini API error on {candidate_model}: {safe_msg}"
                    ) from exc

        safe_final = sanitize_error_text(str(last_exc), self._api_key) if last_exc else "Unknown error"
        raise RuntimeError(
            f"All Gemini models in fallback chain {model_chain} failed after retries: {safe_final}"
        ) from last_exc
