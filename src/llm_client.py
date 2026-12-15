"""Resilient Gemini LLM client utility with Unlimited API Key Rotation, Retry, Exponential Backoff, and Model Auto-Fallback.

Features:
- Loads & merges unlimited unique API keys from `GEMINI_API_KEYS` (newline or comma separated),
  `GEMINI_API_KEY`, and `GEMINI_API_KEY_BACKUP` (from Streamlit secrets, .env, or OS environment).
- Automatic API key rotation on HTTP 429 (`RESOURCE_EXHAUSTED`), daily quota, or auth/key errors (401/403),
  cycling through all remaining keys before falling back to the next model.
- Exponential Backoff retries on transient HTTP 503/504 errors (up to 3 retries on the last model).
- Bidirectional Auto-Fallback between 'gemini-3.5-flash' and 'gemini-3.5-flash-lite'.
- Always returns `model_used` alongside parsed output and exact API attempt count.
- Sanitizes exception messages so no configured API key is ever exposed.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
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
    key_rotations_used: int = 0


@dataclass
class GlobalAPIStats:
    """Process-wide counter of actual Gemini API calls (LLM + Embedding)."""

    has_made_any_api_call: bool = False
    llm_api_attempts_total: int = 0
    llm_calls_succeeded: int = 0
    llm_retries_total: int = 0
    llm_fallbacks_total: int = 0
    llm_key_rotations_total: int = 0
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
            "llm_key_rotations_total": self.llm_key_rotations_total,
            "llm_calls_by_model": dict(self.llm_calls_by_model),
            "embedding_api_calls_total": self.embedding_api_calls_total,
        }


_GLOBAL_STATS = GlobalAPIStats()
_DAILY_EXHAUSTED_MODELS: set[str] = set()
_DAILY_EXHAUSTED_KEY_MODELS: set[tuple[str, str]] = set()
_KNOWN_API_KEYS: set[str] = set()


def get_global_api_stats() -> dict[str, Any]:
    """Return a snapshot dictionary of process-wide Gemini API call statistics."""
    return _GLOBAL_STATS.to_dict()


def reset_global_api_stats() -> None:
    """Reset process-wide Gemini API call counters."""
    global _GLOBAL_STATS
    _GLOBAL_STATS = GlobalAPIStats()
    _DAILY_EXHAUSTED_MODELS.clear()
    _DAILY_EXHAUSTED_KEY_MODELS.clear()


def wait_before_api_call(sleep_seconds: float = DEFAULT_API_SLEEP_SECONDS) -> None:
    """Sleep briefly between consecutive Gemini API calls to prevent rate limits."""
    if _GLOBAL_STATS.has_made_any_api_call and sleep_seconds > 0:
        time.sleep(sleep_seconds)


def mark_embedding_api_call(count: int = 1) -> None:
    """Record actual Gemini Embedding API call(s) made outside GeminiLLMClient."""
    if count > 0:
        _GLOBAL_STATS.has_made_any_api_call = True
        _GLOBAL_STATS.embedding_api_calls_total += int(count)


def parse_api_keys(raw_value: str | Iterable[str] | None) -> list[str]:
    """Parse API keys from newline- or comma-separated strings/iterables, deduplicating in order."""
    if not raw_value:
        return []
    if isinstance(raw_value, str):
        raw_chunks = [raw_value]
    elif isinstance(raw_value, Iterable):
        raw_chunks = [str(item) for item in raw_value if item is not None]
    else:
        raw_chunks = [str(raw_value)]

    keys: list[str] = []
    seen: set[str] = set()
    for chunk in raw_chunks:
        for part in re.split(r"[\r\n,]+", chunk):
            cleaned = part.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def _read_secret_or_env(var_name: str) -> Any:
    """Read a variable from Streamlit secrets first (if available), then .env / OS environment."""
    try:
        import streamlit as st

        secret_val = st.secrets.get(var_name, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
        if isinstance(secret_val, (list, tuple)) and len(secret_val) > 0:
            return list(secret_val)
    except Exception:
        pass

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    env_val = (os.getenv(var_name) or "").strip()
    return env_val or None


def load_gemini_api_keys(
    explicit_api_key: str | Iterable[str] | None = None,
) -> list[str]:
    """Load and deduplicate Gemini API keys from explicit arg, GEMINI_API_KEY, GEMINI_API_KEYS, and GEMINI_API_KEY_BACKUP."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    ordered_sources: list[Any] = [
        explicit_api_key,
        _read_secret_or_env("GEMINI_API_KEY"),
        _read_secret_or_env("GEMINI_API_KEYS"),
        _read_secret_or_env("GEMINI_API_KEY_BACKUP"),
    ]

    merged: list[str] = []
    seen: set[str] = set()
    for source in ordered_sources:
        for key in parse_api_keys(source):
            if key not in seen:
                seen.add(key)
                merged.append(key)
    return merged


def sanitize_error_text(
    message: str, api_key: str | Iterable[str] | None = None
) -> str:
    """Ensure no configured Gemini API key is ever leaked in logs or exception strings."""
    safe = str(message)
    secrets_to_redact: list[str] = []
    secrets_to_redact.extend(parse_api_keys(api_key))
    secrets_to_redact.extend(_KNOWN_API_KEYS)
    for var_name in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY_BACKUP"):
        secrets_to_redact.extend(parse_api_keys(os.getenv(var_name)))

    for secret in secrets_to_redact:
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


def is_auth_or_key_error(exc: Exception) -> bool:
    """Detect HTTP 401/403 or invalid/expired/leaked API key errors."""
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (
        401,
        403,
    ):
        return True
    status = str(getattr(exc, "status", "") or "").lower()
    if status in ("unauthenticated", "permission_denied"):
        return True
    text = str(exc).lower()
    markers = (
        "401",
        "403",
        "unauthenticated",
        "permission_denied",
        "api_key_invalid",
        "api key not valid",
        "api key expired",
        "api_key_expired",
        "reported as leaked",
        "invalid api key",
    )
    return any(marker in text for marker in markers)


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
    """Shared Gemini API wrapper with Unlimited API Key Rotation, Retry/Backoff, and Model Auto-Fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = PRIMARY_LLM_MODEL,
        fallback_models: list[str] | tuple[str, ...] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
        inter_call_sleep_seconds: float = DEFAULT_API_SLEEP_SECONDS,
        api_keys: Iterable[str] | str | None = None,
    ) -> None:
        self.default_model = default_model
        self.fallback_models = (
            list(fallback_models) if fallback_models is not None else None
        )
        self.max_retries = max(0, min(int(max_retries), 2))
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.inter_call_sleep_seconds = float(inter_call_sleep_seconds)

        if api_keys is not None:
            self._api_keys: list[str] = parse_api_keys(api_keys)
        else:
            self._api_keys = load_gemini_api_keys(explicit_api_key=api_key)

        _KNOWN_API_KEYS.update(self._api_keys)
        self._current_key_index: int = 0
        self._invalid_key_indices: set[int] = set()
        self._clients: dict[int, genai.Client] = {}

        if self._api_keys:
            self._api_key: str | None = self._api_keys[0]
            self._clients[0] = self._create_genai_client(self._api_key)
            self.client: genai.Client | None = self._clients[0]
            total = len(self._api_keys)
            backups = total - 1
            key_word = "key" if total == 1 else "keys"
            backup_word = "backup" if backups == 1 else "backups"
            print(
                f"  [LLM] Loaded {total} unique API {key_word} (1 primary + {backups} {backup_word})",
                flush=True,
            )
        else:
            self._api_key = None
            self.client = None

    @staticmethod
    def _create_genai_client(api_key: str) -> genai.Client:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=DEFAULT_HTTP_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def _is_key_eligible_for_model(self, key_index: int, model_name: str) -> bool:
        if key_index in self._invalid_key_indices:
            return False
        return (self._api_keys[key_index], model_name) not in _DAILY_EXHAUSTED_KEY_MODELS

    def _eligible_key_indices_for_model(self, model_name: str) -> list[int]:
        if not self._api_keys:
            return []
        total = len(self._api_keys)
        return [
            (self._current_key_index + offset) % total
            for offset in range(total)
            if self._is_key_eligible_for_model((self._current_key_index + offset) % total, model_name)
        ]

    def _next_untried_key_index(
        self, model_name: str, tried_indices: set[int]
    ) -> int | None:
        total = len(self._api_keys)
        for offset in range(1, total + 1):
            idx = (self._current_key_index + offset) % total
            if idx not in tried_indices and self._is_key_eligible_for_model(idx, model_name):
                return idx
        return None

    def _switch_to_key_index(self, new_index: int) -> None:
        if not self._api_keys:
            return
        old_idx = self._current_key_index
        was_mocked = old_idx in self._clients and self.client is not self._clients[old_idx]
        self._current_key_index = new_index % len(self._api_keys)
        self._api_key = self._api_keys[self._current_key_index]
        if self._current_key_index not in self._clients:
            self._clients[self._current_key_index] = self._create_genai_client(self._api_key)
        if not was_mocked:
            self.client = self._clients[self._current_key_index]

    def _invoke_model_once(
        self,
        *,
        candidate_model: str,
        prompt: str,
        config_kwargs: dict[str, Any],
    ) -> Any:
        assert self.client is not None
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
        try:
            return self.client.models.generate_content(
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
                return self.client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=fallback_cfg,
                )
            raise

    def generate_structured(
        self,
        *,
        prompt: str,
        response_schema: type[SchemaT],
        temperature: float = 0.2,
        preferred_model: str | None = None,
        system_instruction: str | None = None,
    ) -> LLMCallResult:
        """Call Gemini with Pydantic Structured JSON output, key rotation, retry/backoff, and model fallback."""
        if self.client is None or not self._api_keys:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Please set it in .env or st.secrets before calling Gemini API."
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

        total_keys = len(self._api_keys)
        attempts_made = 0
        retries_used = 0
        key_rotations_used = 0
        last_exc: Exception | None = None
        skipped_due_to_daily = False

        for model_idx, candidate_model in enumerate(model_chain):
            if candidate_model in _DAILY_EXHAUSTED_MODELS:
                skipped_due_to_daily = True
                continue

            eligible_keys = self._eligible_key_indices_for_model(candidate_model)
            if not eligible_keys:
                if any(
                    (k, candidate_model) in _DAILY_EXHAUSTED_KEY_MODELS
                    for k in self._api_keys
                ):
                    skipped_due_to_daily = True
                continue

            if not self._is_key_eligible_for_model(
                self._current_key_index, candidate_model
            ):
                self._switch_to_key_index(eligible_keys[0])

            if model_idx > 0:
                _GLOBAL_STATS.llm_fallbacks_total += 1

            tried_keys_for_model: set[int] = set()
            retry_503_count = 0
            single_key_429_retries = 0
            saw_daily = False
            saw_per_model_daily = False
            saw_non_daily_or_transient = False

            while True:
                has_fallback_model = any(
                    m not in _DAILY_EXHAUSTED_MODELS
                    and bool(self._eligible_key_indices_for_model(m))
                    for m in model_chain[model_idx + 1 :]
                )

                if attempts_made == 0:
                    wait_before_api_call(self.inter_call_sleep_seconds)

                attempts_made += 1
                _GLOBAL_STATS.has_made_any_api_call = True
                _GLOBAL_STATS.llm_api_attempts_total += 1
                _GLOBAL_STATS.llm_calls_by_model[candidate_model] = (
                    _GLOBAL_STATS.llm_calls_by_model.get(candidate_model, 0) + 1
                )

                cur_idx = self._current_key_index
                t0 = time.monotonic()
                try:
                    print(
                        f"  [LLM] Calling {candidate_model} with key #{cur_idx + 1}/{total_keys} "
                        f"(attempt {attempts_made})...",
                        flush=True,
                    )
                    response = self._invoke_model_once(
                        candidate_model=candidate_model,
                        prompt=prompt,
                        config_kwargs=config_kwargs,
                    )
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
                        key_rotations_used=key_rotations_used,
                    )
                except Exception as exc:
                    elapsed = time.monotonic() - t0
                    last_exc = exc
                    safe_msg = sanitize_error_text(str(exc), self._api_keys)
                    print(
                        f"  [LLM] {candidate_model} (key #{cur_idx + 1}/{total_keys}) failed after "
                        f"{elapsed:.2f}s: {safe_msg[:160]}",
                        flush=True,
                    )

                    is_daily = is_daily_quota_error(exc)
                    is_per_model_daily = is_per_model_daily_quota_error(exc)
                    is_429 = is_rate_limit_429(exc)
                    is_auth = is_auth_or_key_error(exc)

                    # Rule 1: Rotate across all remaining API keys on 429/RESOURCE_EXHAUSTED,
                    # daily quota, or key auth errors (401/403) before falling back or failing.
                    if is_daily or is_429 or is_auth:
                        tried_keys_for_model.add(cur_idx)
                        if is_auth:
                            self._invalid_key_indices.add(cur_idx)
                        if is_daily:
                            saw_daily = True
                            _DAILY_EXHAUSTED_KEY_MODELS.add(
                                (self._api_keys[cur_idx], candidate_model)
                            )
                            if is_per_model_daily:
                                saw_per_model_daily = True
                        elif is_429:
                            saw_non_daily_or_transient = True

                        next_idx = self._next_untried_key_index(
                            candidate_model, tried_keys_for_model
                        )
                        if next_idx is not None:
                            key_rotations_used += 1
                            _GLOBAL_STATS.llm_key_rotations_total += 1
                            reason = "Key error (401/403)" if is_auth else "Quota reached"
                            print(
                                f"  [LLM] {reason} on key #{cur_idx + 1}/{total_keys}; "
                                f"switching to key #{next_idx + 1}/{total_keys}...",
                                flush=True,
                            )
                            self._switch_to_key_index(next_idx)
                            continue

                        # All available keys tried for this model.
                        if (
                            total_keys == 1
                            and is_429
                            and not is_daily
                            and not has_fallback_model
                            and single_key_429_retries < self.max_retries
                        ):
                            single_key_429_retries += 1
                            retries_used += 1
                            _GLOBAL_STATS.llm_retries_total += 1
                            backoff_delay = self.base_backoff_seconds * (
                                2 ** (single_key_429_retries - 1)
                            )
                            print(
                                f"  [LLM] Transient 429 on {candidate_model} ({safe_msg[:120]}); "
                                f"retry {single_key_429_retries}/{self.max_retries} after {backoff_delay:.1f}s...",
                                flush=True,
                            )
                            time.sleep(backoff_delay)
                            continue

                        if all(
                            (k, candidate_model) in _DAILY_EXHAUSTED_KEY_MODELS
                            for k in self._api_keys
                        ):
                            _DAILY_EXHAUSTED_MODELS.add(candidate_model)

                        if len(self._invalid_key_indices) == total_keys:
                            raise RuntimeError(
                                f"All {total_keys} Gemini API keys failed authentication/permission checks "
                                f"on {candidate_model}: {safe_msg}"
                            ) from exc

                        if (
                            saw_daily
                            and not saw_non_daily_or_transient
                            and not saw_per_model_daily
                        ):
                            raise DailyQuotaExhaustedError(
                                f"Gemini daily quota exhausted across all keys ({candidate_model}): {safe_msg}"
                            ) from None

                        next_models = [
                            m
                            for m in model_chain[model_idx + 1 :]
                            if m not in _DAILY_EXHAUSTED_MODELS
                            and bool(self._eligible_key_indices_for_model(m))
                        ]
                        if next_models:
                            next_for_fallback = self._next_untried_key_index(
                                next_models[0], set()
                            )
                            if next_for_fallback is not None:
                                self._switch_to_key_index(next_for_fallback)
                            print(
                                f"  [LLM] All keys exhausted on {candidate_model}; "
                                f"falling back to {next_models[0]}...",
                                flush=True,
                            )
                            break

                        if saw_daily and not saw_non_daily_or_transient:
                            raise DailyQuotaExhaustedError(
                                f"Gemini daily quota exhausted ({candidate_model}): {safe_msg}"
                            ) from None

                        break

                    # Rule 2: Transient 503/504 -> fail-fast to fallback model if available,
                    # otherwise retry up to 3 times on the last model (e.g. lite).
                    if is_transient_503(exc):
                        if has_fallback_model:
                            next_models = [
                                m
                                for m in model_chain[model_idx + 1 :]
                                if m not in _DAILY_EXHAUSTED_MODELS
                                and bool(self._eligible_key_indices_for_model(m))
                            ]
                            err_code = getattr(exc, "code", None) or "503/504"
                            print(
                                f"  [LLM] Transient error ({err_code}) on {candidate_model}; "
                                f"auto-falling back immediately to {next_models[0]}...",
                                flush=True,
                            )
                            break

                        max_503_retries = max(
                            self.max_retries, DEFAULT_LAST_MODEL_503_MAX_RETRIES
                        )
                        if retry_503_count < max_503_retries:
                            retry_503_count += 1
                            retries_used += 1
                            _GLOBAL_STATS.llm_retries_total += 1
                            backoff_delay = DEFAULT_LAST_MODEL_503_BACKOFF_SECONDS * (
                                2 ** (retry_503_count - 1)
                            )
                            print(
                                f"  [LLM] Transient error on {candidate_model} ({safe_msg[:120]}); "
                                f"retry {retry_503_count}/{max_503_retries} after {backoff_delay:.1f}s...",
                                flush=True,
                            )
                            time.sleep(backoff_delay)
                            continue

                        print(
                            f"  [LLM] Exhausted {max_503_retries} retries on {candidate_model}; giving up.",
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

        if last_exc is None and skipped_due_to_daily:
            raise DailyQuotaExhaustedError(
                "Gemini daily quota exhausted across all configured API keys and models."
            )

        safe_final = (
            sanitize_error_text(str(last_exc), self._api_keys)
            if last_exc
            else "Unknown error"
        )
        raise RuntimeError(
            f"All Gemini models in fallback chain {model_chain} failed after retries: {safe_final}"
        ) from last_exc
