"""Shared Gradio / ZeroGPU retry, error classification, and result extraction helpers."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")

_TOKEN_LOCK = threading.Lock()
_EXHAUSTED_TOKENS: dict[str, float] = {}
DEFAULT_TOKEN_COOLDOWN_SECONDS = 1800.0


class ZeroGPUQuotaError(RuntimeError):
    """Raised when the Hugging Face ZeroGPU daily GPU quota is exhausted."""


def mask_hf_token(token: str | None) -> str:
    """Return a non-sensitive masked token label for logs."""
    if not token:
        return "anonymous"
    if len(token) <= 8:
        return "***"
    return f"{token[:3]}...{token[-4:]}"


def mark_hf_token_exhausted(
    token: str | None,
    cooldown_seconds: float = DEFAULT_TOKEN_COOLDOWN_SECONDS,
) -> None:
    """Temporarily deprioritize a Hugging Face token that hit its quota limit."""
    if not token:
        return
    with _TOKEN_LOCK:
        _EXHAUSTED_TOKENS[token] = time.monotonic() + max(1.0, float(cooldown_seconds))


def clear_exhausted_hf_tokens() -> None:
    """Reset in-memory token quota cooldowns (primarily for tests)."""
    with _TOKEN_LOCK:
        _EXHAUSTED_TOKENS.clear()


def order_hf_tokens(tokens: Sequence[str]) -> list[str]:
    """Return non-exhausted tokens first, followed by cooled-down tokens ordered soonest-to-reset."""
    if not tokens:
        return []
    now = time.monotonic()
    fresh: list[str] = []
    cooling: list[tuple[float, str]] = []
    with _TOKEN_LOCK:
        for tok in tokens:
            until = _EXHAUSTED_TOKENS.get(tok)
            if until is None or until <= now:
                _EXHAUSTED_TOKENS.pop(tok, None)
                fresh.append(tok)
            else:
                cooling.append((until, tok))
    cooling.sort(key=lambda item: item[0])
    return fresh + [tok for _, tok in cooling]


def is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        ("quota" in msg and ("exceeded" in msg or "zerogpu" in msg or "gpu" in msg or "limit" in msg))
        or ("please retry in" in msg and "gpu" in msg)
        or ("rate limit" in msg and ("hugging" in msg or "429" in msg))
        or "http 402" in msg
        or "http 429" in msg
        or "payment required" in msg
    )


def extract_media_path(result: Any, *, media_key: str = "video") -> Path:
    """Extract a local downloaded media file path from a Gradio predict/submit result."""
    candidates = list(result) if isinstance(result, (tuple, list)) else [result]
    keys = (media_key, "video", "audio", "path")
    for item in candidates:
        if isinstance(item, str) and item.strip():
            return Path(item)
        if isinstance(item, dict):
            for key in keys:
                val = item.get(key)
                if isinstance(val, dict) and val.get("path"):
                    return Path(val["path"])
                if isinstance(val, str) and val.strip():
                    return Path(val)
    raise RuntimeError(
        f"Could not locate output {media_key} path in Gradio response: {result!r}"
    )


def extract_video_path(result: Any) -> Path:
    """Extract the local downloaded .mp4 path from a Gradio predict/submit result."""
    return extract_media_path(result, media_key="video")


def extract_audio_path(result: Any) -> Path:
    """Extract the local downloaded audio path from a Gradio predict/submit result."""
    return extract_media_path(result, media_key="audio")


def execute_with_hf_token_rotation(
    tokens: Sequence[str],
    run_for_token: Callable[[str | None], T],
    *,
    operation_name: str = "Hugging Face request",
    on_status: Callable[[str], None] | None = None,
) -> T:
    """Run an operation across HF tokens, rotating automatically on quota errors."""
    ordered: list[str | None] = list(order_hf_tokens(tokens)) or [None]
    last_quota_err: ZeroGPUQuotaError | None = None
    total = len(ordered)

    for idx, token in enumerate(ordered, start=1):
        try:
            return run_for_token(token)
        except ZeroGPUQuotaError as exc:
            last_quota_err = exc
            if token:
                mark_hf_token_exhausted(token)
            if idx < total:
                next_mask = mask_hf_token(ordered[idx])
                msg = (
                    f"{operation_name}: quota reached on token {idx}/{total} "
                    f"({mask_hf_token(token)}); switching to token {idx + 1}/{total} ({next_mask})..."
                )
                print(msg)
                if on_status:
                    on_status(msg)
                continue
            break

    if total > 1:
        raise ZeroGPUQuotaError(
            f"{operation_name}: all {total} Hugging Face tokens exhausted their quota. "
            f"Last error: {last_quota_err}"
        ) from last_quota_err
    assert last_quota_err is not None
    raise last_quota_err


def run_with_zerogpu_retries(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    operation_name: str = "ZeroGPU request",
) -> T:
    """Execute a Gradio Space call with exponential backoff on transient failures."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if is_quota_error(exc):
                raise ZeroGPUQuotaError(str(exc)) from exc
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(30, 5 * (2**attempt)))

    raise RuntimeError(
        f"{operation_name} failed after {max_retries} attempts: {last_err}"
    ) from last_err
