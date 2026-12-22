"""Shared Gradio / ZeroGPU retry, error classification, and result extraction helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class ZeroGPUQuotaError(RuntimeError):
    """Raised when the Hugging Face ZeroGPU daily GPU quota is exhausted."""


def is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("quota" in msg and ("exceeded" in msg or "zerogpu" in msg or "gpu" in msg)) or (
        "please retry in" in msg and "gpu" in msg
    )


def extract_video_path(result: Any) -> Path:
    """Extract the local downloaded .mp4 path from a Gradio predict/submit result."""
    candidates = list(result) if isinstance(result, (tuple, list)) else [result]
    for item in candidates:
        if isinstance(item, str) and item.strip():
            return Path(item)
        if isinstance(item, dict):
            video_val = item.get("video")
            if isinstance(video_val, dict) and video_val.get("path"):
                return Path(video_val["path"])
            if isinstance(video_val, str) and video_val.strip():
                return Path(video_val)
            if item.get("path"):
                return Path(item["path"])
    raise RuntimeError(f"Could not locate output video path in Gradio response: {result!r}")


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
