"""Shared paths, environment loading, and API key lookup for backend modules."""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
RUNS_DIR = BACKEND_DIR / "runs"


_ENV_MTIMES: dict[Path, float] = {}


def load_repo_env() -> None:
    """Load .env from repository root and backend/, reloading if the file changed on disk."""
    for env_path in (REPO_ROOT / ".env", BACKEND_DIR / ".env"):
        if not env_path.is_file():
            continue
        mtime = env_path.stat().st_mtime
        if env_path not in _ENV_MTIMES:
            load_dotenv(dotenv_path=env_path, override=False)
            _ENV_MTIMES[env_path] = mtime
        elif mtime != _ENV_MTIMES[env_path]:
            # File changed while server was running: reload updated keys cleanly.
            load_dotenv(dotenv_path=env_path, override=True)
            _ENV_MTIMES[env_path] = mtime


def get_openai_api_key(explicit_key: str | None = None) -> str:
    """Resolve OpenAI API key from explicit arg, OPENAI_KEY, or OPENAI_API_KEY."""
    load_repo_env()
    api_key = explicit_key or os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OpenAI API key not found. Set OPENAI_KEY (or OPENAI_API_KEY) in your .env file."
        )
    return api_key


def _parse_token_list(raw: str | None) -> list[str]:
    """Parse HF_TOKENS from JSON array, Python list literal, or comma/semicolon-separated string."""
    if not raw:
        return []
    text = raw.strip()
    if not text:
        return []

    items: list[str] = []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                items = [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple, set)):
                    items = [str(x).strip() for x in parsed if str(x).strip()]
            except (ValueError, SyntaxError):
                inner = text[1:-1]
                items = [p.strip().strip("\"'") for p in re.split(r"[,;\s]+", inner) if p.strip()]
    else:
        items = [p.strip().strip("\"'") for p in re.split(r"[,;\n\r\t]+", text) if p.strip()]

    return [t for t in items if t]


_HF_ENV_KEYS = {"HF_TOKENS", "HF_TOKEN", "HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN"}


def _read_hf_tokens_from_env_file(env_path: Path) -> list[str]:
    """Read HF token(s) directly from a .env file, handling BOM and multiline lists."""
    if not env_path.is_file():
        return []
    try:
        lines = env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []

    collected: list[str] = []
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            i += 1
            continue

        key_part, val_part = stripped.split("=", 1)
        key = key_part.strip().removeprefix("export ").strip().upper()
        if key not in _HF_ENV_KEYS:
            i += 1
            continue

        value = val_part.strip()
        if value.startswith("[") and "]" not in value:
            buf = [value]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt and not nxt.startswith("#"):
                    buf.append(nxt)
                if "]" in nxt:
                    break
                i += 1
            value = " ".join(buf)
        elif not value:
            buf = []
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt or nxt.startswith("#"):
                    j += 1
                    continue
                if "=" in nxt:
                    break
                buf.append(nxt)
                j += 1
            value = "\n".join(buf)
            i = j - 1

        for token in _parse_token_list(value):
            if token not in {"[", "]"} and token not in collected:
                collected.append(token)
        i += 1

    return collected


def get_hf_tokens(explicit_token: str | None = None) -> list[str]:
    """Return ordered, deduplicated Hugging Face tokens from HF_TOKENS and single-token env vars."""
    if explicit_token:
        return _parse_token_list(explicit_token)

    load_repo_env()
    collected: list[str] = []
    for env_name in ("HF_TOKENS", "HF_TOKEN", "HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN"):
        for token in _parse_token_list(os.getenv(env_name)):
            if token not in {"[", "]"} and token not in collected:
                collected.append(token)

    for env_path in (REPO_ROOT / ".env", BACKEND_DIR / ".env"):
        for token in _read_hf_tokens_from_env_file(env_path):
            if token not in collected:
                collected.append(token)

    return collected


def get_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve the first available Hugging Face token from explicit arg or env vars."""
    tokens = get_hf_tokens(explicit_token)
    return tokens[0] if tokens else None
