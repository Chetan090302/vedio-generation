"""Shared paths, environment loading, and API key lookup for backend modules."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
RUNS_DIR = BACKEND_DIR / "runs"


def load_repo_env() -> None:
    """Load .env from repository root and backend/ without overriding shell vars."""
    root_env = REPO_ROOT / ".env"
    backend_env = BACKEND_DIR / ".env"
    if root_env.is_file():
        load_dotenv(dotenv_path=root_env, override=False)
    if backend_env.is_file():
        load_dotenv(dotenv_path=backend_env, override=False)


def get_openai_api_key(explicit_key: str | None = None) -> str:
    """Resolve OpenAI API key from explicit arg, OPENAI_KEY, or OPENAI_API_KEY."""
    load_repo_env()
    api_key = explicit_key or os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OpenAI API key not found. Set OPENAI_KEY (or OPENAI_API_KEY) in your .env file."
        )
    return api_key


def get_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve Hugging Face token from explicit arg or environment variables."""
    load_repo_env()
    return (
        explicit_token
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_API_KEY")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
