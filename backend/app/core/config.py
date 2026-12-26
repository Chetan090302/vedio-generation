"""Central configuration, .env loader, HF token list, and static character cast."""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = APP_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
ASSETS_DIR = BACKEND_DIR / "assets"
CHARACTERS_DIR = ASSETS_DIR / "characters"
RUNS_DIR = BACKEND_DIR / "runs"
INPUT_IMAGE_PATH = REPO_ROOT / "input.png"

SCENE_COUNT = 6
SCENE_DURATION_SECONDS = 10.0
TARGET_CLIP_DURATION_SECONDS = 5.0
TOTAL_VIDEO_SECONDS = SCENE_COUNT * SCENE_DURATION_SECONDS  # 60.0s
DEFAULT_VIDEO_SEED = int(os.getenv("VIDEO_SEED", "42"))

# Best open-source pure-video (no audio) Image-to-Video Hugging Face ZeroGPU Spaces,
# ordered by 3D animation quality, character identity preservation, and motion quality.
DEFAULT_VIDEO_SPACE = os.getenv("HF_VIDEO_SPACE", "zerogpu-aoti/wan2-2-fp8da-aoti-faster")
FALLBACK_VIDEO_SPACES: tuple[str, ...] = (
    "zerogpu-aoti/wan2-2-fp8da-aoti-faster",
    "Upsampler/wan-2-2-14b-image-to-video",
    "prithivMLmods/Wan2.2-Fast",
    "multimodalart/Hunyuan-Video-1-5",
    "Lightricks/LTX-Video-Fast",
)


def get_video_space_candidates(preferred_space: str | None = None) -> list[str]:
    """Return deduplicated, priority-ordered Hugging Face I2V Space IDs."""
    candidates: list[str] = []
    for sp in (preferred_space, DEFAULT_VIDEO_SPACE, *FALLBACK_VIDEO_SPACES):
        clean = (sp or "").strip()
        if clean and clean not in candidates:
            candidates.append(clean)
    return candidates

STATIC_CHARACTERS: tuple[dict[str, str], ...] = (
    {
        "id": "tenali_ramakrishna",
        "name": "Tenali Ramakrishna",
        "image_file": "tenali_ramakrishna.jpg",
        "path": str(CHARACTERS_DIR / "tenali_ramakrishna.jpg"),
        "image_url": "/static/characters/tenali_ramakrishna.jpg",
        "description": "Witty, clever Vijayanagara court poet and advisor.",
    },
    {
        "id": "sri_krishnadevaraya",
        "name": "Sri Krishnadevaraya",
        "image_file": "sri_krishnadevaraya.jpeg",
        "path": str(CHARACTERS_DIR / "sri_krishnadevaraya.jpeg"),
        "image_url": "/static/characters/sri_krishnadevaraya.jpeg",
        "description": "Dignified, wise emperor of Vijayanagara.",
    },
)

_ENV_MTIMES: dict[Path, float] = {}
_HF_ENV_KEYS = {"HF_TOKENS", "HF_TOKEN", "HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN"}


def load_repo_env() -> None:
    """Load .env from repo root and backend/, reloading automatically if modified."""
    for env_path in (REPO_ROOT / ".env", BACKEND_DIR / ".env"):
        if not env_path.is_file():
            continue
        mtime = env_path.stat().st_mtime
        if env_path not in _ENV_MTIMES:
            load_dotenv(dotenv_path=env_path, override=False)
            _ENV_MTIMES[env_path] = mtime
        elif mtime != _ENV_MTIMES[env_path]:
            load_dotenv(dotenv_path=env_path, override=True)
            _ENV_MTIMES[env_path] = mtime


def get_openai_api_key(explicit_key: str | None = None) -> str:
    """Resolve OpenAI API key from explicit arg, OPENAI_KEY, or OPENAI_API_KEY."""
    load_repo_env()
    api_key = explicit_key or os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found. Set OPENAI_KEY in your .env file.")
    return api_key


def _parse_token_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    text = raw.strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple, set)):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (ValueError, SyntaxError):
                inner = text[1:-1]
                return [p.strip().strip("\"'") for p in re.split(r"[,;\s]+", inner) if p.strip()]
    return [p.strip().strip("\"'") for p in re.split(r"[,;\n\r\t]+", text) if p.strip()]


def _read_hf_tokens_from_env_file(env_path: Path) -> list[str]:
    if not env_path.is_file():
        return []
    try:
        lines = env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return []
    collected: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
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
        for token in _parse_token_list(value):
            if token not in {"[", "]"} and token not in collected:
                collected.append(token)
        i += 1
    return collected


def get_hf_tokens(explicit_token: str | None = None) -> list[str]:
    """Return ordered, deduplicated Hugging Face tokens from HF_TOKENS / HF_TOKEN."""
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


def get_static_characters() -> list[dict[str, str]]:
    """Return the built-in static character cast with verified image paths."""
    result: list[dict[str, str]] = []
    for ch in STATIC_CHARACTERS:
        p = Path(ch["path"])
        if not p.is_file():
            raise FileNotFoundError(f"Static character image missing: {ch['path']}")
        item = dict(ch)
        item["image_url"] = f"{ch['image_url']}?v={int(p.stat().st_mtime)}"
        result.append(item)
    return result
