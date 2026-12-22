"""OpenAI-powered character casting and portrait image generation from story text."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI
from PIL import Image, ImageOps

from config import get_openai_api_key
from prompts import (
    AVAILABLE_TTS_VOICES,
    FEMALE_TTS_VOICES,
    MALE_TTS_VOICES,
    STORY_CAST_SYSTEM_PROMPT,
    build_story_cast_prompt,
)
from scene_planner import CharacterAsset, DEFAULT_CAST_VOICES

_MALE_HINTS = {
    "captain", "king", "prince", "father", "grandfather", "brother", "uncle",
    "man", "boy", "sir", "mr", "lord", "emperor", "minister", "poet", "keeper",
    "arjun", "kabir", "tenali", "raju", "ravi", "vikram", "krishna",
}
_FEMALE_HINTS = {
    "queen", "princess", "mother", "grandmother", "sister", "aunt", "woman",
    "girl", "lady", "ms", "mrs", "empress", "actress", "she", "her",
    "elena", "maya", "meera", "priya", "ananya", "sita", "lakshmi",
}


def _infer_character_gender(entry: dict[str, Any]) -> str:
    raw_gender = str(entry.get("gender") or "").strip().lower()
    if raw_gender in {"male", "man", "boy", "m"}:
        return "male"
    if raw_gender in {"female", "woman", "girl", "f"}:
        return "female"
    if raw_gender in {"neutral", "robot", "ai", "non-binary", "nonbinary"}:
        return "neutral"

    text = " ".join(
        str(entry.get(k) or "") for k in ("name", "role", "portrait_prompt")
    ).lower()
    words = set(re.findall(r"[a-z]+", text))
    if words & _FEMALE_HINTS and not (words & _MALE_HINTS):
        return "female"
    if words & _MALE_HINTS and not (words & _FEMALE_HINTS):
        return "male"
    if "bearded" in words or "mustache" in words or "moustache" in words or "handsome" in words:
        return "male"
    if "saree" in words or "dress" in words or "gown" in words:
        return "female"
    return "neutral"


def _pick_gender_matched_voice(
    requested_voice: str,
    gender: str,
    used_voices: set[str],
    idx: int,
) -> str:
    if gender == "male":
        pool = MALE_TTS_VOICES
    elif gender == "female":
        pool = FEMALE_TTS_VOICES
    else:
        pool = ("alloy",) + DEFAULT_CAST_VOICES

    req = requested_voice.strip().lower()
    if req in pool and req not in used_voices:
        return req
    if gender == "neutral" and req in AVAILABLE_TTS_VOICES and req not in used_voices:
        return req

    unused_in_pool = [v for v in pool if v not in used_voices]
    if unused_in_pool:
        return unused_in_pool[0]
    return pool[(idx - 1) % len(pool)]

DEFAULT_IMAGE_MODELS = (
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2",
    "gpt-image-1.5",
)

ASPECT_TO_IMAGE_SIZE = {
    "9:16": "1024x1536",
    "3:4": "1024x1536",
    "16:9": "1536x1024",
    "4:3": "1536x1024",
    "1:1": "1024x1024",
}


def _slugify_character_name(name: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or f"character_{fallback_idx}"


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "model_not_found",
            "does not exist",
            "not available",
            "must be verified",
            "deprecated",
            "shut down",
            "unsupported model",
            "invalid model",
        )
    )


def _decode_generated_image_bytes(image_item: Any) -> bytes:
    b64 = getattr(image_item, "b64_json", None)
    if b64:
        return base64.b64decode(b64)
    url = getattr(image_item, "url", None)
    if url:
        with urllib.request.urlopen(str(url), timeout=60) as resp:
            return resp.read()
    raise RuntimeError("OpenAI image response contained neither b64_json nor url.")


def extract_story_characters(
    story_text: str,
    *,
    target_duration_seconds: float = 30.0,
    model: str | None = None,
    openai_api_key: str | None = None,
    client: OpenAI | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Ask OpenAI to identify characters, TTS voices, and portrait prompts from a story."""
    if not story_text or not story_text.strip():
        raise ValueError("story_text cannot be empty.")

    openai_client = client or OpenAI(api_key=get_openai_api_key(openai_api_key))
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    prompt = build_story_cast_prompt(
        story_text=story_text,
        target_duration_seconds=target_duration_seconds,
    )

    response = openai_client.chat.completions.create(
        model=selected_model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": STORY_CAST_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty response while designing characters.")

    parsed = json.loads(content)
    shared_style = str(
        parsed.get("shared_visual_style")
        or "Cinematic live-action film still, crisp natural studio lighting, sharp focus"
    ).strip()
    raw_chars = parsed.get("characters") or []
    if not isinstance(raw_chars, list) or not raw_chars:
        raise ValueError("OpenAI did not return any characters for this story.")

    used_voices: set[str] = set()
    specs: list[dict[str, str]] = []
    for idx, entry in enumerate(raw_chars[:4], start=1):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or f"Character {idx}").strip()
        gender = _infer_character_gender(entry)
        requested_voice = str(entry.get("voice") or "").strip().lower()
        voice = _pick_gender_matched_voice(requested_voice, gender, used_voices, idx)
        used_voices.add(voice)

        role = str(entry.get("role") or "").strip()
        portrait_prompt = str(entry.get("portrait_prompt") or f"Portrait of {name}").strip()
        specs.append(
            {
                "name": name,
                "gender": gender,
                "voice": voice,
                "role": role,
                "portrait_prompt": portrait_prompt,
            }
        )

    if not specs:
        raise ValueError("OpenAI returned no usable characters for this story.")
    return shared_style, specs


def _generate_single_portrait(
    *,
    openai_client: OpenAI,
    spec: dict[str, str],
    shared_style: str,
    dest_path: Path,
    image_size: str,
    image_model: str | None,
    quality: str = "medium",
) -> Path:
    explicit_model = image_model or os.getenv("OPENAI_IMAGE_MODEL")
    candidates = (explicit_model,) if explicit_model else DEFAULT_IMAGE_MODELS

    full_prompt = (
        f"{shared_style}. Single character portrait of {spec['name']}: {spec['portrait_prompt']}. "
        "Head-and-shoulders framing looking toward the camera, clear unobstructed face and eyes, "
        "relaxed closed mouth ready for talking animation, no text, no watermark, no split screen."
    )

    last_exc: Exception | None = None
    response = None
    for candidate in candidates:
        try:
            response = openai_client.images.generate(
                model=candidate,
                prompt=full_prompt,
                size=image_size,
                quality=quality,
                output_format="png",
            )
            break
        except Exception as exc:
            last_exc = exc
            if _is_model_unavailable_error(exc) and candidate != candidates[-1]:
                continue
            raise

    if response is None:
        raise RuntimeError(f"OpenAI image generation failed: {last_exc}")

    data = getattr(response, "data", None) or []
    if not data:
        raise RuntimeError("OpenAI image generation returned no image data.")

    raw_bytes = _decode_generated_image_bytes(data[0])
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(dest_path, format="PNG")
    return dest_path


def generate_story_characters(
    story_text: str,
    output_dir: str | Path,
    *,
    target_duration_seconds: float = 30.0,
    aspect_ratio: str = "9:16",
    chat_model: str | None = None,
    image_model: str | None = None,
    image_quality: str = "medium",
    openai_api_key: str | None = None,
    client: OpenAI | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> list[CharacterAsset]:
    """Identify story characters and generate matching OpenAI portraits into output_dir."""
    openai_client = client or OpenAI(api_key=get_openai_api_key(openai_api_key))
    if progress_callback:
        progress_callback("Designing story cast with OpenAI...")

    shared_style, specs = extract_story_characters(
        story_text,
        target_duration_seconds=target_duration_seconds,
        model=chat_model,
        client=openai_client,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_size = ASPECT_TO_IMAGE_SIZE.get(aspect_ratio, "1024x1536")

    seen_slugs: set[str] = set()
    planned_paths: list[Path] = []
    for idx, spec in enumerate(specs, start=1):
        base_slug = _slugify_character_name(spec["name"], idx)
        slug = base_slug if base_slug not in seen_slugs else f"{base_slug}_{idx}"
        seen_slugs.add(slug)
        planned_paths.append(out_dir / f"{slug}.png")

    if progress_callback:
        names = ", ".join(s["name"] for s in specs)
        progress_callback(f"Generating {len(specs)} OpenAI portrait(s): {names}...")

    def _run_one(item: tuple[int, dict[str, str], Path]) -> CharacterAsset:
        idx, spec, dest_path = item
        _generate_single_portrait(
            openai_client=openai_client,
            spec=spec,
            shared_style=shared_style,
            dest_path=dest_path,
            image_size=image_size,
            image_model=image_model,
            quality=image_quality,
        )
        if progress_callback:
            progress_callback(f"Generated OpenAI portrait for {spec['name']} ({idx}/{len(specs)}).")
        notes = f"{spec['role']}. {spec['portrait_prompt']}".strip(". ")
        return CharacterAsset(
            path=dest_path,
            name=spec["name"],
            voice=spec["voice"],
            notes=notes,
        )

    tasks = list(zip(range(1, len(specs) + 1), specs, planned_paths))
    if len(tasks) == 1:
        return [_run_one(tasks[0])]

    with ThreadPoolExecutor(max_workers=min(3, len(tasks))) as pool:
        futures = [pool.submit(_run_one, task) for task in tasks]
        return [fut.result() for fut in futures]
