"""OpenAI-powered character-aware scene planner for sequential lip-synced videos."""

from __future__ import annotations

import base64
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from openai import OpenAI
from PIL import Image, ImageOps

from config import get_openai_api_key
from prompts import (
    AVAILABLE_TTS_VOICES,
    SCENE_PLANNER_SYSTEM_PROMPT,
    allocate_scene_durations,
    build_scene_planner_prompt,
    normalize_language,
)

DEFAULT_CAST_VOICES = ("cedar", "marin", "ash", "coral", "echo", "sage", "verse", "ballad")


@dataclass
class CharacterAsset:
    """Represents a user-supplied character image with name, optional voice, and notes."""

    path: Path
    name: str = ""
    voice: str = ""
    notes: str = ""

    @property
    def image_file(self) -> str:
        return self.path.name


def normalize_character_assets(
    character_images: Sequence[str | Path | dict[str, Any] | CharacterAsset],
) -> list[CharacterAsset]:
    """Convert string paths, dicts, or CharacterAsset objects into validated CharacterAssets."""
    if not character_images:
        raise ValueError("At least one character or starting image must be provided.")

    assets: list[CharacterAsset] = []
    for idx, item in enumerate(character_images, start=1):
        if isinstance(item, CharacterAsset):
            asset = CharacterAsset(
                path=Path(item.path),
                name=item.name.strip() or Path(item.path).stem.replace("_", " ").title(),
                voice=(item.voice or "").strip().lower(),
                notes=(item.notes or "").strip(),
            )
        elif isinstance(item, (str, Path)):
            path = Path(item)
            asset = CharacterAsset(
                path=path,
                name=path.stem.replace("_", " ").title(),
            )
        elif isinstance(item, dict):
            raw_path = item.get("path") or item.get("image_path") or item.get("file")
            if not raw_path:
                raise ValueError(f"Character entry #{idx} is missing a 'path' field.")
            path = Path(raw_path)
            raw_voice = str(item.get("voice") or "").strip().lower()
            if raw_voice == "auto":
                raw_voice = ""
            asset = CharacterAsset(
                path=path,
                name=str(item.get("name") or path.stem.replace("_", " ").title()).strip(),
                voice=raw_voice,
                notes=str(item.get("notes") or "").strip(),
            )
        else:
            raise TypeError(f"Unsupported character asset type: {type(item)!r}")

        if not asset.path.is_file():
            raise FileNotFoundError(f"Character image not found: {asset.path}")
        if not asset.voice:
            asset.voice = DEFAULT_CAST_VOICES[(idx - 1) % len(DEFAULT_CAST_VOICES)]
        elif asset.voice not in AVAILABLE_TTS_VOICES:
            asset.voice = DEFAULT_CAST_VOICES[(idx - 1) % len(DEFAULT_CAST_VOICES)]
        assets.append(asset)

    return assets


def _encode_image_data_url(image_path: Path, max_side: int = 1024) -> str:
    """Downscale if needed and encode an image as a base64 JPEG data URL for OpenAI Vision."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _normalize_plan(
    raw_plan: dict[str, Any],
    assets: Sequence[CharacterAsset],
    target_duration_seconds: float,
    clip_duration_seconds: float,
    chaining_mode: str,
    delivery_mode: str,
    aspect_ratio: str = "9:16",
    auto_characters: bool = False,
    language: str = "en",
) -> dict[str, Any]:
    """Validate and normalize OpenAI storyboard JSON so speaker cuts and chaining work reliably."""
    normalized_language = normalize_language(language)
    scene_durations = allocate_scene_durations(
        target_duration_seconds=target_duration_seconds,
        max_clip_duration_seconds=clip_duration_seconds,
    )
    num_clips = len(scene_durations)
    valid_names: dict[str, str] = {}
    char_by_name_lower: dict[str, CharacterAsset] = {}
    char_by_file: dict[str, CharacterAsset] = {}
    for a in assets:
        valid_names[a.image_file] = a.image_file
        valid_names[a.path.stem] = a.image_file
        char_by_name_lower[a.name.lower()] = a
        char_by_name_lower[a.path.stem.lower()] = a
        char_by_file[a.image_file] = a

    default_char = assets[0]
    raw_chars = raw_plan.get("characters") or []
    char_voice_by_name: dict[str, str] = {a.name.lower(): a.voice for a in assets}
    for rc in raw_chars:
        rc_name = str(rc.get("name") or "").strip().lower()
        rc_voice = str(rc.get("voice") or "").strip().lower()
        matched_asset = char_by_name_lower.get(rc_name)
        if matched_asset and matched_asset.voice:
            # Prefer user-assigned / deterministic cast voice over random LLM change.
            continue
        if rc_name and rc_voice in AVAILABLE_TTS_VOICES:
            char_voice_by_name[rc_name] = rc_voice

    scenes = list(raw_plan.get("scenes") or [])
    if not scenes:
        raise ValueError("OpenAI response did not include any scenes.")

    if len(scenes) > num_clips:
        scenes = scenes[:num_clips]
    while len(scenes) < num_clips:
        prev = scenes[-1]
        next_idx = len(scenes)
        scenes.append(
            {
                "scene_number": next_idx + 1,
                "duration_seconds": scene_durations[next_idx],
                "speaker": prev.get("speaker", default_char.name),
                "voice": prev.get("voice", default_char.voice),
                "voice_style": prev.get("voice_style", ""),
                "input_source": "previous_last_frame",
                "dialogue": "",
                "motion_prompt": prev.get(
                    "motion_prompt",
                    "Continue speaking expressively with subtle head and hand motion.",
                ),
                "negative_prompt": prev.get(
                    "negative_prompt",
                    "blurry, distorted face, extra limbs, static freeze, watermark",
                ),
                "end_pose_note": prev.get("end_pose_note", ""),
            }
        )

    normalized_scenes: list[dict[str, Any]] = []
    prev_speaker_key: str | None = None

    for idx, scene in enumerate(scenes, start=1):
        raw_source = str(scene.get("input_source") or "").strip()
        explicit_speaker = str(scene.get("speaker") or "").strip()
        matched_char = (
            char_by_name_lower.get(explicit_speaker.lower())
            if explicit_speaker
            else None
        )
        if not matched_char and raw_source in valid_names:
            matched_char = char_by_file.get(valid_names[raw_source])

        speaker_name = (
            matched_char.name
            if matched_char
            else (explicit_speaker or default_char.name)
        )
        speaker_key = speaker_name.lower()

        raw_voice = str(scene.get("voice") or "").strip().lower()
        if matched_char:
            scene_voice = matched_char.voice
        elif raw_voice in AVAILABLE_TTS_VOICES:
            scene_voice = raw_voice
        else:
            scene_voice = char_voice_by_name.get(speaker_key, default_char.voice)

        if idx == 1:
            if matched_char:
                input_source = valid_names.get(raw_source, matched_char.image_file)
            else:
                input_source = valid_names.get(raw_source, default_char.image_file)
        elif chaining_mode == "last_frame":
            input_source = "previous_last_frame"
        else:
            # In auto chaining mode, enforce cutting to the new speaker's image when speaker changes.
            if matched_char and prev_speaker_key and speaker_key != prev_speaker_key:
                input_source = matched_char.image_file
            elif raw_source in valid_names and (
                not matched_char or speaker_key != prev_speaker_key
            ):
                input_source = valid_names[raw_source]
            else:
                input_source = "previous_last_frame"

        prev_speaker_key = speaker_key
        spoken_text = str(
            scene.get("dialogue") or scene.get("narration") or ""
        ).strip()

        normalized_scenes.append(
            {
                "scene_number": idx,
                "duration_seconds": scene_durations[idx - 1],
                "speaker": speaker_name,
                "voice": scene_voice,
                "voice_style": str(scene.get("voice_style") or "").strip(),
                "input_source": input_source,
                "dialogue": spoken_text,
                "narration": spoken_text,
                "motion_prompt": str(
                    scene.get("motion_prompt")
                    or scene.get("video_prompt")
                    or "Character speaks naturally toward the camera with expressive facial and hand motion."
                ).strip(),
                "negative_prompt": str(
                    scene.get("negative_prompt")
                    or "blurry, distorted face, extra limbs, static freeze, watermark, text"
                ).strip(),
                "end_pose_note": str(scene.get("end_pose_note") or "").strip(),
            }
        )

    return {
        "title": str(raw_plan.get("title") or "Character Lip-Synced Sequential Video"),
        "total_target_seconds": round(sum(scene_durations), 1),
        "clip_duration_seconds": float(clip_duration_seconds),
        "chaining_mode": chaining_mode,
        "delivery_mode": delivery_mode,
        "language": normalized_language,
        "aspect_ratio": aspect_ratio,
        "auto_characters": bool(auto_characters),
        "characters": [
            {
                "name": a.name,
                "image_file": a.image_file,
                "voice": a.voice,
                "visual_summary": next(
                    (
                        str(rc.get("visual_summary") or "")
                        for rc in raw_chars
                        if str(rc.get("name") or "").strip().lower() == a.name.lower()
                    ),
                    a.notes,
                ),
            }
            for a in assets
        ],
        "scenes": normalized_scenes,
    }


def plan_sequential_scenes(
    story_text: str,
    character_images: Sequence[str | Path | dict[str, Any] | CharacterAsset],
    *,
    target_duration_seconds: float = 30.0,
    clip_duration_seconds: float = 4.8,
    chaining_mode: str = "auto",
    delivery_mode: str = "omniavatar",
    aspect_ratio: str = "9:16",
    language: str = "en",
    model: str | None = None,
    openai_api_key: str | None = None,
    include_vision: bool = True,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """Generate a sequential character-delivered storyboard plan using OpenAI."""
    if not story_text or not story_text.strip():
        raise ValueError("story_text cannot be empty.")
    if chaining_mode not in {"last_frame", "auto"}:
        raise ValueError("chaining_mode must be 'last_frame' or 'auto'.")
    if delivery_mode not in {"omniavatar", "latentsync", "narration"}:
        raise ValueError("delivery_mode must be 'omniavatar', 'latentsync', or 'narration'.")

    normalized_language = normalize_language(language)
    assets = normalize_character_assets(character_images)
    openai_client = client or OpenAI(api_key=get_openai_api_key(openai_api_key))
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    char_dicts = [
        {
            "image_file": a.image_file,
            "name": a.name,
            "voice": a.voice,
            "notes": a.notes,
        }
        for a in assets
    ]
    user_prompt = build_scene_planner_prompt(
        story_text=story_text,
        character_images=char_dicts,
        target_duration_seconds=target_duration_seconds,
        clip_duration_seconds=clip_duration_seconds,
        chaining_mode=chaining_mode,
        delivery_mode=delivery_mode,
        aspect_ratio=aspect_ratio,
        language=normalized_language,
    )

    if include_vision:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for asset in assets:
            user_content.append(
                {
                    "type": "text",
                    "text": f"Reference character image for '{asset.name}' ({asset.image_file}):",
                }
            )
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_url(asset.path)},
                }
            )
    else:
        user_content = user_prompt  # type: ignore[assignment]

    response = openai_client.chat.completions.create(
        model=selected_model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SCENE_PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.7,
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty response.")

    raw_plan = json.loads(content)
    return _normalize_plan(
        raw_plan=raw_plan,
        assets=assets,
        target_duration_seconds=target_duration_seconds,
        clip_duration_seconds=clip_duration_seconds,
        chaining_mode=chaining_mode,
        delivery_mode=delivery_mode,
        aspect_ratio=aspect_ratio,
        language=normalized_language,
    )
