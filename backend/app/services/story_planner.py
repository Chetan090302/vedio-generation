"""OpenAI planner for a Telugu story and six continuous 3D animated scenes."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Sequence

from openai import OpenAI

from app.core.config import (
    SCENE_COUNT,
    SCENE_DURATION_SECONDS,
    TOTAL_VIDEO_SECONDS,
    get_openai_api_key,
    get_static_characters,
)
from app.core.prompts import (
    EXPAND_STORY_SYSTEM_PROMPT,
    SCENE_BREAKDOWN_SYSTEM_PROMPT,
    build_expand_story_prompt,
    build_scene_breakdown_prompt,
    merge_negative_prompt,
)

COMPOSITE_PREFIX = "composite:"

_EXTRA_PEOPLE_KEYWORDS = (
    "crowd", "people", "villager", "villagers", "minister", "ministers", "guard", "guards",
    "soldier", "soldiers", "merchant", "merchants", "court", "courtier", "courtiers",
    "servant", "servants", "messenger", "thief", "thieves", "woman", "women", "child", "children",
    "bystander", "spectator", "audience", "guest", "guests", "friend", "friends", "family",
)
_BANNED_VIDEO_PHRASES = (
    (re.compile(r"\b(morphs?|transforms?)\s+into\b", re.I), "gestures beside"),
    (re.compile(r"\b(teleports?|vanishes?\s+into\s+thin\s+air)\b", re.I), "steps out of frame"),
    (re.compile(r"\b(says|speaks|talks|whispers|shouts|yells|screams|mutters|replies)\b", re.I), "gestures silently"),
    (re.compile(r"\bopen\s+mouth\b", re.I), "closed mouth"),
)


def _story_requests_extras(story_text: str) -> bool:
    low = story_text.lower()
    return any(re.search(rf"\b{kw}\b", low) for kw in _EXTRA_PEOPLE_KEYWORDS)


def _sanitize_motion_prompt(text: str, *, max_words: int) -> str:
    """Scrub hallucination/lip-movement triggers and cap word count before video generation."""
    cleaned = str(text or "").strip()
    for pattern, repl in _BANNED_VIDEO_PHRASES:
        cleaned = pattern.sub(repl, cleaned)
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:") + "."
    return cleaned


def _match_character(raw: str, characters: Sequence[dict[str, str]]) -> dict[str, str] | None:
    key = raw.strip().lower()
    if not key:
        return None
    for c in characters:
        if key == c["name"].lower() or key == c["image_file"].lower() or key == c["id"].lower():
            return c
    for c in characters:
        if any(part in c["name"].lower() for part in key.split() if len(part) >= 4):
            return c
    return None


def _resolve_characters_in_frame(
    raw_scene: dict[str, Any],
    characters: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """Resolve 1 or both static characters appearing in a scene."""
    resolved: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    raw_list = raw_scene.get("characters_in_frame")
    candidates: list[str] = []
    if isinstance(raw_list, list):
        candidates.extend(str(x) for x in raw_list if str(x).strip())
    elif isinstance(raw_list, str) and raw_list.strip():
        candidates.extend(p.strip() for p in raw_list.replace("+", ",").replace(" and ", ",").split(",") if p.strip())

    # Fallback fields for compatibility
    for field in ("character", "image_file"):
        if not candidates and raw_scene.get(field):
            candidates.append(str(raw_scene[field]))

    # If explicitly flagged two_shot with only 1 candidate, include all static characters.
    framing_low = str(raw_scene.get("framing") or "").strip().lower()
    for cand in candidates:
        matched = _match_character(cand, characters)
        if matched and matched["id"] not in seen_ids:
            resolved.append(matched)
            seen_ids.add(matched["id"])

    if framing_low in {"two_shot", "two-shot", "both", "group"} and len(resolved) < 2:
        for ch in characters:
            if ch["id"] not in seen_ids:
                resolved.append(ch)
                seen_ids.add(ch["id"])

    if not resolved:
        resolved.append(characters[0])
    return resolved


def expand_story_verbose(
    story_text: str,
    characters: Sequence[dict[str, str]],
    *,
    client: OpenAI | None = None,
    model: str | None = None,
) -> str:
    """Expand the story into verbose visual direction for a stylized 3D animation."""
    if not story_text or not story_text.strip():
        raise ValueError("Please enter an initial story.")
    openai_client = client or OpenAI(api_key=get_openai_api_key())
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-6.2-sol")

    response = openai_client.chat.completions.create(
        model=selected_model,
        messages=[
            {"role": "system", "content": EXPAND_STORY_SYSTEM_PROMPT},
            {"role": "user", "content": build_expand_story_prompt(story_text, characters)},
        ],
        max_completion_tokens=1600,
    )
    expanded = (response.choices[0].message.content or "").strip()
    if not expanded:
        raise RuntimeError("OpenAI returned an empty expanded story.")
    return expanded


def _normalize_scene_plan(
    raw_plan: dict[str, Any],
    *,
    initial_story: str,
    expanded_story: str,
    characters: Sequence[dict[str, str]],
) -> dict[str, Any]:
    raw_scenes = list(raw_plan.get("scenes") or [])
    if not raw_scenes:
        raise ValueError("OpenAI returned no scenes.")

    if len(raw_scenes) > SCENE_COUNT:
        raw_scenes = raw_scenes[:SCENE_COUNT]
    while len(raw_scenes) < SCENE_COUNT:
        prev = raw_scenes[-1]
        raw_scenes.append(
            {
                "scene_number": len(raw_scenes) + 1,
                "duration_seconds": SCENE_DURATION_SECONDS,
                "framing": prev.get("framing", "two_shot"),
                "characters_in_frame": prev.get(
                    "characters_in_frame",
                    [c["name"] for c in characters],
                ),
                "summary": prev.get("summary", "Continuation of the royal scene."),
                "previous_beat": prev.get("end_state", ""),
                "camera": prev.get("camera", "Slow cinematic pull-back"),
                "first_half_prompt": prev.get(
                    "second_half_prompt",
                    prev.get("motion_prompt", "Smooth cinematic continuation."),
                ),
                "second_half_prompt":                 "Gentle animated camera drift as the scene settles into a dignified royal tableau.",
                "end_state": prev.get("end_state", "Poised royal closing frame."),
                "negative_prompt": prev.get(
                    "negative_prompt",
                    "blurry, distorted face, extra limbs, morphing identity, static freeze, watermark, text, subtitles",
                ),
            }
        )

    raw_bible = raw_plan.get("visual_bible") or {}
    raw_anchors = raw_bible.get("character_anchors") or {}
    visual_bible = {
        "style": str(
            raw_bible.get("style")
            or "Polished stylized 3D animated South Indian historical feature, expressive character designs, detailed modeled materials, soft global illumination, rich golden-amber and crimson palette, smooth fluid animation."
        ).strip(),
        "setting": str(
            raw_bible.get("setting")
            or "Grand Vijayanagara sandstone royal court with carved pillars, glowing brass oil lamps, subtle drifting incense haze."
        ).strip(),
        "character_anchors": {
            c["name"]: str(
                raw_anchors.get(c["name"])
                or c.get("description")
                or f"Exact likeness and royal attire of {c['name']}."
            ).strip()
            for c in characters
        },
        "supporting_characters": str(raw_bible.get("supporting_characters") or "").strip(),
    }

    scenes: list[dict[str, Any]] = []
    prev_signature: str | None = None
    prev_end_state = "Opening shot"

    for idx, sc in enumerate(raw_scenes, start=1):
        matched_chars = _resolve_characters_in_frame(sc, characters)
        char_names = [c["name"] for c in matched_chars]
        char_files = [c["image_file"] for c in matched_chars]
        framing = "two_shot" if len(matched_chars) >= 2 else "single"
        signature = "|".join(c["id"] for c in matched_chars)

        if idx > 1 and signature == prev_signature:
            input_source = "previous_last_frame"
        elif len(char_files) >= 2:
            input_source = COMPOSITE_PREFIX + "+".join(char_files)
        else:
            input_source = char_files[0]

        first_half = str(
            sc.get("first_half_prompt") or sc.get("motion_prompt") or ""
        ).strip()
        if not first_half:
            first_half = (
                f"Stylized 3D animated shot featuring {' and '.join(char_names)} inside the golden Vijayanagara "
                "palace court, expressive character acting, smooth animation and camera motion."
            )
        second_half = str(
            sc.get("second_half_prompt") or sc.get("continuation_prompt") or ""
        ).strip() or (
            f"Continuing seamlessly, {' and '.join(char_names)} complete the expressive beat "
            "with poised body language and gentle golden lamp shimmer."
        )
        # Hard generation-time guardrails: scrub lip/morph triggers, cap prompt overload,
        # and drop unrequested extra characters that cause face/limb hallucinations.
        first_half = _sanitize_motion_prompt(first_half, max_words=115)
        second_half = _sanitize_motion_prompt(second_half, max_words=95)
        raw_supporting = str(sc.get("supporting_cast") or "").strip()
        supporting_cast = raw_supporting if _story_requests_extras(initial_story) else ""

        end_state = str(sc.get("end_state") or "").strip() or "Poised royal posture held cleanly."
        prev_beat = str(sc.get("previous_beat") or "").strip() or (
            "Opening shot" if idx == 1 else prev_end_state
        )

        scenes.append(
            {
                "scene_number": idx,
                "duration_seconds": SCENE_DURATION_SECONDS,
                "framing": framing,
                "characters_in_frame": char_names,
                "character": " + ".join(char_names),
                "image_files": char_files,
                "image_file": char_files[0],
                "input_source": input_source,
                "supporting_cast": supporting_cast,
                "summary": str(sc.get("summary") or "").strip(),
                "previous_beat": prev_beat,
                "camera": str(sc.get("camera") or "Smooth slow dolly-in").strip(),
                "first_half_prompt": first_half,
                "second_half_prompt": second_half,
                "end_state": end_state,
                "negative_prompt": merge_negative_prompt(
                    sc.get("negative_prompt")
                    or "blurry, distorted face, deformed background faces, extra limbs, morphing identity, duplicate person, split screen border, static freeze, watermark, text, subtitles"
                ),
            }
        )
        prev_signature = signature
        prev_end_state = end_state

    return {
        "title": str(raw_plan.get("title") or "Story Builder Film"),
        "initial_story": initial_story.strip(),
        "expanded_story": expanded_story,
        "visual_bible": visual_bible,
        "total_duration_seconds": TOTAL_VIDEO_SECONDS,
        "scene_duration_seconds": SCENE_DURATION_SECONDS,
        "characters": [
            {
                "id": c["id"],
                "name": c["name"],
                "image_file": c["image_file"],
                "image_url": c["image_url"],
                "description": c.get("description", ""),
            }
            for c in characters
        ],
        "scenes": scenes,
    }


def plan_60s_story(
    story_text: str,
    *,
    characters: Sequence[dict[str, str]] | None = None,
    client: OpenAI | None = None,
    model: str | None = None,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Expand the story, then direct it into six continuous stylized 3D animated scenes."""
    if not story_text or not story_text.strip():
        raise ValueError("Please enter an initial story.")

    cast = list(characters) if characters is not None else get_static_characters()
    openai_client = client or OpenAI(api_key=get_openai_api_key())
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-6.2-sol")

    if on_status:
        on_status("Step 1/2: Expanding your story into rich cinematic detail with OpenAI...")
    expanded_story = expand_story_verbose(
        story_text,
        cast,
        client=openai_client,
        model=selected_model,
    )

    if on_status:
        on_status("Step 2/2: Directing six 3D animated scenes with character staging...")

    user_prompt = build_scene_breakdown_prompt(expanded_story, cast)
    response = openai_client.chat.completions.create(
        model=selected_model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SCENE_BREAKDOWN_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=12000,
    )
    choice = response.choices[0]
    content = choice.message.content or ""
    if not content.strip():
        finish_reason = getattr(choice, "finish_reason", None) or "unknown"
        raise RuntimeError(
            "OpenAI returned an empty scene breakdown "
            f"(finish_reason={finish_reason})."
        )

    try:
        raw_plan = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"OpenAI returned invalid scene breakdown JSON: {exc}") from exc
    return _normalize_scene_plan(
        raw_plan,
        initial_story=story_text,
        expanded_story=expanded_story,
        characters=cast,
    )
