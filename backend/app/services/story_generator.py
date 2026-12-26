"""Generate a Telugu-first Tenali story and its English visual-planning translation."""

from __future__ import annotations

import json
import os
import random
from typing import Any

from openai import OpenAI

from app.core.config import get_openai_api_key, load_repo_env

SCENE_COUNT = 6
MAX_TELUGU_WORDS = 120
MAX_ENGLISH_WORDS = 150
ALLOWED_EMOTIONS = {"normal", "angry", "happy", "sad", "fearful"}


def _get_client(client: OpenAI | None) -> OpenAI:
    if client is not None:
        return client
    load_repo_env()
    return OpenAI(api_key=get_openai_api_key())


def _completion_json(
    client: OpenAI,
    prompt: str,
) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-6.2-sol"),
        messages=[
            {
                "role": "system",
                "content": "Return strictly valid JSON as requested.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"}
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty story response.")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("OpenAI returned a JSON value that is not an object.")
    return parsed


def _validate_story(
    story: dict[str, Any],
    *,
    require_english: bool,
) -> None:
    required_fields = ["title", "category", "characters", "scenes"]
    for field in required_fields:
        if not story.get(field):
            raise ValueError(f"Story is missing {field}.")

    if require_english and not story.get("english_title"):
        raise ValueError("Story is missing its English title.")

    scenes = story["scenes"]
    if not isinstance(scenes, list) or len(scenes) != SCENE_COUNT:
        raise ValueError(f"Expected exactly {SCENE_COUNT} story scenes.")

    telugu_word_count = 0
    english_word_count = 0
    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be a JSON object.")
        if scene.get("scene_number") != index:
            raise ValueError(
                f"Expected scene_number {index}, got "
                f"{scene.get('scene_number')}."
            )

        required = ["speaker", "emotion", "telugu_text", "visual_prompt"]
        if require_english:
            required.append("english_text")
        for field in required:
            if not isinstance(scene.get(field), str) or not scene[field].strip():
                raise ValueError(f"Scene {index} is missing valid {field}.")

        if scene["emotion"] not in ALLOWED_EMOTIONS:
            print(
                f"Warning: Unsupported emotion {scene['emotion']!r} "
                f"in scene {index}; using 'normal'."
            )
            scene["emotion"] = "normal"

        telugu_word_count += len(scene["telugu_text"].split())
        if require_english:
            english_word_count += len(scene["english_text"].split())

    if telugu_word_count > MAX_TELUGU_WORDS:
        raise ValueError(
            f"Telugu narration is {telugu_word_count} words; "
            f"the maximum is {MAX_TELUGU_WORDS}."
        )
    if require_english and english_word_count > MAX_ENGLISH_WORDS:
        print(
            f"Warning: English translation is {english_word_count} words; "
            f"recommended maximum is {MAX_ENGLISH_WORDS}. Continuing with "
            "the complete translation."
        )


def generate_story(
    initial_idea: str = "",
    *,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """Write the story in Telugu first, then translate it scene-by-scene."""
    openai_client = _get_client(client)
    random_seed = random.randint(1000, 999999)
    idea_instruction = (
        "Use this user-provided idea only as the story premise; keep the "
        "story original and follow all requirements below:\n"
        f"{json.dumps(initial_idea.strip(), ensure_ascii=False)}"
        if initial_idea.strip()
        else "Invent a fresh story premise."
    )

    telugu_prompt = f"""
Write an original, concise Telugu story for a 3D animated short video.
Random generation identifier: {random_seed}

Premise:
{idea_instruction}

Write the complete spoken story in Telugu first. Do not write English
dialogue or translate the story in this response. Follow a clear
six-scene narrative progression:

1. Opening: introduce the setting, main characters, and an intriguing problem.
2. Investigation: the lead character examines clues or reacts to the situation.
3. Complication: an unexpected twist or misleading assumption arises.
4. Turning point: a decisive clue or key moment changes the situation.
5. Setup: the character puts a clever plan or action into motion.
6. Resolution: the problem is resolved clearly with a memorable closing beat.

Use natural, clean Telugu with no repeated phrases or unnecessary English
words. Keep all six Telugu narration blocks tightly balanced at 16-20 words per
scene (at most {MAX_TELUGU_WORDS} whitespace-separated words total) so each
scene is spoken in ~10 seconds and the complete story lands right at 60 seconds.
Keep each scene crisp and directly connected.

Return only valid JSON in this shape. Character names and descriptions
and visual prompts must be in English; spoken story text must be Telugu.
Use exactly one supported lowercase emotion per scene:
normal, angry, happy, sad, fearful.

{{
  "title": "Telugu story title",
  "category": "3D Animated Story",
  "characters": [
    {{
      "name": "Lead character name",
      "description": "Physical appearance and clothing in English"
    }}
  ],
  "scenes": [
    {{
      "scene_number": 1,
      "speaker": "Narrator",
      "emotion": "normal",
      "telugu_text": "Telugu narration only",
      "visual_prompt": "Detailed English prompt for a polished stylized 3D animated scene"
    }}
  ]
}}

Visual prompts should describe a polished stylized 3D animated scene,
including character appearance, environment, camera movement, lighting,
actions, and the historical setting. Do not request live-action or
photorealistic rendering. Keep characters visually consistent across
scenes. Return exactly six scenes.
"""

    story = _completion_json(
        openai_client,
        telugu_prompt
    )
    _validate_story(story, require_english=False)

    translation_source = {
        "title": story["title"],
        "scenes": [
            {
                "scene_number": scene["scene_number"],
                "telugu_text": scene["telugu_text"],
            }
            for scene in story["scenes"]
        ],
    }
    translation_prompt = f"""
Translate this already-written Telugu story into clear, natural English.
This is a faithful translation, not a rewrite. Preserve every event,
clue, character, reveal, tone, and scene order; do not add or omit story
content. Aim for 120-160 spoken words, but preserve the complete meaning
even if the translation exceeds 180 words.
Translate the title and return the same six scene numbers.

Return only valid JSON in this shape:
{{
  "english_title": "English title",
  "scenes": [
    {{"scene_number": 1, "english_text": "Faithful English translation"}}
  ]
}}

Telugu source:
{json.dumps(translation_source, ensure_ascii=False)}
"""
    translation = _completion_json(
        openai_client,
        translation_prompt
    )
    translated_scenes = translation.get("scenes")
    if not isinstance(translated_scenes, list) or len(translated_scenes) != SCENE_COUNT:
        raise ValueError(
            f"Expected exactly {SCENE_COUNT} English translation scenes."
        )

    for index, (scene, translated_scene) in enumerate(
        zip(story["scenes"], translated_scenes),
        start=1,
    ):
        if not isinstance(translated_scene, dict):
            raise ValueError(f"English translation scene {index} is invalid.")
        if translated_scene.get("scene_number") != index:
            raise ValueError(
                f"English translation has an incorrect scene number at {index}."
            )
        scene["english_text"] = translated_scene.get("english_text", "")

    story["english_title"] = translation.get("english_title", "")
    _validate_story(story, require_english=True)
    return story
