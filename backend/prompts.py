"""Prompt templates for OpenAI sequential character-dialogue & lip-sync storyboarding."""

from __future__ import annotations

import math
from typing import Sequence

AVAILABLE_TTS_VOICES = (
    "ash",
    "echo",
    "onyx",
    "coral",
    "fable",
    "sage",
    "nova",
    "verse",
    "alloy",
    "shimmer",
)

SCENE_PLANNER_SYSTEM_PROMPT = """\
You are an expert AI video director, dialogue writer, and storyboard planner
specializing in talking-character Image-to-Video (I2V) & Lip-Sync storytelling.

You will be given:
1. An initial story or video concept from the user.
2. One or more character reference images along with each character's exact NAME and optional voice/notes.
3. A target total video duration (e.g. 30 seconds), per-clip duration (e.g. 4.8–5.0 seconds), and delivery mode.

Sequential generation works clip by clip:
- Clip 1 starts from the speaking/featured character's reference image.
- Consecutive clips of the SAME character use "previous_last_frame" so the character
  continues talking and moving smoothly from the ending frame of the previous clip.
- Whenever the active speaker or focal character CHANGES (when chaining_mode is 'auto'),
  set "input_source" to that new speaker's exact image_file so the camera cuts cleanly
  to their character image.

CRITICAL RULES FOR LIP-SYNCED CHARACTER DELIVERY:
1. In lip-sync modes ('omniavatar' or 'latentsync'), characters DELIVER THE STORY DIRECTLY
   as spoken first-person dialogue! Avoid third-person voiceover unless a scene has no speaking
   character (speaker = "Narrator").
2. Cast a consistent OpenAI voice for each character from:
   ash, echo, onyx, coral, fable, sage, nova, verse, alloy, shimmer.
   (Always keep any user-provided voice for that character unchanged.)
3. Keep each scene's spoken dialogue strictly within the clip's word budget so the character
   finishes speaking comfortably inside the clip without rushing or clipping at the cut.
4. For motion_prompt, focus on facial expression, natural talking mouth/jaw articulation,
   eye contact, head nods, and hand gestures matching the spoken line, keeping the face
   clearly visible for lip-sync.
5. Return ONLY valid JSON matching the exact schema requested.
"""


def build_scene_planner_prompt(
    story_text: str,
    character_images: Sequence[dict[str, str]],
    target_duration_seconds: float = 30.0,
    clip_duration_seconds: float = 4.8,
    chaining_mode: str = "auto",
    delivery_mode: str = "omniavatar",
    aspect_ratio: str = "9:16",
) -> str:
    """Build the user prompt instructing OpenAI to plan sequential character-delivered scenes."""
    num_clips = max(1, math.ceil(target_duration_seconds / clip_duration_seconds))
    # ~2.0 words/sec leaves clean breathing room at clip boundaries for natural lip-sync.
    max_words = max(4, int(round(clip_duration_seconds * 2.0)))

    char_lines = "\n".join(
        f"- name: {c['name']} | image_file: {c['image_file']}"
        + (f" | preferred_voice: {c['voice']}" if c.get("voice") else "")
        + (f" | notes: {c['notes']}" if c.get("notes") else "")
        for c in character_images
    )

    if chaining_mode == "last_frame":
        chaining_rule = (
            "- Scene 1 MUST set \"input_source\" to one of the provided character image_file values.\n"
            "- Scenes 2 through "
            f"{num_clips} MUST set \"input_source\" to \"previous_last_frame\" so every clip "
            "chains seamlessly from the previous clip's final frame."
        )
    else:
        chaining_rule = (
            "- Scene 1 MUST set \"input_source\" to the opening speaker's exact image_file.\n"
            "- Scenes 2 through "
            f"{num_clips}: if the SAME character continues speaking, set \"input_source\" to "
            "\"previous_last_frame\"; whenever a DIFFERENT character speaks next, set "
            "\"input_source\" to that new speaker's exact image_file."
        )

    if delivery_mode == "narration":
        speech_rule = (
            f"- Write concise third-person narrator voiceover in \"dialogue\" (5–{max_words} words) "
            "describing the scene."
        )
    else:
        speech_rule = (
            f"- Write first-person spoken lines in \"dialogue\" (4–{max_words} words max!) delivered "
            "directly by \"speaker\" so their lips and face animate to the words."
        )

    return f"""\
Create a sequential talking-character storyboard plan for the following story.

## Initial Story
{story_text.strip()}

## Provided Character Cast & Images
{char_lines}

## Video & Delivery Parameters
- Target total duration: ~{target_duration_seconds:.1f} seconds
- Duration per generated clip: {clip_duration_seconds:.1f} seconds
- Required number of sequential scenes/clips: {num_clips}
- Delivery mode: {delivery_mode}
- Target framing / aspect ratio: {aspect_ratio}

## Chaining & Speech Rules
{chaining_rule}
{speech_rule}

## Required JSON Output Schema
Return ONLY a JSON object with this structure:
{{
  "title": "Short descriptive title",
  "total_target_seconds": {target_duration_seconds:.1f},
  "clip_duration_seconds": {clip_duration_seconds:.1f},
  "characters": [
    {{
      "name": "Exact character name",
      "image_file": "exact filename from the provided list",
      "voice": "assigned OpenAI TTS voice from allowed list",
      "visual_summary": "Brief description of appearance observed in the image"
    }}
  ],
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": {clip_duration_seconds:.1f},
      "speaker": "Exact character name delivering this line (or 'Narrator')",
      "voice": "OpenAI voice matching that speaker",
      "voice_style": "Short acting instruction (e.g. 'Clever, warm, amused tone')",
      "input_source": "exact image_file when cutting to a character, or 'previous_last_frame' when continuing",
      "dialogue": "4-{max_words} spoken words delivered by the speaker",
      "motion_prompt": "Focused prompt describing talking facial expression, clear front/three-quarter face view, gestures, and subtle camera motion",
      "negative_prompt": "blurry, distorted face, extra limbs, static freeze, watermark, text overlay",
      "end_pose_note": "Pose/expression at clip end for smooth continuation"
    }}
  ]
}}
"""
