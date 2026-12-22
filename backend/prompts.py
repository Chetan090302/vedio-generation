"""Prompt templates for OpenAI character casting, storyboarding, and duration allocation."""

from __future__ import annotations

import math
from typing import Sequence

AVAILABLE_LANGUAGES = ("en", "te")

AVAILABLE_TTS_VOICES = (
    "marin",
    "cedar",
    "ash",
    "echo",
    "coral",
    "sage",
    "verse",
    "ballad",
    "alloy",
    "shimmer",
    "onyx",
    "fable",
    "nova",
)


def normalize_language(language: str | None) -> str:
    """Normalize language string to 'en' (English) or 'te' (Telugu)."""
    low = str(language or "en").strip().lower()
    if low in {"te", "telugu", "తెలుగు"}:
        return "te"
    return "en"

MALE_TTS_VOICES = ("cedar", "ash", "echo", "onyx", "verse", "ballad", "fable")
FEMALE_TTS_VOICES = ("marin", "coral", "nova", "shimmer", "sage")
NEUTRAL_TTS_VOICES = ("alloy",)

STORY_CAST_SYSTEM_PROMPT = """\
You are an expert casting director and character concept artist for AI talking-character videos.

Given only a story and a target video length in seconds:
1. Identify the distinct speaking or focal characters required to tell the story visually.
   - Keep the cast focused (typically 1 to 3 characters, at most 4 for longer stories) so each character
     has clear screen time within the requested video duration.
   - If the story has no explicit names, invent memorable, fitting character names.
2. Identify each character's gender ("male", "female", or "neutral") and cast a DISTINCT,
   GENDER-MATCHED OpenAI voice:
   - MALE characters MUST use a male voice: cedar, ash, echo, onyx, verse, ballad, fable
     (prefer cedar, ash, or echo). NEVER assign marin, coral, nova, shimmer, or sage to a male.
   - FEMALE characters MUST use a female voice: marin, coral, nova, shimmer, sage
     (prefer marin or coral). NEVER assign cedar, ash, echo, onyx, verse, ballad, or fable to a female.
   - NEUTRAL / robotic characters may use: alloy (or matching persona).
3. Define ONE cohesive shared_visual_style (medium, color palette, cinematic era, lighting) so every
   character portrait looks like it belongs to the same film.
4. For each character, write a rich portrait_prompt for OpenAI image generation:
   - Depict ONE single character only (no split screens, no crowd focus, no text overlays or watermarks).
   - Frame as a clear head-and-shoulders or chest-up portrait facing toward or slightly three-quarter
     toward the camera, with an unobstructed face, visible eyes, and relaxed closed or softly parted
     mouth suitable for realistic lip-sync animation.
   - Include clothing, age, expression, and story-appropriate atmospheric background.
5. Return ONLY valid JSON matching the exact requested schema.
"""


def allocate_scene_durations(
    target_duration_seconds: float,
    max_clip_duration_seconds: float,
) -> list[float]:
    """Split user-requested target seconds into clips <= max_clip_duration_seconds."""
    target = max(0.5, float(target_duration_seconds))
    cap = max(0.5, float(max_clip_duration_seconds))
    num_clips = max(1, math.ceil((target / cap) - 1e-6))
    total_tenths = max(num_clips * 5, int(round(target * 10)))
    cap_tenths = max(5, int(round(cap * 10)))
    total_tenths = min(total_tenths, num_clips * cap_tenths)
    base_tenths, remainder = divmod(total_tenths, num_clips)
    return [
        round((base_tenths + (1 if i < remainder else 0)) / 10.0, 1)
        for i in range(num_clips)
    ]


def build_story_cast_prompt(
    story_text: str,
    target_duration_seconds: float = 30.0,
) -> str:
    """Build prompt asking OpenAI to extract characters and image-gen prompts from story text."""
    max_chars = 2 if target_duration_seconds <= 12.0 else (3 if target_duration_seconds <= 40.0 else 4)
    return f"""\
Design the character cast for a {target_duration_seconds:.1f}-second lip-synced story video.

## Story
{story_text.strip()}

## Constraints
- Select 1 to {max_chars} main characters (never create more characters than can meaningfully speak
  in {target_duration_seconds:.1f} seconds).
- Use concise safe names (e.g., "Elena", "Captain Reyes").
- Assign each character a distinct voice from: {", ".join(AVAILABLE_TTS_VOICES)}.
- Write each portrait_prompt so it produces a clean, crisp, single-character cinematic portrait
  optimized for front/three-quarter talking-head lip-sync animation (no text, no collage).

## Required JSON Output Schema
{{
  "shared_visual_style": "Cohesive cinematic visual aesthetic across all portraits",
  "characters": [
    {{
      "name": "Character Name",
      "gender": "male | female | neutral",
      "voice": "gender-matched OpenAI voice (male: cedar/ash/echo/onyx/verse/ballad/fable; female: marin/coral/nova/shimmer/sage)",
      "role": "Brief role/personality summary in the story",
      "portrait_prompt": "Detailed single-character portrait prompt matching shared_visual_style"
    }}
  ]
}}
"""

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
2. Cast a consistent, GENDER-MATCHED OpenAI voice for each character:
   - MALE characters MUST use: cedar, ash, echo, onyx, verse, ballad, fable.
   - FEMALE characters MUST use: marin, coral, nova, shimmer, sage.
   - NEUTRAL / robots may use: alloy.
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
    language: str = "en",
) -> str:
    """Build the user prompt instructing OpenAI to plan sequential character-delivered scenes."""
    lang = normalize_language(language)
    scene_durations = allocate_scene_durations(target_duration_seconds, clip_duration_seconds)
    num_clips = len(scene_durations)
    avg_clip_seconds = sum(scene_durations) / num_clips
    # Leave clean breathing room at clip boundaries for natural lip-sync articulation.
    words_per_sec = 1.7 if lang == "te" else 2.0
    max_words = max(3, int(round(avg_clip_seconds * words_per_sec)))
    duration_breakdown = ", ".join(f"Scene {i}: {d:.1f}s" for i, d in enumerate(scene_durations, start=1))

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

    if lang == "te":
        lang_rule = (
            "- Spoken audio language is TELUGU ('te'). Write ALL words in \"dialogue\" in natural, "
            "conversational TELUGU SCRIPT (తెలుగు లిపి, e.g. 'నమస్కారం రాజా, ఈ రహస్యం చూడండి!'), even if "
            "the input story above was written in English.\n"
            "- Keep \"motion_prompt\", \"voice_style\", \"negative_prompt\", \"end_pose_note\", and JSON keys in English."
        )
        sample_dialogue = f"3-{max_words} natural Telugu script (తెలుగు) words delivered by the speaker"
    else:
        lang_rule = (
            "- Spoken audio language is ENGLISH ('en'). Write ALL words in \"dialogue\" in natural English."
        )
        sample_dialogue = f"4-{max_words} spoken words delivered by the speaker"

    if delivery_mode == "narration":
        speech_rule = (
            f"- Write concise third-person narrator voiceover in \"dialogue\" (3–{max_words} words) "
            "describing the scene.\n"
            + lang_rule
        )
    else:
        speech_rule = (
            f"- Write first-person spoken lines in \"dialogue\" (3–{max_words} words max!) delivered "
            "directly by \"speaker\" so their lips and face animate cleanly to the words.\n"
            + lang_rule
        )

    return f"""\
Create a sequential talking-character storyboard plan for the following story.

## Initial Story
{story_text.strip()}

## Provided Character Cast & Images
{char_lines}

## Video & Delivery Parameters
- Audio & dialogue language: {"Telugu (te)" if lang == "te" else "English (en)"}
- Target total duration: {sum(scene_durations):.1f} seconds (per user request: {target_duration_seconds:.1f}s)
- Clip duration budget: {avg_clip_seconds:.1f} seconds average (breakdown: {duration_breakdown})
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
  "language": "{lang}",
  "total_target_seconds": {sum(scene_durations):.1f},
  "clip_duration_seconds": {clip_duration_seconds:.1f},
  "characters": [
    {{
      "name": "Exact character name",
      "image_file": "exact filename from the provided list",
      "voice": "assigned TTS voice from allowed list",
      "visual_summary": "Brief description of appearance observed in the image"
    }}
  ],
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": {scene_durations[0]:.1f},
      "speaker": "Exact character name delivering this line (or 'Narrator')",
      "voice": "TTS voice matching that speaker",
      "voice_style": "Short acting instruction (e.g. 'Clever, warm, amused tone')",
      "input_source": "exact image_file when cutting to a character, or 'previous_last_frame' when continuing",
      "dialogue": "{sample_dialogue}",
      "motion_prompt": "Focused prompt describing talking facial expression, clear front/three-quarter face view, gestures, and subtle camera motion",
      "negative_prompt": "blurry, distorted face, extra limbs, static freeze, watermark, text overlay",
      "end_pose_note": "Pose/expression at clip end for smooth continuation"
    }}
  ]
}}
"""
