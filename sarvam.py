
from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from openai import OpenAI
from sarvamai import SarvamAI


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Models
OPENAI_MODEL = "gpt-4.1-mini"
SARVAM_MODEL = "bulbul:v4-flash"
LANGUAGE_CODE = "te-IN"

# Set the exact Telugu persona ID from Sarvam's voice catalog
TELUGU_SPEAKER = "kavitha_te_narration"

LANGUAGE_CODE = "te-IN"

SAMPLE_RATE = 24000

# Duration
TARGET_DURATION = 60
MAX_DURATION = float(TARGET_DURATION)
SCENE_COUNT = 6

# Audio
TELUGU_PACE = 1.1

# Output directories
OUTPUT_DIR = BASE_DIR / "output"
AUDIO_DIR = OUTPUT_DIR / "audio"
VIDEO_DIR = OUTPUT_DIR / "video"

FINAL_VIDEO = OUTPUT_DIR / "final_youtube_short.mp4"

# FFmpeg executable
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Random story selection
STORY_CATEGORIES = [
    "Tenali Raman and Vijayanagara"
]

# Emotion profiles
EMOTION_PROFILES = {
    "normal": {
        "temperature": 0.35,
        "pitch": 0.0,
        "loudness": 1.10,
        "gain_db": 0.0,
    },
    "angry": {
        "temperature": 0.50,
        "pitch": 0.05,
        "loudness": 1.15,
        "gain_db": 0.0,
    },
    "happy": {
        "temperature": 0.50,
        "pitch": 0.05,
        "loudness": 1.08,
        "gain_db": 0.0,
    },
    "sad": {
        "temperature": 0.35,
        "pitch": -0.05,
        "loudness": 0.95,
        "gain_db": 0.0,
    },
    "fearful": {
        "temperature": 0.45,
        "pitch": 0.05,
        "loudness": 1.05,
        "gain_db": 0.0,
    },
}

_openai_client: OpenAI | None = None
_sarvam_client: SarvamAI | None = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY or OPENAI_KEY missing in .env")
        _openai_client = OpenAI(api_key=api_key)
    return _openai_client


def _get_sarvam_client() -> SarvamAI:
    global _sarvam_client
    if _sarvam_client is None:
        api_key = os.getenv("SARVAM_API_KEY")
        if not api_key:
            raise ValueError("SARVAM_API_KEY missing in .env")
        _sarvam_client = SarvamAI(api_subscription_key=api_key)
    return _sarvam_client


# ============================================================
# 2. OPENAI: GENERATE RANDOM STORY
# ============================================================

def generate_story(*, client: OpenAI | None = None) -> dict[str, Any]:

    category = random.choice(STORY_CATEGORIES)

    random_seed = random.randint(1000, 999999)

    print("\nGenerating a new random story...")
    print("Category:", category)

    prompt = f"""
You are an expert short-video storyteller.

Generate an ORIGINAL, engaging story for a YouTube Short.

Story category: {category}

Random generation identifier: {random_seed}

STRICT REQUIREMENTS:

1. The complete narration must fit approximately 50-55 seconds.
2. Use approximately 85-105 English spoken words.
3. Never exceed 110 English spoken words.
4. The story must have a clear beginning, problem, solution,
   and satisfying ending.
5. Use natural, simple English.
6. Create exactly 6 scenes, one for each 10-second video scene.
7. Each scene should contain short dialogue or narration.
8. Every scene must have an appropriate emotion.
9. Provide detailed visual prompts for cinematic video generation.
10. Maintain character consistency across scenes.
11. Include the character speaking in the dialogue when appropriate.
12. Avoid long introductions.
13. End with a short moral or memorable conclusion.
14. Do not include timestamps in dialogue.
15. Telugu translation must preserve the complete meaning.
16. Telugu must sound natural to native Telugu speakers.

IMPORTANT:

Generate the English story first, then provide the Telugu
translation for each individual scene.

Return ONLY valid JSON in this structure:

{{
  "title": "Story title",
  "category": "Story category",
  "characters": [
    {{
      "name": "Character name",
      "description": "Physical appearance and clothing"
    }}
  ],
  "scenes": [
    {{
      "scene_number": 1,
      "speaker": "Narrator",
      "emotion": "normal",
      "english_text": "English dialogue",
      "telugu_text": "Telugu translation",
      "visual_prompt": "Detailed cinematic video prompt"
    }}
  ]
}}

Allowed emotions:
normal, angry, happy, sad, fearful.

The visual prompts must describe:
- Character appearance
- Environment
- Camera movement
- Lighting
- Actions
- Historical setting where relevant

Keep the characters visually consistent throughout the story.
"""

    response = (client or _get_openai_client()).chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You generate original short stories "
                    "and return strictly valid JSON."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        response_format={
            "type": "json_object"
        },
        temperature=0.9,
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty story.")
    story = json.loads(content)

    validate_story(story)

    return story


# ============================================================
# 3. VALIDATE STORY
# ============================================================

def validate_story(story: dict[str, Any]) -> None:

    if not story.get("title"):
        raise ValueError("Story is missing a title.")

    if not story.get("scenes"):
        raise ValueError("Story contains no scenes.")

    if len(story["scenes"]) != SCENE_COUNT:
        raise ValueError(f"Expected exactly {SCENE_COUNT} scenes.")

    allowed_emotions = set(EMOTION_PROFILES)

    english_words = 0

    for index, scene in enumerate(story["scenes"], start=1):

        required = [
            "english_text",
            "telugu_text",
            "visual_prompt",
            "emotion",
        ]

        for key in required:
            if not scene.get(key):
                raise ValueError(
                    f"Scene {index} is missing {key}"
                )

        if scene["emotion"] not in allowed_emotions:
            scene["emotion"] = "normal"

        english_words += len(
            scene["english_text"].split()
        )

    if english_words > 110:
        raise ValueError(
            f"Story is too long: {english_words} words. "
            "Regenerate a shorter story."
        )

    print("Story validation successful.")
    print("English words:", english_words)
    print("Total scenes:", len(story["scenes"]))


# ============================================================
# 4. SAVE STORY
# ============================================================

def save_story(story: dict) -> None:

    story_path = OUTPUT_DIR / "story.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    story_path.write_text(
        json.dumps(
            story,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("Story saved:", story_path)


def translate_to_telugu(text: str) -> str:
    source_text = text.strip()
    if not source_text:
        raise ValueError("Text to translate cannot be empty.")

    response = _get_sarvam_client().text.translate(
        input=source_text,
        source_language_code="en-IN",
        target_language_code=LANGUAGE_CODE,
        model="sarvam-translate:v1",
        output_script="fully-native",
    )
    translated_text = response.translated_text.strip()
    if not translated_text:
        raise RuntimeError("Sarvam returned an empty Telugu translation.")
    return translated_text


# ============================================================
# 5. GENERATE TELUGU AUDIO USING SARVAM
# ============================================================

def generate_telugu_audio(
    text: str,
    emotion: str,
    output_path: Path,
) -> None:

    if not TELUGU_SPEAKER:
        raise ValueError(
            "Set SARVAM_TELUGU_PERSONA_ID in .env"
        )

    profile = EMOTION_PROFILES.get(
        emotion,
        EMOTION_PROFILES["normal"],
    )

    response = _get_sarvam_client().text_to_speech.convert(
        text=text,
        language_code="te-IN",
        model="bulbul:v4-flash",
        speaker=TELUGU_SPEAKER,
        pace=TELUGU_PACE,
        pitch=profile["pitch"],
        loudness=profile["loudness"],
        temperature=profile["temperature"],
        speech_sample_rate=24000,
    )

    if not response.audios:
        raise RuntimeError(
            "Sarvam Bulbul V4 Flash returned empty audio."
        )

    audio_bytes = base64.b64decode(
        response.audios[0]
    )

    audio, sample_rate = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, "
            f"received {sample_rate} Hz"
        )

    gain = 10 ** (profile["gain_db"] / 20)
    audio *= gain

    audio = (
        np.tanh(audio * 1.10)
        / np.tanh(1.10)
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    print(
        f"Telugu audio generated using "
        f"{SARVAM_MODEL} | {TELUGU_SPEAKER}"
    )



# ============================================================
# 6. ENGLISH AUDIO GENERATION
# ============================================================

def generate_english_audio(
    text: str,
    emotion: str,
    output_path: Path,
) -> None:

    """
    PLACEHOLDER:

    Connect your English TTS provider here.

    Requirements:
    1. Accept English dialogue.
    2. Accept emotion.
    3. Generate English speech.
    4. Save audio as WAV.
    5. Use 24000 Hz or another supported rate.

    This English audio is supplied to your video-generation
    provider as the scene's audio/reference input.

    Example integration:
        ElevenLabs
        OpenAI TTS
        Google Cloud TTS

    Replace this function with your provider's API.
    """

    raise NotImplementedError(
        "Implement your English TTS provider here."
    )


# ============================================================
# 7. VIDEO GENERATION
# ============================================================

def generate_video_clip(
    visual_prompt: str,
    english_audio_path: Path,
    duration_seconds: float,
    scene_index: int,
    output_path: Path,
) -> Path:

    """
    PLACEHOLDER:

    Connect your AI video-generation provider here.

    INPUT:
        visual_prompt:
            Cinematic scene description.

        english_audio_path:
            English dialogue audio for this scene.

        duration_seconds:
            Desired scene duration.

        scene_index:
            Current scene number.

        output_path:
            Location where the generated MP4 must be saved.

    IMPORTANT:

    Pass english_audio_path to your video-generation provider
    if it supports audio-conditioned video generation.

    If your provider accepts only text prompts, pass the
    visual_prompt and use the English audio as a timing/reference
    input where supported.

    RETURN:
        Path to the generated MP4 clip.

    The generated clip must contain video.
    Its original audio will not be used in the final video.
    """

    raise NotImplementedError(
        "Implement your AI video-generation provider here."
    )


# ============================================================
# 8. GET AUDIO DURATION
# ============================================================

def get_audio_duration(path: Path) -> float:

    audio, sample_rate = sf.read(path)

    return len(audio) / sample_rate


# ============================================================
# 9. GET VIDEO DURATION
# ============================================================

def get_video_duration(path: Path) -> float:

    result = subprocess.run(
        [
            FFMPEG,
            "-i",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        result.stderr,
    )
    if not match:
        raise RuntimeError(f"Could not determine video duration for {path}.")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


# ============================================================
# 10. CONCATENATE TELUGU AUDIO
# ============================================================

def combine_telugu_audio(
    audio_paths: list[Path],
    output_path: Path,
) -> None:

    all_audio = []

    for path in audio_paths:

        audio, sample_rate = sf.read(
            path,
            dtype="float32",
        )

        if sample_rate != SAMPLE_RATE:
            raise ValueError("Audio sample rate mismatch.")

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        all_audio.append(audio)

    # Join scenes
    final_audio = np.concatenate(all_audio)

    # Normalize peak
    peak = float(np.max(np.abs(final_audio)))

    if peak > 0:

        target_peak = 10 ** (-1.0 / 20)

        final_audio *= target_peak / peak

    final_audio = np.clip(
        final_audio,
        -1.0,
        1.0,
    )

    sf.write(
        output_path,
        final_audio,
        SAMPLE_RATE,
        subtype="PCM_16",
    )


# ============================================================
# 11. FIT AUDIO TO 60 SECONDS
# ============================================================

def fit_audio_duration(
    input_path: Path,
    output_path: Path,
) -> float:

    duration = get_audio_duration(input_path)

    if duration <= MAX_DURATION:

        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-i", str(input_path),
                "-c:a", "pcm_s16le",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )

        return duration

    # Slightly speed up audio to fit the maximum duration.
    speed = duration / MAX_DURATION

    print(
        f"Audio duration {duration:.2f}s. "
        f"Adjusting playback speed to {speed:.3f}x."
    )

    if speed > 1.35:
        raise RuntimeError(
            "Telugu narration is too long. "
            "Generate a shorter story."
        )

    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i", str(input_path),
            "-filter:a", f"atempo={speed:.6f}",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )

    return get_audio_duration(output_path)


# ============================================================
# 12. CONCATENATE VIDEO CLIPS
# ============================================================

def combine_video_clips(
    video_paths: list[Path],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = VIDEO_DIR / "concat_list.txt"
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    lines = []

    for path in video_paths:

        escaped = str(path.resolve()).replace(
            "'", "'\\''"
        )

        lines.append(f"file '{escaped}'")

    concat_file.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-an",
            "-c:v", "libx264",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ],
        check=True,
    )


# ============================================================
# 13. CREATE FINAL MP4
# ============================================================

def create_final_video(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:

    video_duration = get_video_duration(video_path)
    audio_duration = get_audio_duration(audio_path)

    if video_duration <= 0 or audio_duration <= 0:
        raise RuntimeError("Invalid video or audio duration.")

    print("\nFinal synchronization")
    print("Video duration:", round(video_duration, 2))
    print("Audio duration:", round(audio_duration, 2))

    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i", str(video_path),
            "-i", str(audio_path),

            "-map", "0:v:0",
            "-map", "1:a:0",

            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,"
                   "crop=1080:1920,setsar=1",

            "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,apad=whole_dur={TARGET_DURATION}",

            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "21",

            "-c:a", "aac",
            "-b:a", "192k",

            "-pix_fmt", "yuv420p",
            "-r", "30",

            "-t", str(TARGET_DURATION),
            "-movflags", "+faststart",

            str(output_path),
        ],
        check=True,
    )

    print("Final video created:", output_path)


# ============================================================
# 14. YOUTUBE UPLOAD
# ============================================================

def upload_to_youtube(video_path: Path, title: str) -> None:

    """
    PLACEHOLDER:

    Add YouTube Data API v3 integration here.

    Required:
        OAuth 2.0 credentials
        YouTube upload scope
        Upload metadata
        Video file

    Suggested metadata:
        title = generated story title
        description = story description
        tags = Telugu stories, moral stories, shorts
        category_id = 22
        privacy_status = public / private / unlisted

    Implement resumable upload for large videos.
    """

    print("\nYouTube upload placeholder.")
    print("Video:", video_path)
    print("Title:", title)


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main() -> None:

    for directory in (OUTPUT_DIR, AUDIO_DIR, VIDEO_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("AI YOUTUBE SHORTS AUTOMATION")
    print("=" * 65)

    # Step 1: Generate story
    story = generate_story()

    save_story(story)

    print("\nStory:", story["title"])

    english_audio_paths = []
    telugu_audio_paths = []
    video_paths = []

    # Step 2: Generate audio and video scene by scene
    for index, scene in enumerate(
        story["scenes"],
        start=1,
    ):

        print("\n" + "-" * 60)
        print(f"PROCESSING SCENE {index}")
        print("-" * 60)

        emotion = scene["emotion"]

        english_audio_path = (
            AUDIO_DIR / f"english_scene_{index}.wav"
        )

        telugu_audio_path = (
            AUDIO_DIR / f"telugu_scene_{index}.wav"
        )

        video_path = (
            VIDEO_DIR / f"scene_{index}.mp4"
        )

        # English audio
        print("Generating English audio...")

        generate_english_audio(
            text=scene["english_text"],
            emotion=emotion,
            output_path=english_audio_path,
        )

        english_duration = get_audio_duration(
            english_audio_path
        )

        english_audio_paths.append(
            english_audio_path
        )

        # Telugu audio
        print("Generating Telugu audio...")

        generate_telugu_audio(
            text=scene["telugu_text"],
            emotion=emotion,
            output_path=telugu_audio_path,
        )

        telugu_duration = get_audio_duration(
            telugu_audio_path
        )

        telugu_audio_paths.append(
            telugu_audio_path
        )

        # Video generation using English audio
        print("Generating video clip...")

        generated_video = generate_video_clip(
            visual_prompt=scene["visual_prompt"],
            english_audio_path=english_audio_path,
            duration_seconds=english_duration,
            scene_index=index,
            output_path=video_path,
        )

        if not generated_video.exists():
            raise FileNotFoundError(
                f"Video not found: {generated_video}"
            )

        video_paths.append(generated_video)

        print("English duration:", round(english_duration, 2))
        print("Telugu duration:", round(telugu_duration, 2))
        print("Scene completed.")

    # Step 3: Combine Telugu narration
    print("\nCombining Telugu narration...")

    combined_audio = AUDIO_DIR / "telugu_complete.wav"

    combine_telugu_audio(
        telugu_audio_paths,
        combined_audio,
    )

    # Step 4: Fit narration to maximum duration
    final_audio = AUDIO_DIR / "telugu_final.wav"

    fit_audio_duration(
        combined_audio,
        final_audio,
    )

    final_duration = get_audio_duration(final_audio)

    # Step 5: Combine all video clips
    print("\nCombining video scenes...")

    combined_video = VIDEO_DIR / "video_complete.mp4"

    combine_video_clips(
        video_paths,
        combined_video,
    )

    # Step 6: Synchronize and export final MP4
    print("\nCreating final MP4...")

    create_final_video(
        video_path=combined_video,
        audio_path=final_audio,
        output_path=FINAL_VIDEO,
    )

    # Step 7: Final validation
    actual_duration = get_video_duration(FINAL_VIDEO)

    print("\n" + "=" * 65)
    print("VIDEO GENERATION COMPLETED")
    print("=" * 65)

    print("Story:", story["title"])
    print("Output:", FINAL_VIDEO.resolve())
    print("Duration:", round(actual_duration, 2), "seconds")

    from upload import upload_vedio

    upload_vedio(
                path=FINAL_VIDEO,
                title=story["title"],
                description="Tenaliramakrishna is a legendary figure in Indian folklore, known for his wit and intelligence. This video presents a puzzle that showcases his cleverness and problem-solving skills.",
                tags=["Tenaliramakrishna", "vijayanagaram", "puzzle", "solution", "shorts"],
                category="22",
                privacy="private",
                made_for_kids=True
            )

    print("\nSUCCESS!")


# ============================================================
# 16. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nGeneration cancelled.")

    except Exception as error:
        print("\nERROR:", error)
        raise
