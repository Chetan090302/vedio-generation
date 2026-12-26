"""Generate Telugu scene narration and mux it into matching video clips."""

from __future__ import annotations

import base64
import io
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from app.core.config import load_repo_env

SAMPLE_RATE = 24000
MIN_RUNTIME_SECONDS = 55.0
EMOTION_PROFILES = {
    "normal": {"temperature": 0.35, "pitch": 0.0, "loudness": 1.10},
    "angry": {"temperature": 0.50, "pitch": 0.05, "loudness": 1.15},
    "happy": {"temperature": 0.50, "pitch": 0.05, "loudness": 1.08},
    "sad": {"temperature": 0.35, "pitch": -0.05, "loudness": 0.95},
    "fearful": {"temperature": 0.45, "pitch": 0.05, "loudness": 1.05},
}

_client: Any | None = None
_ffmpeg: str | None = None


def _get_client() -> Any:
    global _client
    if _client is None:
        load_repo_env()
        api_key = os.getenv("SARVAM_API_KEY")
        if not api_key:
            raise ValueError("SARVAM_API_KEY is missing from the environment.")
        from sarvamai import SarvamAI

        _client = SarvamAI(api_subscription_key=api_key)
    return _client


def _get_ffmpeg() -> str:
    global _ffmpeg
    if _ffmpeg is None:
        import imageio_ffmpeg

        _ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    return _ffmpeg


def _run_ffmpeg(command: Sequence[str], operation: str) -> None:
    try:
        subprocess.run(
            list(command),
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        details = (error.stderr or "").strip()
        raise RuntimeError(
            f"{operation} failed: {details[-3000:] or error}"
        ) from error


def audio_duration(path: Path) -> float:
    import soundfile as sf

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    duration = float(sf.info(path).duration)
    if duration <= 0:
        raise RuntimeError(f"Audio file has invalid duration: {path}")
    return duration


def _generate_audio(text: str, emotion: str, output_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    if not text.strip():
        raise ValueError("Telugu narration cannot be empty.")
    profile = EMOTION_PROFILES.get(emotion, EMOTION_PROFILES["normal"])
    load_repo_env()
    speaker = os.getenv(
        "SARVAM_TELUGU_PERSONA_ID",
        "kavitha_te_narration",
    )
    response = _get_client().text_to_speech.convert(
        text=text,
        language_code="te-IN",
        model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash"),
        speaker=speaker,
        pace=1.1,
        pitch=profile["pitch"],
        loudness=profile["loudness"],
        temperature=profile["temperature"],
        speech_sample_rate=SAMPLE_RATE,
    )
    if not response.audios:
        raise RuntimeError("Sarvam returned empty Telugu narration audio.")

    audio_bytes = base64.b64decode(response.audios[0])
    audio, sample_rate = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32",
    )
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected Sarvam audio at {SAMPLE_RATE} Hz; received {sample_rate} Hz."
        )
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio, SAMPLE_RATE, subtype="PCM_16")


def generate_scene_audio(
    story: dict[str, Any],
    audio_dir: Path,
    *,
    reuse_existing: bool = False,
) -> tuple[list[Path], list[float]]:
    scenes = story.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != 6:
        raise ValueError("Telugu narration requires exactly six story scenes.")

    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_paths: list[Path] = []
    durations: list[float] = []
    for index, scene in enumerate(scenes, start=1):
        path = audio_dir / f"telugu_scene_{index:02d}.wav"
        if reuse_existing and path.is_file() and path.stat().st_size:
            print(f"Reusing Telugu narration for scene {index}.")
        else:
            print(f"Generating Telugu narration for scene {index} with Sarvam...")
            _generate_audio(
                text=scene["telugu_text"],
                emotion=scene["emotion"],
                output_path=path,
            )
        audio_paths.append(path)
        durations.append(audio_duration(path))

    total_duration = sum(durations)
    if total_duration < MIN_RUNTIME_SECONDS:
        target_duration = MIN_RUNTIME_SECONDS
        speed = total_duration / target_duration
        if speed < 0.9 or speed > 1.15:
            raise RuntimeError(
                f"Telugu narration is {total_duration:.1f}s; it cannot be "
                "fit into 55-70 seconds without noticeably changing the voice. "
                "Generate a shorter or longer story."
            )

        adjusted_paths: list[Path] = []
        adjusted_durations: list[float] = []
        for path in audio_paths:
            adjusted_path = path.with_name(f"{path.stem}_fitted.wav")
            _run_ffmpeg(
                [
                    _get_ffmpeg(),
                    "-y",
                    "-i",
                    str(path),
                    "-filter:a",
                    f"atempo={speed:.6f}",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-c:a",
                    "pcm_s16le",
                    str(adjusted_path),
                ],
                f"Adjusting narration for {path.name}",
            )
            adjusted_paths.append(adjusted_path)
            adjusted_durations.append(audio_duration(adjusted_path))
        audio_paths = adjusted_paths
        durations = adjusted_durations

    return audio_paths, durations


def _video_duration(path: Path) -> float:
    result = subprocess.run(
        [_get_ffmpeg(), "-i", str(path)],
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


def mux_scene_audio(
    video_path: Path,
    audio_path: Path,
    duration: float,
    output_path: Path,
) -> None:
    if not video_path.is_file():
        raise FileNotFoundError(f"Generated video clip not found: {video_path}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Generated narration not found: {audio_path}")
    video_duration = _video_duration(video_path)
    if video_duration <= 0 or duration <= 0:
        raise ValueError("Scene video and audio durations must be positive.")

    speed_ratio = duration / video_duration
    if speed_ratio <= 1.35:
        pts_factor = max(0.70, speed_ratio)
        padding = ""
    else:
        pts_factor = 1.35
        stretched_duration = video_duration * pts_factor
        pad_duration = max(0.0, duration - stretched_duration)
        padding = (
            f",tpad=stop_mode=clone:stop_duration={pad_duration:.3f}"
            if pad_duration > 0.02
            else ""
        )

    video_filter = (
        f"setpts={pts_factor:.6f}*PTS,"
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,setsar=1,framerate=fps=30"
        f"{padding},trim=duration={duration:.3f},setpts=PTS-STARTPTS"
    )
    audio_filter = (
        "aresample=48000,"
        f"apad=whole_dur={duration:.3f},"
        f"atrim=duration={duration:.3f},"
        "asetpts=PTS-STARTPTS,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            _get_ffmpeg(),
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            video_filter,
            "-af",
            audio_filter,
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        f"Attaching Telugu narration to {video_path.name}",
    )


def concatenate_narrated_clips(
    clip_paths: Sequence[Path],
    output_path: Path,
    concat_file: Path,
) -> None:
    if len(clip_paths) != 6:
        raise ValueError(f"Expected six narrated clips, got {len(clip_paths)}.")
    lines: list[str] = []
    for path in clip_paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Narrated scene clip not found: {path}")
        escaped = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")

    concat_file.parent.mkdir(parents=True, exist_ok=True)
    concat_file.write_text("\n".join(lines), encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            _get_ffmpeg(),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        "Combining narrated scene clips",
    )


def validate_final_video(path: Path) -> float:
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Final video not found: {path}")
    result = subprocess.run(
        [_get_ffmpeg(), "-i", str(path)],
        capture_output=True,
        text=True,
    )
    if "Video:" not in result.stderr or "Audio:" not in result.stderr:
        raise RuntimeError(
            "Final video must contain both video and Telugu audio streams."
        )
    duration = _video_duration(path)
    if duration <= 0:
        raise RuntimeError(f"Final video has invalid duration: {duration:.1f}s.")
    return duration
