"""Generate Telugu scene narration and mux it into matching video clips."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Sequence

from app.core.config import load_repo_env

SAMPLE_RATE = 24000
MIN_RUNTIME_SECONDS = 55.0
SUPPORTED_TTS_PROVIDERS = ("sarvam", "elevenlabs")
EMOTION_PROFILES = {
    "normal": {"temperature": 0.35, "pitch": 0.0, "loudness": 1.10},
    "angry": {"temperature": 0.50, "pitch": 0.05, "loudness": 1.15},
    "happy": {"temperature": 0.50, "pitch": 0.05, "loudness": 1.08},
    "sad": {"temperature": 0.35, "pitch": -0.05, "loudness": 0.95},
    "fearful": {"temperature": 0.45, "pitch": 0.05, "loudness": 1.05},
}
DEFAULT_ELEVENLABS_VOICE_ID = "nPczCjzI2devNBz1zQrb"
ELEVENLABS_EMOTION_SETTINGS = {
    "normal": {"stability": 0.45, "similarity_boost": 0.80, "style": 0.40, "speed": 1.00, "use_speaker_boost": True},
    "angry": {"stability": 0.28, "similarity_boost": 0.80, "style": 0.85, "speed": 1.05, "use_speaker_boost": True},
    "happy": {"stability": 0.32, "similarity_boost": 0.78, "style": 0.75, "speed": 1.06, "use_speaker_boost": True},
    "sad": {"stability": 0.48, "similarity_boost": 0.82, "style": 0.65, "speed": 0.92, "use_speaker_boost": True},
    "fearful": {"stability": 0.30, "similarity_boost": 0.80, "style": 0.78, "speed": 0.96, "use_speaker_boost": True},
}
ELEVENLABS_V3_EMOTION_TAGS = {
    "normal": "",
    "angry": "[stern, angry] ",
    "happy": "[warmly, cheerful] ",
    "sad": "[softly, sorrowful] ",
    "fearful": "[tense, fearful] ",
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
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            duration = float(frames) / float(rate) if rate > 0 else 0.0
    except wave.Error:
        import soundfile as sf

        duration = float(sf.info(path).duration)
    if duration <= 0:
        raise RuntimeError(f"Audio file has invalid duration: {path}")
    return duration


def get_tts_provider() -> str:
    """Resolve active Telugu narration provider from TTS_PROVIDER in .env."""
    load_repo_env()
    raw = (os.getenv("TTS_PROVIDER") or "sarvam").strip().lower()
    aliases = {
        "sarvam": "sarvam",
        "eleven": "elevenlabs",
        "elevenlabs": "elevenlabs",
        "11labs": "elevenlabs",
    }
    provider = aliases.get(raw)
    if not provider:
        raise ValueError(
            f"Unsupported TTS_PROVIDER '{raw}'. Choose one of: {', '.join(SUPPORTED_TTS_PROVIDERS)}."
        )
    return provider


def _convert_to_wav(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            _get_ffmpeg(),
            "-y",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(dst_path),
        ],
        f"Converting {src_path.name} to {SAMPLE_RATE} Hz mono WAV",
    )


def _generate_audio_sarvam(text: str, emotion: str, output_path: Path) -> None:
    import numpy as np
    import soundfile as sf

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


def _generate_audio_elevenlabs(
    text: str,
    emotion: str,
    output_path: Path,
    *,
    delivery_tag: str = "",
) -> None:
    load_repo_env()
    api_key = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
    voice_id = (os.getenv("ELEVENLABS_VOICE_ID") or DEFAULT_ELEVENLABS_VOICE_ID).strip()
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY is missing from your .env file.")
    model_id = (os.getenv("ELEVENLABS_MODEL_ID") or "eleven_v3").strip()
    emo_key = (emotion or "normal").strip().lower()
    voice_settings = ELEVENLABS_EMOTION_SETTINGS.get(emo_key, ELEVENLABS_EMOTION_SETTINGS["normal"])
    raw_tag = delivery_tag.strip()
    if raw_tag and not raw_tag.startswith("["):
        raw_tag = f"[{raw_tag}]"
    emotion_tag = (
        (f"{raw_tag} " if raw_tag else ELEVENLABS_V3_EMOTION_TAGS.get(emo_key, ""))
        if model_id.lower().startswith("eleven_v3")
        else ""
    )
    styled_text = f"{emotion_tag}{text.strip()}" if emotion_tag else text.strip()

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
    payload = json.dumps(
        {
            "text": styled_text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            mp3_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ElevenLabs TTS HTTP {exc.code}: {body[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach ElevenLabs API: {exc.reason}") from exc

    if not mp3_bytes:
        raise RuntimeError("ElevenLabs returned empty narration audio.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = output_path.with_suffix(".elevenlabs.mp3")
    try:
        tmp_mp3.write_bytes(mp3_bytes)
        _convert_to_wav(tmp_mp3, output_path)
    finally:
        if tmp_mp3.exists():
            tmp_mp3.unlink()


def _generate_audio(
    text: str,
    emotion: str,
    output_path: Path,
    *,
    delivery_tag: str = "",
) -> None:
    if not text.strip():
        raise ValueError("Telugu narration cannot be empty.")
    provider = get_tts_provider()
    if provider == "elevenlabs":
        _generate_audio_elevenlabs(text, emotion, output_path, delivery_tag=delivery_tag)
    else:
        _generate_audio_sarvam(text, emotion, output_path)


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
    provider = get_tts_provider()
    for index, scene in enumerate(scenes, start=1):
        path = audio_dir / f"telugu_scene_{index:02d}.wav"
        if reuse_existing and path.is_file() and path.stat().st_size:
            print(f"Reusing Telugu narration for scene {index}.")
        else:
            print(f"Generating Telugu narration for scene {index} with {provider}...")
            delivery_tag = str(scene.get("delivery_tag") or "").strip()
            if delivery_tag:
                _generate_audio(
                    text=scene["telugu_text"],
                    emotion=scene["emotion"],
                    output_path=path,
                    delivery_tag=delivery_tag,
                )
            else:
                _generate_audio(
                    text=scene["telugu_text"],
                    emotion=scene["emotion"],
                    output_path=path,
                )
        audio_paths.append(path)
        durations.append(audio_duration(path))

    total_duration = sum(durations)
    target_scene_duration = 10.0
    if 48.0 <= total_duration <= 72.0:
        adjusted_paths: list[Path] = []
        adjusted_durations: list[float] = []
        for path, raw_dur in zip(audio_paths, durations):
            if abs(raw_dur - target_scene_duration) <= 0.15:
                adjusted_paths.append(path)
                adjusted_durations.append(raw_dur)
                continue

            adjusted_path = path.with_name(f"{path.stem}_fitted.wav")
            raw_speed = raw_dur / target_scene_duration
            if 0.82 <= raw_speed <= 1.25:
                # Natural pitch-preserving tempo fit straight to exact 10.0s.
                af = (
                    f"atempo={raw_speed:.6f},"
                    f"apad=whole_dur={target_scene_duration:.3f},"
                    f"atrim=duration={target_scene_duration:.3f},"
                    "asetpts=PTS-STARTPTS"
                )
            elif raw_speed < 0.82:
                # Very short clip: keep natural pace and add clean trailing pause to 10.0s.
                af = (
                    f"apad=whole_dur={target_scene_duration:.3f},"
                    f"atrim=duration={target_scene_duration:.3f},"
                    "asetpts=PTS-STARTPTS"
                )
            else:
                # Very long clip (>12.5s): cap speed-up at 1.25x so words are never chopped or robotic.
                af = "atempo=1.250000,asetpts=PTS-STARTPTS"

            _run_ffmpeg(
                [
                    _get_ffmpeg(),
                    "-y",
                    "-i",
                    str(path),
                    "-filter:a",
                    af,
                    "-ar",
                    str(SAMPLE_RATE),
                    "-c:a",
                    "pcm_s16le",
                    str(adjusted_path),
                ],
                f"Fitting narration to 10s for {path.name}",
            )
            adjusted_paths.append(adjusted_path)
            adjusted_durations.append(audio_duration(adjusted_path))
        audio_paths = adjusted_paths
        durations = adjusted_durations
    elif total_duration < MIN_RUNTIME_SECONDS:
        speed = total_duration / MIN_RUNTIME_SECONDS
        if speed < 0.9 or speed > 1.15:
            raise RuntimeError(
                f"Telugu narration is {total_duration:.1f}s; it cannot be "
                "fit into 60 seconds without noticeably changing the voice. "
                "Generate a shorter or longer story."
            )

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
        "crop=1080:1920,setsar=1,fps=16"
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


def concatenate_audio_clips(
    audio_paths: Sequence[Path],
    output_path: Path,
    concat_file: Path,
) -> Path:
    """Join scene WAV clips into one combined story audio file (MP3 or WAV)."""
    if not audio_paths:
        raise ValueError("audio_paths cannot be empty.")
    lines: list[str] = []
    for path in audio_paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Scene audio clip not found: {path}")
        escaped = str(path.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")

    concat_file.parent.mkdir(parents=True, exist_ok=True)
    concat_file.write_text("\n".join(lines), encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codec_args = (
        ["-c:a", "libmp3lame", "-b:a", "192k"]
        if output_path.suffix.lower() == ".mp3"
        else ["-c", "copy"]
    )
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
            *codec_args,
            str(output_path),
        ],
        "Combining Telugu scene narration clips",
    )
    return output_path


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


def measure_sync_metrics(
    video_path: Path,
    expected_duration: float,
    *,
    max_drift_ms: float = 150.0,
) -> dict[str, Any]:
    """Deterministically measure A/V duration alignment against the expected narration length."""
    actual = _video_duration(video_path)
    drift_ms = round((actual - float(expected_duration)) * 1000.0, 1)
    return {
        "actual_seconds": round(actual, 3),
        "expected_seconds": round(float(expected_duration), 3),
        "drift_ms": drift_ms,
        "in_sync": abs(drift_ms) <= float(max_drift_ms),
    }


def validate_final_video(
    path: Path,
    expected_duration: float | None = None,
    *,
    max_drift_ms: float = 250.0,
) -> float:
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
    if expected_duration is not None:
        drift_ms = abs(duration - float(expected_duration)) * 1000.0
        if drift_ms > float(max_drift_ms):
            raise RuntimeError(
                f"Final video sync drift ({drift_ms:.0f} ms) exceeds limit "
                f"({max_drift_ms:.0f} ms): video={duration:.3f}s, expected={expected_duration:.3f}s."
            )
    return duration
