"""Frame-accurate audio synchronization, per-character dialogue TTS, and mastering.

Core engineering principles applied:
1. Segment timeline lock: measure each video clip's exact decoded frame count
   so every clip's audio window starts and ends on the exact splice frame (0 drift).
2. Per-character dialogue TTS: synthesize each speaking scene independently using
   that character's assigned OpenAI TTS voice and acting instructions.
3. True stream decoding & sample-exact duration matching: normalize through FFmpeg
   first so streaming WAV headers (0xFFFFFFFF size) never skew duration, apply
   natural lead-in padding and pitch-preserving `atempo` when needed.
4. Broadcast mastering & lossless/uniform A/V stitching: EBU R128 `loudnorm`,
   optional BGM sidechain ducking, and uniform-PTS MP4 assembly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import imageio_ffmpeg
from openai import OpenAI

from config import get_openai_api_key

SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2  # 16-bit PCM
DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "ash"
DEFAULT_VOICE_INSTRUCTIONS = (
    "Expressive storytelling voice. Speak clearly at a natural pace with warm emotion."
)


@dataclass
class SegmentTiming:
    """Exact video timeline window for a single sequential clip."""

    scene_number: int
    clip_path: Path
    effective_frames: int
    fps: float
    duration_seconds: float
    start_seconds: float
    end_seconds: float


def _run_ffmpeg(args: list[str]) -> None:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ff, "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg command failed ({proc.returncode}): {proc.stderr.strip()}")


def _atomic_replace(tmp_path: Path, final_path: Path) -> None:
    for attempt in range(4):
        try:
            os.replace(tmp_path, final_path)
            return
        except PermissionError as exc:
            if attempt == 3:
                raise PermissionError(
                    f"Cannot overwrite '{final_path}' because it is open in another program "
                    "(e.g. a media player). Close it or choose a different output filename."
                ) from exc
            time.sleep(0.5)


def measure_clip_timings(
    clip_paths: Sequence[str | Path],
    *,
    trim_boundary_frame: bool = True,
) -> list[SegmentTiming]:
    """Measure exact frame counts and cumulative start/end timestamps per clip."""
    paths = [Path(p) for p in clip_paths]
    if not paths:
        raise ValueError("clip_paths cannot be empty.")

    timings: list[SegmentTiming] = []
    cursor_seconds = 0.0

    for idx, clip_path in enumerate(paths):
        if not clip_path.is_file():
            raise FileNotFoundError(f"Clip file not found: {clip_path}")

        reader = imageio_ffmpeg.read_frames(str(clip_path), pix_fmt="rgb24")
        try:
            meta = next(reader)
            fps = float(meta.get("fps") or 0) or 16.0
            total_frames = sum(1 for _ in reader)
        finally:
            reader.close()

        if total_frames <= 0:
            raise RuntimeError(f"Clip contains 0 readable frames: {clip_path}")

        if idx > 0 and trim_boundary_frame and total_frames > 1:
            effective_frames = total_frames - 1
        else:
            effective_frames = total_frames

        dur = effective_frames / fps
        timings.append(
            SegmentTiming(
                scene_number=idx + 1,
                clip_path=clip_path,
                effective_frames=effective_frames,
                fps=fps,
                duration_seconds=dur,
                start_seconds=cursor_seconds,
                end_seconds=cursor_seconds + dur,
            )
        )
        cursor_seconds += dur

    return timings


def measure_video_info(video_path: str | Path) -> tuple[int, int, int, float, float]:
    """Return (width, height, frame_count, fps, duration_seconds) for a rendered MP4."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    reader = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    try:
        meta = next(reader)
        width, height = meta["size"]
        fps = float(meta.get("fps") or 0) or 16.0
        frames = sum(1 for _ in reader)
    finally:
        reader.close()

    if frames <= 0:
        raise RuntimeError(f"Video contains 0 frames: {src}")
    return int(width), int(height), frames, fps, frames / fps


def measure_video_duration(video_path: str | Path) -> tuple[int, float, float]:
    """Return (frame_count, fps, duration_seconds) for a rendered MP4."""
    _, _, frames, fps, duration = measure_video_info(video_path)
    return frames, fps, duration


def read_wav_duration(wav_path: str | Path) -> float:
    """Measure exact duration in seconds of a clean PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        nframes = wf.getnframes()
        if rate <= 0:
            raise RuntimeError(f"Invalid WAV sample rate in {wav_path}")
        return nframes / float(rate)


def write_silence_wav(output_path: str | Path, duration_seconds: float) -> Path:
    """Write an exact-duration 48 kHz stereo 16-bit PCM silence WAV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    num_samples = max(1, int(round(duration_seconds * SAMPLE_RATE)))
    pcm_bytes = b"\x00" * (num_samples * CHANNELS * SAMPLE_WIDTH)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return out


def build_atempo_filter_chain(speed_factor: float) -> str:
    """Chain FFmpeg `atempo` filters (each clamped to [0.5, 2.0]) for any positive factor."""
    if speed_factor <= 0:
        raise ValueError("speed_factor must be positive.")
    factors: list[float] = []
    remaining = float(speed_factor)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def synthesize_scene_tts(
    *,
    text: str,
    output_wav_path: str | Path,
    voice: str = DEFAULT_VOICE,
    model: str | None = None,
    instructions: str | None = DEFAULT_VOICE_INSTRUCTIONS,
    speed: float = 1.0,
    client: OpenAI | None = None,
    openai_api_key: str | None = None,
) -> Path:
    """Synthesize a single scene's speech to WAV via OpenAI Speech API."""
    out = Path(output_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    openai_client = client or OpenAI(api_key=get_openai_api_key(openai_api_key))
    selected_model = model or os.getenv("OPENAI_TTS_MODEL", DEFAULT_TTS_MODEL)

    kwargs: dict[str, Any] = {
        "model": selected_model,
        "voice": voice,
        "input": text,
        "response_format": "wav",
    }
    if speed != 1.0:
        kwargs["speed"] = float(speed)
    if instructions and "tts-1" not in selected_model:
        kwargs["instructions"] = instructions

    response = openai_client.audio.speech.create(**kwargs)
    out.write_bytes(response.read())
    return out


def _normalize_to_clean_wav(
    raw_audio_path: Path,
    clean_wav_path: Path,
    *,
    trim_silence_db: float = -48.0,
) -> Path:
    """Decode any audio (including streaming WAVs with 0xFFFFFFFF headers) to clean PCM WAV."""
    clean_wav_path.parent.mkdir(parents=True, exist_ok=True)
    silence_filter = (
        f"aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo,"
        f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={trim_silence_db}dB,"
        f"areverse,"
        f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={trim_silence_db}dB,"
        f"areverse"
    )
    _run_ffmpeg(
        [
            "-i",
            str(raw_audio_path),
            "-filter:a",
            silence_filter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            str(CHANNELS),
            "-c:a",
            "pcm_s16le",
            str(clean_wav_path),
        ]
    )
    return clean_wav_path


def align_audio_segment(
    *,
    raw_audio_path: str | Path,
    output_wav_path: str | Path,
    target_duration_seconds: float,
    lead_in_seconds: float = 0.12,
    min_tail_seconds: float = 0.08,
    max_natural_tempo: float = 1.35,
) -> dict[str, Any]:
    """Align a raw TTS WAV to an exact target segment duration (zero cumulative drift)."""
    src = Path(raw_audio_path)
    dst = Path(output_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    clean_src = dst.with_suffix(".clean.wav")
    try:
        _normalize_to_clean_wav(src, clean_src)
        raw_dur = read_wav_duration(clean_src)
        if raw_dur <= 0.05:
            _run_ffmpeg(
                [
                    "-i",
                    str(src),
                    "-ar",
                    str(SAMPLE_RATE),
                    "-ac",
                    str(CHANNELS),
                    "-c:a",
                    "pcm_s16le",
                    str(clean_src),
                ]
            )
            raw_dur = read_wav_duration(clean_src)

        target_samples = max(1, int(round(target_duration_seconds * SAMPLE_RATE)))

        effective_lead_in = min(lead_in_seconds, max(0.0, target_duration_seconds * 0.1))
        effective_tail = min(min_tail_seconds, max(0.0, target_duration_seconds * 0.05))
        available_window = max(0.2, target_duration_seconds - effective_lead_in - effective_tail)

        tempo_used = 1.0
        if raw_dur > available_window:
            tempo_used = raw_dur / available_window
            if tempo_used > max_natural_tempo:
                effective_lead_in = 0.03
                effective_tail = 0.03
                available_window = max(
                    0.2, target_duration_seconds - effective_lead_in - effective_tail
                )
                tempo_used = raw_dur / available_window

        filters: list[str] = [
            f"aresample={SAMPLE_RATE}",
            "aformat=sample_fmts=s16:channel_layouts=stereo",
        ]
        if tempo_used > 1.005:
            filters.append(build_atempo_filter_chain(tempo_used))

        delay_ms = int(round(effective_lead_in * 1000))
        if delay_ms > 0:
            filters.append(f"adelay={delay_ms}|{delay_ms}")

        filters.append(f"apad=whole_len={target_samples}")
        filters.append(f"atrim=end_sample={target_samples}")

        _run_ffmpeg(
            [
                "-i",
                str(clean_src),
                "-filter:a",
                ",".join(filters),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                str(CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(dst),
            ]
        )
    finally:
        if clean_src.exists():
            clean_src.unlink()

    return {
        "raw_duration": round(raw_dur, 3),
        "target_duration": round(target_duration_seconds, 4),
        "aligned_duration": round(read_wav_duration(dst), 4),
        "tempo_factor": round(tempo_used, 3),
        "lead_in_seconds": round(effective_lead_in, 3),
        "exceeded_natural_tempo": tempo_used > max_natural_tempo,
    }


def prepare_dialogue_audio_segments(
    plan: dict[str, Any],
    audio_dir: str | Path,
    *,
    default_voice: str = DEFAULT_VOICE,
    tts_model: str | None = None,
    voice_instructions: str | None = DEFAULT_VOICE_INSTRUCTIONS,
    target_durations: Sequence[float] | None = None,
    max_segment_seconds: float | None = None,
    resume: bool = True,
    openai_client: OpenAI | None = None,
    openai_api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Synthesize and time-align per-scene character dialogue WAVs prior to lip-sync."""
    scenes = plan.get("scenes") or []
    if not scenes:
        raise ValueError("Storyboard plan contains no scenes.")

    out_dir = Path(audio_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = openai_client or OpenAI(api_key=get_openai_api_key(openai_api_key))

    results: list[dict[str, Any]] = []
    for idx, scene in enumerate(scenes):
        scene_num = int(scene.get("scene_number") or (idx + 1))
        spoken = str(scene.get("dialogue") or scene.get("narration") or "").strip()
        speaker = str(scene.get("speaker") or "Narrator").strip()
        scene_voice = str(scene.get("voice") or default_voice).strip().lower()
        style_note = str(scene.get("voice_style") or "").strip()
        instr = (
            f"{voice_instructions} Tone: {style_note}."
            if (voice_instructions and style_note)
            else (style_note or voice_instructions or "")
        )

        target_dur = (
            float(target_durations[idx])
            if target_durations is not None and idx < len(target_durations)
            else float(scene.get("duration_seconds") or plan.get("clip_duration_seconds") or 4.8)
        )
        if max_segment_seconds is not None:
            target_dur = min(target_dur, float(max_segment_seconds))

        raw_wav = out_dir / f"raw_{scene_num:02d}.wav"
        meta_file = out_dir / f"raw_{scene_num:02d}.meta.json"
        aligned_wav = out_dir / f"aligned_{scene_num:02d}.wav"

        if not spoken:
            write_silence_wav(aligned_wav, target_dur)
            results.append(
                {
                    "scene_number": scene_num,
                    "speaker": speaker,
                    "voice": scene_voice,
                    "dialogue": "",
                    "aligned_wav": aligned_wav,
                    "raw_duration": 0.0,
                    "target_duration": round(target_dur, 4),
                    "aligned_duration": round(read_wav_duration(aligned_wav), 4),
                    "tempo_factor": 1.0,
                    "lead_in_seconds": 0.0,
                    "exceeded_natural_tempo": False,
                }
            )
            continue

        cache_key = hashlib.sha256(
            f"{spoken}|{scene_voice}|{tts_model or DEFAULT_TTS_MODEL}|{instr}".encode("utf-8")
        ).hexdigest()

        cached_ok = (
            resume
            and raw_wav.is_file()
            and raw_wav.stat().st_size > 0
            and meta_file.is_file()
            and meta_file.read_text(encoding="utf-8").strip() == cache_key
        )
        if not cached_ok:
            print(f"[{scene_num}/{len(scenes)}] Synthesizing {speaker} ({scene_voice}): {spoken}")
            synthesize_scene_tts(
                text=spoken,
                output_wav_path=raw_wav,
                voice=scene_voice,
                model=tts_model,
                instructions=instr or None,
                client=client,
            )
            meta_file.write_text(cache_key, encoding="utf-8")
        else:
            print(f"[{scene_num}/{len(scenes)}] Reusing cached TTS for scene {scene_num}")

        stats = align_audio_segment(
            raw_audio_path=raw_wav,
            output_wav_path=aligned_wav,
            target_duration_seconds=target_dur,
        )
        results.append(
            {
                "scene_number": scene_num,
                "speaker": speaker,
                "voice": scene_voice,
                "dialogue": spoken,
                "aligned_wav": aligned_wav,
                **stats,
            }
        )

    return results


def concat_pcm_wavs(segment_paths: Sequence[str | Path], output_wav_path: str | Path) -> Path:
    """Concatenate aligned 48 kHz stereo PCM WAVs sample-for-sample with zero gap."""
    paths = [Path(p) for p in segment_paths]
    if not paths:
        raise ValueError("segment_paths cannot be empty.")

    out = Path(output_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(out), "wb") as dst_wf:
        dst_wf.setnchannels(CHANNELS)
        dst_wf.setsampwidth(SAMPLE_WIDTH)
        dst_wf.setframerate(SAMPLE_RATE)

        for seg in paths:
            with wave.open(str(seg), "rb") as src_wf:
                if (
                    src_wf.getnchannels() != CHANNELS
                    or src_wf.getsampwidth() != SAMPLE_WIDTH
                    or src_wf.getframerate() != SAMPLE_RATE
                ):
                    raise ValueError(f"Segment WAV format mismatch in {seg}")
                dst_wf.writeframes(src_wf.readframes(src_wf.getnframes()))

    return out


def master_and_mux_audio(
    *,
    video_path: str | Path,
    narration_wav_path: str | Path,
    output_video_path: str | Path,
    bgm_path: str | Path | None = None,
    bgm_volume: float = 0.18,
    target_lufs: float = -16.0,
) -> Path:
    """Normalize loudness, optionally sidechain-duck BGM under speech, and mux onto MP4."""
    vid = Path(video_path)
    narr = Path(narration_wav_path)
    out = Path(output_video_path)
    if not vid.is_file():
        raise FileNotFoundError(f"Video not found: {vid}")
    if not narr.is_file():
        raise FileNotFoundError(f"Narration WAV not found: {narr}")

    out.parent.mkdir(parents=True, exist_ok=True)
    _, _, video_dur = measure_video_duration(vid)
    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")

    try:
        if bgm_path:
            bgm = Path(bgm_path)
            if not bgm.is_file():
                raise FileNotFoundError(f"Background audio not found: {bgm}")

            fade_start = max(0.0, video_dur - 1.2)
            filter_complex = (
                f"[1:a]aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo,"
                f"asplit=2[voice_main][voice_sc];"
                f"[2:a]aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo,"
                f"volume={bgm_volume:.3f},atrim=duration={video_dur:.4f},"
                f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_start:.4f}:d=1.2[bgm_bed];"
                f"[bgm_bed][voice_sc]sidechaincompress=threshold=0.02:ratio=6:attack=30:release=350[bgm_ducked];"
                f"[voice_main][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
                f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]"
            )
            _run_ffmpeg(
                [
                    "-i",
                    str(vid),
                    "-i",
                    str(narr),
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(bgm),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(tmp_out),
                ]
            )
        else:
            filter_a = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
            _run_ffmpeg(
                [
                    "-i",
                    str(vid),
                    "-i",
                    str(narr),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-filter:a",
                    filter_a,
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(tmp_out),
                ]
            )

        _atomic_replace(tmp_out, out)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    return out


def stitch_av_clips(
    clip_items: Sequence[dict[str, Any]],
    output_video_path: str | Path,
    *,
    bgm_path: str | Path | None = None,
    bgm_volume: float = 0.18,
    target_lufs: float = -16.0,
) -> dict[str, Any]:
    """Normalize and concatenate lip-synced clips paired with their exact aligned WAVs.

    Each item in ``clip_items`` requires:
      - ``video_path``: rendered MP4 clip (lip-synced or base)
      - ``audio_wav_path``: sample-accurate 48 kHz WAV matching the clip's speech
      - ``trim_start_frame`` (optional bool): drop frame 0 when chaining from last frame
    """
    if not clip_items:
        raise ValueError("clip_items cannot be empty.")

    out = Path(output_video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")

    infos = [measure_video_info(item["video_path"]) for item in clip_items]
    target_w = infos[0][0] - (infos[0][0] % 2)
    target_h = infos[0][1] - (infos[0][1] % 2)
    target_fps = max(info[3] for info in infos)
    target_fps = 25.0 if target_fps >= 20.0 else target_fps

    ffmpeg_inputs: list[str] = []
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    total_expected_dur = 0.0

    for idx, (item, (_w, _h, frames, fps, _dur)) in enumerate(zip(clip_items, infos)):
        v_path = Path(item["video_path"])
        a_path = Path(item["audio_wav_path"])
        if not a_path.is_file():
            raise FileNotFoundError(f"Aligned segment audio not found: {a_path}")

        trim_first = bool(item.get("trim_start_frame")) and frames > 1
        eff_frames = frames - 1 if trim_first else frames
        clip_dur = eff_frames / fps
        total_expected_dur += clip_dur
        target_samples = max(1, int(round(clip_dur * SAMPLE_RATE)))

        v_in_idx = idx * 2
        a_in_idx = idx * 2 + 1
        ffmpeg_inputs.extend(["-i", str(v_path), "-i", str(a_path)])

        trim_expr = "trim=start_frame=1,setpts=PTS-STARTPTS," if trim_first else "setpts=PTS-STARTPTS,"
        filter_parts.append(
            f"[{v_in_idx}:v]{trim_expr}"
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,"
            f"fps={target_fps:.3f},format=yuv420p,setsar=1[v{idx}]"
        )
        filter_parts.append(
            f"[{a_in_idx}:a]aresample={SAMPLE_RATE},"
            f"aformat=sample_fmts=s16:channel_layouts=stereo,"
            f"apad=whole_len={target_samples},atrim=end_sample={target_samples},"
            f"asetpts=PTS-STARTPTS[a{idx}]"
        )
        concat_labels.append(f"[v{idx}][a{idx}]")

    n = len(clip_items)
    filter_parts.append(f"{''.join(concat_labels)}concat=n={n}:v=1:a=1[vcat][acat]")

    if bgm_path:
        bgm = Path(bgm_path)
        if not bgm.is_file():
            raise FileNotFoundError(f"Background audio not found: {bgm}")
        bgm_in_idx = n * 2
        ffmpeg_inputs.extend(["-stream_loop", "-1", "-i", str(bgm)])
        fade_start = max(0.0, total_expected_dur - 1.2)
        filter_parts.append(
            f"[acat]asplit=2[voice_main][voice_sc];"
            f"[{bgm_in_idx}:a]aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo,"
            f"volume={bgm_volume:.3f},atrim=duration={total_expected_dur:.4f},"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_start:.4f}:d=1.2[bgm_bed];"
            f"[bgm_bed][voice_sc]sidechaincompress=threshold=0.02:ratio=6:attack=30:release=350[bgm_ducked];"
            f"[voice_main][bgm_ducked]amix=inputs=2:duration=first:normalize=0,"
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]"
        )
    else:
        filter_parts.append(f"[acat]loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]")

    try:
        _run_ffmpeg(
            [
                *ffmpeg_inputs,
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vcat]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
        )
        _atomic_replace(tmp_out, out)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    _, _, final_dur = measure_video_duration(out)
    return {
        "output_video_path": str(out),
        "video_duration_seconds": round(final_dur, 4),
        "audio_duration_seconds": round(total_expected_dur, 4),
        "sync_drift_ms": round(abs(final_dur - total_expected_dur) * 1000.0, 2),
    }


def sync_audio_to_run(
    run_dir: str | Path,
    *,
    voice: str = DEFAULT_VOICE,
    tts_model: str | None = None,
    voice_instructions: str | None = DEFAULT_VOICE_INSTRUCTIONS,
    bgm_path: str | Path | None = None,
    bgm_volume: float = 0.18,
    trim_boundary_frame: bool = True,
    resume: bool = True,
    output_filename: str = "final_video_synced.mp4",
    openai_client: OpenAI | None = None,
    openai_api_key: str | None = None,
) -> dict[str, Any]:
    """Generate per-scene TTS audio and sync it frame-accurately onto a run's video."""
    root = Path(run_dir)
    plan_path = root / "plan.json"
    video_path = root / "final_video.mp4"
    clips_dir = root / "clips"
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    if not plan_path.is_file():
        raise FileNotFoundError(f"Storyboard plan not found: {plan_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Stitched video not found: {video_path}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    scenes = plan.get("scenes") or []
    if not scenes:
        raise ValueError("plan.json contains no scenes.")

    clip_paths = [
        clips_dir / f"clip_{int(s.get('scene_number') or idx):02d}.mp4"
        for idx, s in enumerate(scenes, start=1)
    ]
    if all(p.is_file() for p in clip_paths):
        timings = measure_clip_timings(
            clip_paths, trim_boundary_frame=trim_boundary_frame
        )
    else:
        _, _, actual_video_dur = measure_video_duration(video_path)
        planned_sum = sum(float(s.get("duration_seconds") or 5.0) for s in scenes) or actual_video_dur
        scale = actual_video_dur / planned_sum
        timings = []
        cursor = 0.0
        for idx, s in enumerate(scenes, start=1):
            dur = float(s.get("duration_seconds") or 5.0) * scale
            timings.append(
                SegmentTiming(
                    scene_number=idx,
                    clip_path=video_path,
                    effective_frames=0,
                    fps=0.0,
                    duration_seconds=dur,
                    start_seconds=cursor,
                    end_seconds=cursor + dur,
                )
            )
            cursor += dur

    segment_stats = prepare_dialogue_audio_segments(
        plan,
        audio_dir,
        default_voice=voice,
        tts_model=tts_model,
        voice_instructions=voice_instructions,
        target_durations=[t.duration_seconds for t in timings],
        resume=resume,
        openai_client=openai_client,
        openai_api_key=openai_api_key,
    )

    aligned_segments = [Path(item["aligned_wav"]) for item in segment_stats]
    segment_reports = [
        {
            "scene_number": item["scene_number"],
            "speaker": item["speaker"],
            "voice": item["voice"],
            "start_seconds": round(timing.start_seconds, 4),
            "end_seconds": round(timing.end_seconds, 4),
            "narration": item["dialogue"],
            "raw_duration": item["raw_duration"],
            "target_duration": item["target_duration"],
            "aligned_duration": item["aligned_duration"],
            "tempo_factor": item["tempo_factor"],
            "lead_in_seconds": item["lead_in_seconds"],
            "exceeded_natural_tempo": item["exceeded_natural_tempo"],
        }
        for item, timing in zip(segment_stats, timings)
    ]

    master_wav = concat_pcm_wavs(aligned_segments, audio_dir / "narration_master.wav")
    final_muxed = master_and_mux_audio(
        video_path=video_path,
        narration_wav_path=master_wav,
        output_video_path=root / output_filename,
        bgm_path=bgm_path,
        bgm_volume=bgm_volume,
    )

    _, _, final_video_dur = measure_video_duration(final_muxed)
    master_audio_dur = read_wav_duration(master_wav)
    drift_ms = abs(final_video_dur - master_audio_dur) * 1000.0

    report = {
        "run_dir": str(root),
        "output_video_path": str(final_muxed),
        "master_wav_path": str(master_wav),
        "video_duration_seconds": round(final_video_dur, 4),
        "audio_duration_seconds": round(master_audio_dur, 4),
        "sync_drift_ms": round(drift_ms, 2),
        "segments": segment_reports,
    }
    (audio_dir / "sync_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync scene-locked OpenAI TTS audio onto a sequential run directory."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing plan.json and final_video.mp4.")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Default OpenAI TTS voice (e.g. ash, onyx, coral).")
    parser.add_argument("--tts-model", default=None, help="OpenAI TTS model (default: gpt-4o-mini-tts).")
    parser.add_argument("--bgm", default=None, help="Optional background music file path (sidechain-ducked).")
    parser.add_argument("--bgm-volume", type=float, default=0.18, help="Background music volume before ducking.")
    parser.add_argument("--no-resume", action="store_true", help="Regenerate TTS audio instead of reusing cache.")
    parser.add_argument("--out-name", default="final_video_synced.mp4", help="Output video filename inside run-dir.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    result = sync_audio_to_run(
        args.run_dir,
        voice=args.voice,
        tts_model=args.tts_model,
        bgm_path=args.bgm,
        bgm_volume=args.bgm_volume,
        resume=not args.no_resume,
        output_filename=args.out_name,
    )
    print(json.dumps(result, indent=2))
