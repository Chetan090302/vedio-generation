"""Tests for frame-accurate audio synchronization and FFmpeg mastering."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from audio_sync import (
    SAMPLE_RATE,
    align_audio_segment,
    build_atempo_filter_chain,
    measure_clip_timings,
    read_wav_duration,
    sync_audio_to_run,
)
from video_utils import stitch_videos


def _write_tone_wav(path: Path, duration_seconds: float, freq_hz: float = 440.0, rate: int = SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = int(round(duration_seconds * rate))
    frames = bytearray()
    for i in range(total_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / rate)))
        frames.extend(struct.pack("<hh", val, val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))
    return path


def _write_mp4(path: Path, num_frames: int, fps: int = 8, size: tuple[int, int] = (64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=size,
        fps=fps,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=8,
    )
    writer.send(None)
    try:
        for idx in range(num_frames):
            rgb = ((idx * 40) % 255, 80, 160)
            writer.send(Image.new("RGB", size, color=rgb).tobytes())
    finally:
        writer.close()
    return path


def test_measure_clip_timings_matches_stitched_boundary_trim(tmp_path: Path) -> None:
    clip1 = _write_mp4(tmp_path / "clip_01.mp4", num_frames=4, fps=8)
    clip2 = _write_mp4(tmp_path / "clip_02.mp4", num_frames=4, fps=8)

    timings = measure_clip_timings([clip1, clip2], trim_boundary_frame=True)
    assert timings[0].effective_frames == 4
    assert timings[1].effective_frames == 3
    assert timings[0].start_seconds == pytest.approx(0.0)
    assert timings[0].end_seconds == pytest.approx(0.5)
    assert timings[1].start_seconds == pytest.approx(0.5)
    assert timings[1].end_seconds == pytest.approx(0.875)


def test_align_audio_segment_pads_and_time_compresses(tmp_path: Path) -> None:
    assert build_atempo_filter_chain(3.5) == "atempo=2.000000,atempo=1.750000"

    short_wav = _write_tone_wav(tmp_path / "short.wav", duration_seconds=1.2)
    short_stats = align_audio_segment(
        raw_audio_path=short_wav,
        output_wav_path=tmp_path / "short_aligned.wav",
        target_duration_seconds=3.0,
    )
    assert short_stats["tempo_factor"] == 1.0
    assert read_wav_duration(tmp_path / "short_aligned.wav") == pytest.approx(3.0, abs=0.001)

    long_wav = _write_tone_wav(tmp_path / "long.wav", duration_seconds=4.5)
    long_stats = align_audio_segment(
        raw_audio_path=long_wav,
        output_wav_path=tmp_path / "long_aligned.wav",
        target_duration_seconds=3.0,
    )
    assert long_stats["tempo_factor"] > 1.4
    assert long_stats["exceeded_natural_tempo"] is True
    assert read_wav_duration(tmp_path / "long_aligned.wav") == pytest.approx(3.0, abs=0.001)

    # Simulate OpenAI streaming WAV header (0xFFFFFFFF placeholder chunk sizes)
    streaming_bytes = bytearray(short_wav.read_bytes())
    streaming_bytes[4:8] = b"\xff\xff\xff\xff"
    data_pos = streaming_bytes.find(b"data")
    assert data_pos != -1
    streaming_bytes[data_pos + 4 : data_pos + 8] = b"\xff\xff\xff\xff"
    stream_wav = tmp_path / "streaming_header.wav"
    stream_wav.write_bytes(bytes(streaming_bytes))

    stream_stats = align_audio_segment(
        raw_audio_path=stream_wav,
        output_wav_path=tmp_path / "stream_aligned.wav",
        target_duration_seconds=3.0,
    )
    assert stream_stats["raw_duration"] == pytest.approx(1.2, abs=0.05)
    assert stream_stats["tempo_factor"] == 1.0
    assert read_wav_duration(tmp_path / "stream_aligned.wav") == pytest.approx(3.0, abs=0.001)


def test_sync_audio_to_run_zero_drift_and_mux_with_bgm(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_sync"
    clips_dir = run_dir / "clips"
    clip1 = _write_mp4(clips_dir / "clip_01.mp4", num_frames=16, fps=8)  # 2.0s
    clip2 = _write_mp4(clips_dir / "clip_02.mp4", num_frames=17, fps=8)  # 2.0s after 1-frame trim
    stitch_videos([clip1, clip2], run_dir / "final_video.mp4", trim_boundary_frame=True)

    plan = {
        "title": "Audio Sync Demo",
        "scenes": [
            {"scene_number": 1, "duration_seconds": 2.0, "narration": "Tenali enters the hall."},
            {"scene_number": 2, "duration_seconds": 2.0, "narration": ""},  # tests silent segment
        ],
    }
    (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    tts_wav_bytes = _write_tone_wav(tmp_path / "tts_sample.wav", duration_seconds=1.1).read_bytes()
    bgm_wav = _write_tone_wav(tmp_path / "bgm.wav", duration_seconds=1.5, freq_hz=220.0)

    tts_calls: list[dict[str, Any]] = []

    class FakeSpeech:
        def create(self, **kwargs: Any) -> Any:
            tts_calls.append(kwargs)
            return SimpleNamespace(read=lambda: tts_wav_bytes)

    fake_openai = SimpleNamespace(audio=SimpleNamespace(speech=FakeSpeech()))

    report = sync_audio_to_run(
        run_dir,
        bgm_path=bgm_wav,
        openai_client=fake_openai,  # type: ignore[arg-type]
    )

    assert len(tts_calls) == 1  # empty scene 2 skipped TTS and used silence
    assert report["sync_drift_ms"] < 2.0
    out_mp4 = Path(report["output_video_path"])
    assert out_mp4.is_file()

    # Verify muxed MP4 contains both video and AAC audio streams
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run(
        [ff, "-i", str(out_mp4)],
        capture_output=True,
        text=True,
    )
    stderr = probe.stderr
    assert "Video: h264" in stderr
    assert "Audio: aac" in stderr


def test_fastapi_sync_audio_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main,
        "sync_audio_to_run",
        lambda run_dir, **kwargs: {
            "run_dir": str(run_dir),
            "output_video_path": str(run_dir / "final_video_with_audio.mp4"),
            "sync_drift_ms": 0.0,
        },
    )
    client = TestClient(main.app)
    resp = client.post("/sync-audio", json={"run_id": "demo_v2", "voice": "ash"})
    assert resp.status_code == 200
    assert resp.json()["sync_drift_ms"] == 0.0
