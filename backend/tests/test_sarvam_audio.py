from __future__ import annotations

import sys
from pathlib import Path

from types import SimpleNamespace

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services import sarvam_audio


def test_keeps_narration_longer_than_seventy_seconds(
    tmp_path: Path,
    monkeypatch,
) -> None:
    story = {
        "scenes": [
            {
                "telugu_text": f"Scene {index}",
                "emotion": "normal",
            }
            for index in range(1, 7)
        ]
    }
    generated: list[Path] = []

    def fake_generate(text, emotion, output_path) -> None:
        path = Path(output_path)
        path.write_bytes(b"audio")
        generated.append(path)

    monkeypatch.setattr(sarvam_audio, "_generate_audio", fake_generate)
    monkeypatch.setattr(sarvam_audio, "audio_duration", lambda _: 15.0)
    def reject_audio_adjustment(*args) -> None:
        raise AssertionError("Long audio should not be sped up or truncated.")

    monkeypatch.setattr(sarvam_audio, "_run_ffmpeg", reject_audio_adjustment)

    paths, durations = sarvam_audio.generate_scene_audio(
        story,
        tmp_path / "audio",
    )

    assert len(paths) == 6
    assert paths == generated
    assert sum(durations) == 90.0


def test_validates_video_longer_than_seventy_seconds(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(sarvam_audio, "_get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(sarvam_audio, "_video_duration", lambda _: 90.0)
    monkeypatch.setattr(
        sarvam_audio.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stderr="Stream #0:0: Video: h264\nStream #0:1: Audio: aac"
        ),
    )

    assert sarvam_audio.validate_final_video(video) == 90.0


def test_muxes_scene_voice_track_into_video(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "silent.mp4"
    audio = tmp_path / "scene.wav"
    output = tmp_path / "clips_with_audio" / "scene.mp4"
    video.write_bytes(b"video")
    audio.write_bytes(b"audio")
    commands: list[list[str]] = []
    monkeypatch.setattr(sarvam_audio, "_video_duration", lambda _: 8.0)
    monkeypatch.setattr(sarvam_audio, "_get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(
        sarvam_audio,
        "_run_ffmpeg",
        lambda command, operation: commands.append(list(command)),
    )

    sarvam_audio.mux_scene_audio(video, audio, 10.0, output)

    command = commands[0]
    assert command[command.index("-map") + 1] == "0:v:0"
    audio_map_index = command.index("-map", command.index("-map") + 1)
    assert command[audio_map_index + 1] == "1:a:0"
    vf = command[command.index("-vf") + 1]
    assert "setpts=1.250000*PTS" in vf
    assert "fps=16" in vf
    assert "tpad=stop_mode=clone" not in vf
    assert output.parent.is_dir()


def test_muxes_scene_voice_track_falls_back_to_tpad_for_very_short_video(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = tmp_path / "short.mp4"
    audio = tmp_path / "scene.wav"
    output = tmp_path / "clips_with_audio" / "scene.mp4"
    video.write_bytes(b"video")
    audio.write_bytes(b"audio")
    commands: list[list[str]] = []
    monkeypatch.setattr(sarvam_audio, "_video_duration", lambda _: 5.0)
    monkeypatch.setattr(sarvam_audio, "_get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(
        sarvam_audio,
        "_run_ffmpeg",
        lambda command, operation: commands.append(list(command)),
    )

    sarvam_audio.mux_scene_audio(video, audio, 10.0, output)

    vf = commands[0][commands[0].index("-vf") + 1]
    assert "setpts=1.350000*PTS" in vf
    assert "tpad=stop_mode=clone:stop_duration=3.250" in vf


def test_concatenates_exactly_six_narrated_scene_clips(
    tmp_path: Path,
    monkeypatch,
) -> None:
    clips = []
    for index in range(1, 7):
        clip = tmp_path / f"scene_{index}.mp4"
        clip.write_bytes(b"clip")
        clips.append(clip)

    commands: list[list[str]] = []
    monkeypatch.setattr(sarvam_audio, "_get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(
        sarvam_audio,
        "_run_ffmpeg",
        lambda command, operation: commands.append(list(command)),
    )
    concat_file = tmp_path / "run" / "clips.txt"

    sarvam_audio.concatenate_narrated_clips(
        clips,
        tmp_path / "run" / "final.mp4",
        concat_file,
    )

    assert len(concat_file.read_text(encoding="utf-8").splitlines()) == 6
    assert commands[0][commands[0].index("-c") + 1] == "copy"


def test_tts_provider_env_switching(monkeypatch) -> None:
    monkeypatch.setattr(sarvam_audio, "load_repo_env", lambda: None)
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    assert sarvam_audio.get_tts_provider() == "sarvam"
    monkeypatch.setenv("TTS_PROVIDER", "elevenlabs")
    assert sarvam_audio.get_tts_provider() == "elevenlabs"
    monkeypatch.setenv("TTS_PROVIDER", "ai4bharat")
    try:
        sarvam_audio.get_tts_provider()
        raise AssertionError("Expected ValueError for removed ai4bharat provider")
    except ValueError:
        pass
    monkeypatch.setenv("TTS_PROVIDER", "unknown")
    try:
        sarvam_audio.get_tts_provider()
        raise AssertionError("Expected ValueError for unsupported provider")
    except ValueError:
        pass
