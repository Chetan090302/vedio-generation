"""Tests for Telugu dialogue planning, Hugging Face Telugu TTS, lip-sync, and API routes."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import telugu_tts
from audio_sync import prepare_dialogue_audio_segments
from prompts import build_scene_planner_prompt, normalize_language
from scene_planner import CharacterAsset, plan_sequential_scenes
from telugu_tts import HuggingFaceTeluguTTSClient
from video_generator import generate_sequential_video


def _write_wav(path: Path, duration_seconds: float = 1.4, rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_seconds * rate))
    buf = bytearray()
    for i in range(n):
        val = int(9000 * math.sin(2.0 * math.pi * 440.0 * (i / rate)))
        buf.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(buf))
    return path


def _make_mp4(path: Path, num_frames: int = 16, fps: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=(64, 64),
        fps=fps,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=8,
    )
    writer.send(None)
    try:
        for i in range(num_frames):
            writer.send(Image.new("RGB", (64, 64), color=(i * 12, 160, 90)).tobytes())
    finally:
        writer.close()
    return path


def test_telugu_language_normalization_and_prompt(tmp_path: Path) -> None:
    assert normalize_language("English") == "en"
    assert normalize_language("Telugu") == "te"
    assert normalize_language("తెలుగు") == "te"

    prompt = build_scene_planner_prompt(
        story_text="Tenali meets the king.",
        character_images=[{"image_file": "tenali.png", "name": "Tenali", "voice": "echo"}],
        target_duration_seconds=15.0,
        clip_duration_seconds=4.8,
        language="te",
    )
    assert "TELUGU" in prompt
    assert '"language": "te"' in prompt

    img = tmp_path / "tenali.png"
    Image.new("RGB", (64, 64), color=(180, 120, 80)).save(img)

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "title": "తెనాలి కథ",
                                    "scenes": [
                                        {
                                            "scene_number": 1,
                                            "speaker": "Tenali",
                                            "input_source": "tenali.png",
                                            "dialogue": "నమస్కారం రాజా గారు!",
                                            "motion_prompt": "Tenali bows and speaks warmly.",
                                        }
                                    ],
                                }
                            )
                        )
                    )
                ]
            )

    plan = plan_sequential_scenes(
        story_text="Tenali greets the king.",
        character_images=[{"path": str(img), "name": "Tenali", "voice": "echo"}],
        target_duration_seconds=4.8,
        clip_duration_seconds=4.8,
        language="te",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),  # type: ignore[arg-type]
    )
    assert plan["language"] == "te"
    assert "నమస్కారం" in plan["scenes"][0]["dialogue"]


def test_hf_telugu_tts_fallback_between_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gradio_helpers.time.sleep", lambda _s: None)
    space_calls: list[dict[str, Any]] = []

    class FakeGradioClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.space_id = space_id

        def view_api(self, print_info: bool = False, return_format: str | None = None) -> dict[str, Any]:
            if self.space_id == telugu_tts.TELUGU_TTS_SPACE_PARLER:
                return {
                    "named_endpoints": {
                        "/predict": {
                            "parameters": [
                                {"parameter_name": "text", "component": "Textbox"},
                                {"parameter_name": "description", "component": "Textbox"},
                            ],
                            "returns": [{"component": "Audio"}],
                        }
                    }
                }
            return {
                "named_endpoints": {
                    "/synthesize": {
                        "parameters": [
                            {"parameter_name": "text", "component": "Textbox"},
                            {
                                "parameter_name": "voice",
                                "component": "Dropdown",
                                "choices": ["Bhavana", "Srinivas"],
                            },
                        ],
                        "returns": [{"component": "Audio"}],
                    }
                }
            }

        def submit(self, **kwargs: Any) -> Any:
            space_calls.append({"space_id": self.space_id, **kwargs})
            if self.space_id == telugu_tts.TELUGU_TTS_SPACE_PARLER:
                return SimpleNamespace(
                    result=lambda timeout=None: (_ for _ in ()).throw(RuntimeError("Space sleeping"))
                )
            wav = _write_wav(tmp_path / f"hima_{len(space_calls)}.wav")
            return SimpleNamespace(result=lambda timeout=None: {"audio": {"path": str(wav)}})

        def close(self) -> None:
            pass

    client = HuggingFaceTeluguTTSClient(hf_token="hf_test", client_factory=FakeGradioClient)
    out_wav, used_model = client.synthesize(
        text="నమస్కారం, మీరు ఎలా ఉన్నారు?",
        output_wav_path=tmp_path / "telugu_out.wav",
        voice="coral",
        style_note="warm",
    )

    assert out_wav.is_file()
    assert used_model == telugu_tts.TELUGU_TTS_SPACE_HIMA
    hima_call = [c for c in space_calls if c["space_id"] == telugu_tts.TELUGU_TTS_SPACE_HIMA][0]
    assert hima_call["voice"] == "Bhavana"
    assert hima_call["text"] == "నమస్కారం, మీరు ఎలా ఉన్నారు?"


def test_telugu_omniavatar_lip_sync_skips_openai_tts(tmp_path: Path) -> None:
    char_img = tmp_path / "hero.png"
    Image.new("RGB", (64, 64), color=(140, 120, 190)).save(char_img)

    hf_calls: list[dict[str, Any]] = []

    class FakeTeluguClient:
        def synthesize(self, **kwargs: Any) -> tuple[Path, str]:
            hf_calls.append(kwargs)
            p = _write_wav(Path(kwargs["output_wav_path"]), duration_seconds=1.2)
            return p, "ai4bharat/indic-parler-tts"

        def close(self) -> None:
            pass

    class FakeOmniAvatarGradio:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            pass

        def submit(self, **kwargs: Any) -> Any:
            clip = _make_mp4(tmp_path / "oa_te.mp4")
            return SimpleNamespace(result=lambda timeout=None: str(clip))

        def close(self) -> None:
            pass

    # OpenAI speech.create intentionally raises to prove Telugu bypasses OpenAI TTS
    failing_openai = SimpleNamespace(
        audio=SimpleNamespace(
            speech=SimpleNamespace(
                create=lambda **kwargs: (_ for _ in ()).throw(AssertionError("Should not call OpenAI TTS"))
            )
        )
    )

    from lipsync_generator import OmniAvatarClient

    result = generate_sequential_video(
        scene_plan={
            "title": "Telugu Lip Sync",
            "language": "te",
            "clip_duration_seconds": 3.0,
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 3.0,
                    "speaker": "రాము",
                    "voice": "onyx",
                    "input_source": "hero.png",
                    "dialogue": "ఈరోజు చాలా మంచి రోజు!",
                    "motion_prompt": "Character speaks Telugu warmly.",
                }
            ],
        },
        character_images=[{"path": str(char_img), "name": "రాము", "voice": "onyx"}],
        output_dir=tmp_path / "te_run",
        delivery_mode="omniavatar",
        language="te",
        telugu_tts_model="auto",
        omniavatar_client=OmniAvatarClient(hf_token="hf_test", client_factory=FakeOmniAvatarGradio),
        telugu_tts_client=FakeTeluguClient(),
        openai_client=failing_openai,
    )

    assert len(hf_calls) == 1
    assert hf_calls[0]["text"] == "ఈరోజు చాలా మంచి రోజు!"
    assert result["clips"][0]["lip_synced"] is True
    assert Path(result["final_video_path"]).is_file()


def test_telugu_openai_realtime_2_1_mini_and_voice_mapping(tmp_path: Path) -> None:
    import base64
    import struct

    char_img = tmp_path / "hero.png"
    Image.new("RGB", (64, 64), color=(140, 120, 190)).save(char_img)

    rt_connect_models: list[str] = []
    rt_payloads: list[dict[str, Any]] = []
    pcm_sample = b"".join(struct.pack("<h", 5000) for _ in range(2400))
    pcm_b64 = base64.b64encode(pcm_sample).decode("ascii")

    class FakeRealtimeConn:
        def __init__(self) -> None:
            self.response = SimpleNamespace(create=lambda **kw: rt_payloads.append(kw["response"]))

        def __enter__(self) -> "FakeRealtimeConn":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def __iter__(self):
            yield SimpleNamespace(type="response.output_audio.delta", delta=pcm_b64)
            yield SimpleNamespace(type="response.done", response=SimpleNamespace(status="completed"))

    fake_openai = SimpleNamespace(
        realtime=SimpleNamespace(
            connect=lambda **kw: (rt_connect_models.append(kw["model"]), FakeRealtimeConn())[1]
        )
    )

    class FakeOmniAvatarGradio:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            pass

        def submit(self, **kwargs: Any) -> Any:
            clip = _make_mp4(tmp_path / "oa_te_rt.mp4")
            return SimpleNamespace(result=lambda timeout=None: str(clip))

        def close(self) -> None:
            pass

    from lipsync_generator import OmniAvatarClient

    result = generate_sequential_video(
        scene_plan={
            "title": "Telugu Realtime Lip Sync",
            "language": "te",
            "telugu_tts_model": "openai:gpt-realtime-2.1-mini",
            "clip_duration_seconds": 3.0,
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 3.0,
                    "speaker": "Meera",
                    "voice": "nova",  # mapped to marin for Realtime
                    "voice_style": "Warm tone",
                    "input_source": "hero.png",
                    "dialogue": "నమస్కారం రాజా గారు!",
                    "motion_prompt": "Character speaks Telugu warmly.",
                }
            ],
        },
        character_images=[{"path": str(char_img), "name": "Meera", "voice": "nova"}],
        output_dir=tmp_path / "te_rt_run",
        delivery_mode="omniavatar",
        language="te",
        telugu_tts_model="openai:gpt-realtime-2.1-mini",
        omniavatar_client=OmniAvatarClient(hf_token="hf_test", client_factory=FakeOmniAvatarGradio),
        openai_client=fake_openai,
    )

    assert rt_connect_models == ["gpt-realtime-2.1-mini"]
    assert rt_payloads[0]["audio"]["output"]["voice"] == "marin"
    assert "Telugu" in rt_payloads[0]["instructions"]
    assert Path(result["final_video_path"]).is_file()


def test_openai_chat_audio_1_5_and_live_1_2_models(tmp_path: Path) -> None:
    import base64
    import struct
    from audio_sync import synthesize_scene_tts

    wav_b64 = base64.b64encode(_write_wav(tmp_path / "base.wav", 0.5).read_bytes()).decode("ascii")
    chat_calls: list[dict[str, Any]] = []
    fake_chat_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: (
                    chat_calls.append(kw),
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(audio=SimpleNamespace(data=wav_b64))
                            )
                        ]
                    ),
                )[1]
            )
        )
    )
    out_audio = synthesize_scene_tts(
        text="Hello world!",
        output_wav_path=tmp_path / "audio15.wav",
        voice="cedar",
        model="openai:gpt-audio-1.5",
        client=fake_chat_client,  # type: ignore[arg-type]
    )
    assert out_audio.is_file()
    assert chat_calls[0]["model"] == "gpt-audio-1.5"
    assert chat_calls[0]["audio"] == {"voice": "cedar", "format": "wav"}

    pcm_b64 = base64.b64encode(b"".join(struct.pack("<h", 4000) for _ in range(1200))).decode("ascii")
    live_starts: list[dict[str, Any]] = []

    class FakeLiveConn:
        def __init__(self) -> None:
            self.session = SimpleNamespace(start=lambda **kw: live_starts.append(kw["session"]))
            self.response = SimpleNamespace(
                item=SimpleNamespace(create=lambda **kw: None),
                create=lambda **kw: None,
            )

        def __enter__(self) -> "FakeLiveConn":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def __iter__(self):
            yield SimpleNamespace(type="session.started")
            yield SimpleNamespace(type="session.output_audio.delta", delta=pcm_b64)
            yield SimpleNamespace(type="session.closed")

    fake_live_client = SimpleNamespace(
        _mock_live=True,
        live=SimpleNamespace(connect=lambda: FakeLiveConn()),
    )
    out_live = synthesize_scene_tts(
        text="Welcome to Live voice.",
        output_wav_path=tmp_path / "live12.wav",
        voice="marin",
        model="openai:gpt-live-1.2",
        client=fake_live_client,  # type: ignore[arg-type]
    )
    assert out_live.is_file()
    assert live_starts[0]["model"] == "gpt-live-1.2"
    assert live_starts[0]["audio"]["output"]["voice"] == "marin"


def test_api_voices_and_telugu_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for route in main.app.routes:
        if getattr(route, "name", None) == "runs":
            route.app.directory = str(main.RUNS_DIR)

    client = TestClient(main.app)
    voices_payload = client.get("/api/voices").json()
    assert any(l["id"] == "te" for l in voices_payload["languages"])
    assert any(m["id"] == "openai:gpt-realtime-2.1-mini" for m in voices_payload["openai_voice_models"])
    assert any(m["id"] == "openai:gpt-live-1.2" for m in voices_payload["openai_voice_models"])
    assert any(
        m["id"] == telugu_tts.TELUGU_TTS_SPACE_PARLER
        for m in voices_payload["telugu_models"]
    )

    def _fake_chars(*, output_dir: Path, **kwargs: Any) -> list[CharacterAsset]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "tenali.png"
        Image.new("RGB", (64, 96), color=(190, 120, 80)).save(p, format="PNG")
        return [CharacterAsset(path=p, name="Tenali", voice="echo")]

    monkeypatch.setattr(main, "generate_story_characters", _fake_chars)
    monkeypatch.setattr(
        main,
        "plan_sequential_scenes",
        lambda **kwargs: {
            "title": "Telugu Story",
            "language": kwargs["language"],
            "total_target_seconds": 15.0,
            "clip_duration_seconds": 4.8,
            "delivery_mode": "omniavatar",
            "chaining_mode": "auto",
            "characters": [{"name": "Tenali", "image_file": "tenali.png", "voice": "echo"}],
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 3.8,
                    "speaker": "Tenali",
                    "voice": "echo",
                    "input_source": "tenali.png",
                    "dialogue": "నమస్కారం!",
                    "motion_prompt": "Tenali speaks warmly.",
                }
            ],
        },
    )

    resp = client.post(
        "/api/plan",
        data={
            "story_text": "Tenali welcomes everyone.",
            "auto_characters": "true",
            "target_duration_seconds": "15",
            "language": "te",
            "telugu_tts_model": "ai4bharat/indic-parler-tts",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["plan"]["language"] == "te"
    assert resp.json()["plan"]["telugu_tts_model"] == "ai4bharat/indic-parler-tts"
