"""Tests for character dialogue casting, OmniAvatar & LatentSync lip-sync, and API endpoints."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from lipsync_generator import LatentSyncClient, OmniAvatarClient
from scene_planner import plan_sequential_scenes
from video_generator import ZeroGPUVideoClient, generate_sequential_video


def _make_img(path: Path, rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=rgb).save(path, format="PNG")
    return path


def _make_wav_bytes(duration_seconds: float = 1.4, rate: int = 48000) -> bytes:
    path_samples = int(round(duration_seconds * rate))
    buf = bytearray()
    for i in range(path_samples):
        val = int(10000 * math.sin(2.0 * math.pi * 440.0 * (i / rate)))
        buf.extend(struct.pack("<hh", val, val))
    import io

    mem = io.BytesIO()
    with wave.open(mem, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(buf))
    return mem.getvalue()


def _make_mp4(path: Path, num_frames: int = 16, fps: int = 16, size: tuple[int, int] = (64, 64)) -> Path:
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
        for i in range(num_frames):
            writer.send(Image.new("RGB", size, color=((i * 20) % 255, 120, 60)).tobytes())
    finally:
        writer.close()
    return path


def test_speaker_change_forces_cut_to_character_image(tmp_path: Path) -> None:
    tenali = _make_img(tmp_path / "tenali.png", (200, 100, 50))
    king = _make_img(tmp_path / "king.png", (50, 100, 200))

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            # LLM forgets to switch input_source on scene 2 when speaker changes!
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "title": "Dialogue Cut Test",
                                    "scenes": [
                                        {
                                            "scene_number": 1,
                                            "speaker": "Tenali Ramakrishna",
                                            "input_source": "tenali.png",
                                            "dialogue": "Look at this glowing brass lamp, Your Majesty.",
                                            "motion_prompt": "Tenali speaks warmly.",
                                        },
                                        {
                                            "scene_number": 2,
                                            "speaker": "King Krishnadevaraya",
                                            "input_source": "previous_last_frame",
                                            "dialogue": "Tell me what secret it hides, Tenali!",
                                            "motion_prompt": "King speaks curiously.",
                                        },
                                        {
                                            "scene_number": 3,
                                            "speaker": "King Krishnadevaraya",
                                            "input_source": "previous_last_frame",
                                            "dialogue": "Show the court your clever trick now.",
                                            "motion_prompt": "King continues speaking.",
                                        },
                                    ],
                                }
                            )
                        )
                    )
                ]
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    plan = plan_sequential_scenes(
        story_text="Tenali shows the king a secret.",
        character_images=[
            {"path": str(tenali), "name": "Tenali Ramakrishna", "voice": "echo"},
            {"path": str(king), "name": "King Krishnadevaraya", "voice": "onyx"},
        ],
        target_duration_seconds=14.4,
        clip_duration_seconds=4.8,
        chaining_mode="auto",
        delivery_mode="omniavatar",
        client=fake_openai,  # type: ignore[arg-type]
    )

    assert plan["scenes"][0]["input_source"] == "tenali.png"
    assert plan["scenes"][0]["voice"] == "echo"
    # Speaker changed -> forced cut to king.png!
    assert plan["scenes"][1]["input_source"] == "king.png"
    assert plan["scenes"][1]["voice"] == "onyx"
    # Same speaker continues -> chained from previous_last_frame!
    assert plan["scenes"][2]["input_source"] == "previous_last_frame"


def test_omniavatar_sequential_lip_sync_and_stitching(tmp_path: Path) -> None:
    tenali = _make_img(tmp_path / "tenali.png", (200, 100, 50))
    king = _make_img(tmp_path / "king.png", (50, 100, 200))
    wav_bytes = _make_wav_bytes(1.6)

    fake_openai = SimpleNamespace(
        audio=SimpleNamespace(
            speech=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(read=lambda: wav_bytes)
            )
        )
    )

    oa_calls: list[dict[str, Any]] = []

    class FakeOmniAvatarGradio:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.space_id = space_id

        def submit(self, **kwargs: Any) -> Any:
            oa_calls.append(kwargs)
            clip_out = _make_mp4(tmp_path / f"oa_{len(oa_calls)}.mp4", num_frames=25, fps=25)
            return SimpleNamespace(result=lambda timeout=None: {"video": {"path": str(clip_out)}})

        def close(self) -> None:
            pass

    oa_client = OmniAvatarClient(hf_token="hf_test", client_factory=FakeOmniAvatarGradio)
    plan = {
        "title": "OmniAvatar Test",
        "clip_duration_seconds": 3.0,
        "scenes": [
            {
                "scene_number": 1,
                "duration_seconds": 3.0,
                "speaker": "Tenali",
                "voice": "echo",
                "input_source": "tenali.png",
                "dialogue": "Greetings Your Majesty!",
                "motion_prompt": "Tenali speaks toward camera.",
            },
            {
                "scene_number": 2,
                "duration_seconds": 3.0,
                "speaker": "Tenali",
                "voice": "echo",
                "input_source": "previous_last_frame",
                "dialogue": "Watch this clever trick.",
                "motion_prompt": "Tenali continues speaking.",
            },
            {
                "scene_number": 3,
                "duration_seconds": 3.0,
                "speaker": "King",
                "voice": "onyx",
                "input_source": "king.png",
                "dialogue": "Show me right away!",
                "motion_prompt": "King speaks from throne.",
            },
        ],
    }

    res = generate_sequential_video(
        scene_plan=plan,
        character_images=[
            {"path": str(tenali), "name": "Tenali", "voice": "echo"},
            {"path": str(king), "name": "King", "voice": "onyx"},
        ],
        output_dir=tmp_path / "oa_run",
        delivery_mode="omniavatar",
        omniavatar_client=oa_client,
        openai_client=fake_openai,
    )

    assert len(oa_calls) == 3
    assert "tenali.png" in str(oa_calls[0]["image_path"])
    assert "last_frame_01.png" in str(oa_calls[1]["image_path"])
    assert "king.png" in str(oa_calls[2]["image_path"])
    assert all(c["lip_synced"] is True for c in res["clips"])

    out_mp4 = Path(res["final_video_path"])
    assert out_mp4.is_file()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run([ff, "-i", str(out_mp4)], capture_output=True, text=True)
    assert "Video: h264" in probe.stderr
    assert "Audio: aac" in probe.stderr


def test_latentsync_fallback_on_non_quota_error(tmp_path: Path) -> None:
    char_img = _make_img(tmp_path / "hero.png", (120, 180, 90))
    wav_bytes = _make_wav_bytes(1.2)
    fake_openai = SimpleNamespace(
        audio=SimpleNamespace(
            speech=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(read=lambda: wav_bytes)
            )
        )
    )

    class FakeBaseClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.config = None

        def view_api(self, print_info: bool = True, return_format: str | None = None) -> dict[str, Any]:
            return {
                "named_endpoints": {
                    "/generate_video": {
                        "parameters": [
                            {"parameter_name": "input_image", "component": "Image"},
                            {"parameter_name": "prompt", "component": "Textbox"},
                        ],
                        "returns": [{"component": "Video"}],
                    }
                }
            }

        def submit(self, **kwargs: Any) -> Any:
            p = _make_mp4(tmp_path / "base_clip.mp4", num_frames=16, fps=16)
            return SimpleNamespace(result=lambda timeout=None: str(p))

        def close(self) -> None:
            pass

    class FakeLatentSync:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            pass

        def submit(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                result=lambda timeout=None: (_ for _ in ()).throw(
                    RuntimeError("No face detected in frame")
                )
            )

        def close(self) -> None:
            pass

    res = generate_sequential_video(
        scene_plan={
            "title": "LatentSync Fallback",
            "clip_duration_seconds": 2.0,
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 2.0,
                    "speaker": "Hero",
                    "voice": "echo",
                    "input_source": "hero.png",
                    "dialogue": "Hello world!",
                    "motion_prompt": "Hero turns.",
                }
            ],
        },
        character_images=[{"path": str(char_img), "name": "Hero", "voice": "echo"}],
        output_dir=tmp_path / "ls_run",
        delivery_mode="latentsync",
        video_client=ZeroGPUVideoClient(hf_token="hf_test", client_factory=FakeBaseClient),
        latentsync_client=LatentSyncClient(hf_token="hf_test", client_factory=FakeLatentSync),
        openai_client=fake_openai,
    )

    # Even when LatentSync face detection fails, fallback preserves frame-locked audio MP4
    assert res["clips"][0]["lip_synced"] is False
    assert Path(res["final_video_path"]).is_file()


def test_api_plan_jobs_and_runs_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # Re-mount StaticFiles on temporary RUNS_DIR for TestClient serving test
    for route in main.app.routes:
        if getattr(route, "name", None) == "runs":
            route.app.directory = str(main.RUNS_DIR)

    img_path = _make_img(tmp_path / "tenali.png", (200, 120, 60))

    monkeypatch.setattr(
        main,
        "plan_sequential_scenes",
        lambda **kwargs: {
            "title": "API Story",
            "total_target_seconds": 10.0,
            "clip_duration_seconds": 4.8,
            "delivery_mode": "omniavatar",
            "chaining_mode": "auto",
            "characters": [{"name": "Tenali", "image_file": "tenali.png", "voice": "echo"}],
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 4.8,
                    "speaker": "Tenali",
                    "voice": "echo",
                    "input_source": "tenali.png",
                    "dialogue": "Greetings!",
                    "motion_prompt": "Tenali speaks.",
                }
            ],
        },
    )

    def _fake_run_pipeline(**kwargs: Any) -> dict[str, Any]:
        out_dir = Path(kwargs["output_dir"])
        out_mp4 = _make_mp4(out_dir / "final_video_synced.mp4", num_frames=16, fps=16)
        return {"output_dir": str(out_dir), "result": {"final_video_path": str(out_mp4)}}

    monkeypatch.setattr(main, "run_pipeline", _fake_run_pipeline)

    client = TestClient(main.app)
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "ash" in client.get("/api/voices").json()["voices"]

    with img_path.open("rb") as f:
        plan_resp = client.post(
            "/api/plan",
            data={
                "story_text": "Tenali greets the court.",
                "characters_json": json.dumps([{"name": "Tenali", "voice": "echo"}]),
                "delivery_mode": "omniavatar",
            },
            files=[("images", ("tenali.png", f, "image/png"))],
        )
    assert plan_resp.status_code == 200
    run_id = plan_resp.json()["run_id"]
    assert plan_resp.json()["plan"]["title"] == "API Story"

    job_resp = client.post(
        "/api/jobs/generate",
        data={"run_id": run_id, "delivery_mode": "omniavatar"},
    )
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]

    # Wait briefly for background thread to complete
    final_job: dict[str, Any] = {}
    for _ in range(30):
        status_resp = client.get(f"/api/jobs/{job_id}")
        assert status_resp.status_code == 200
        final_job = status_resp.json()
        if final_job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert final_job["status"] == "completed"
    assert final_job["final_video_url"] == f"/runs/{run_id}/final_video_synced.mp4"
    assert any(r["run_id"] == run_id for r in client.get("/api/runs").json()["runs"])
