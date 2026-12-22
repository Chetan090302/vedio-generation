"""Tests for Story-Only AI Characters mode, OpenAI portrait generation, and exact duration splits."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import character_generator
import main
from prompts import allocate_scene_durations
from scene_planner import CharacterAsset, plan_sequential_scenes


def _png_b64(color: tuple[int, int, int], size: tuple[int, int] = (32, 48)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_mp4(path: Path, num_frames: int = 12, fps: int = 12) -> Path:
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
            writer.send(Image.new("RGB", (64, 64), color=(i * 15, 100, 180)).tobytes())
    finally:
        writer.close()
    return path


def test_allocate_scene_durations_respects_user_seconds() -> None:
    d_15 = allocate_scene_durations(15.0, 4.8)
    assert len(d_15) == 4
    assert all(d <= 4.8 for d in d_15)
    assert sum(d_15) == pytest.approx(15.0)

    d_144 = allocate_scene_durations(14.4, 4.8)
    assert d_144 == [4.8, 4.8, 4.8]

    d_20 = allocate_scene_durations(20.0, 4.8)
    assert len(d_20) == 5
    assert sum(d_20) == pytest.approx(20.0)

    d_4 = allocate_scene_durations(4.0, 4.8)
    assert d_4 == [4.0]


def test_scene_planner_allocates_exact_total_duration(tmp_path: Path) -> None:
    img = tmp_path / "maya.png"
    Image.new("RGB", (64, 64), color=(180, 90, 60)).save(img)

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "title": "Exact 15s",
                                    "scenes": [
                                        {
                                            "scene_number": i,
                                            "speaker": "Maya",
                                            "input_source": "maya.png" if i == 1 else "previous_last_frame",
                                            "dialogue": f"Line {i}",
                                            "motion_prompt": "Speaks clearly.",
                                        }
                                        for i in range(1, 5)
                                    ],
                                }
                            )
                        )
                    )
                ]
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    plan = plan_sequential_scenes(
        story_text="Maya shares a 15 second update.",
        character_images=[{"path": str(img), "name": "Maya", "voice": "nova"}],
        target_duration_seconds=15.0,
        clip_duration_seconds=4.8,
        client=fake_openai,  # type: ignore[arg-type]
    )

    assert len(plan["scenes"]) == 4
    assert plan["total_target_seconds"] == pytest.approx(15.0)
    assert sum(s["duration_seconds"] for s in plan["scenes"]) == pytest.approx(15.0)


def test_generate_story_characters_with_model_fallback(tmp_path: Path) -> None:
    image_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "shared_visual_style": "Film still, warm lantern lighting",
                                    "characters": [
                                        {
                                            "name": "Detective Rao",
                                            "voice": "onyx",
                                            "role": "Investigator",
                                            "portrait_prompt": "Detective in trench coat",
                                        },
                                        {
                                            "name": "Unit 7",
                                            "voice": "onyx",  # deliberate duplicate to verify dedup
                                            "role": "Clockwork automaton",
                                            "portrait_prompt": "Brass automaton with glowing eyes",
                                        },
                                    ],
                                }
                            )
                        )
                    )
                ]
            )

    class FakeImages:
        def generate(self, **kwargs: Any) -> Any:
            image_calls.append(kwargs)
            if kwargs["model"] == "gpt-image-2.6-flare":
                raise RuntimeError("The model 'gpt-image-2.6-flare' does not exist")
            color = (40, 80, 160) if "Detective" in kwargs["prompt"] else (180, 120, 40)
            return SimpleNamespace(data=[SimpleNamespace(b64_json=_png_b64(color))])

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions()),
        images=FakeImages(),
    )

    assets = character_generator.generate_story_characters(
        story_text="Detective Rao questions Unit 7 in a rainy workshop.",
        output_dir=tmp_path / "chars",
        target_duration_seconds=15.0,
        aspect_ratio="16:9",
        client=fake_openai,  # type: ignore[arg-type]
    )

    assert len(assets) == 2
    assert assets[0].name == "Detective Rao"
    assert assets[1].name == "Unit 7"
    # Second character must be reassigned a distinct voice
    assert assets[0].voice != assets[1].voice
    assert all(a.path.is_file() for a in assets)
    assert all(call["size"] == "1536x1024" for call in image_calls)
    assert any(call["model"] == "gpt-image-2.6-sunburst" for call in image_calls)


def test_api_story_only_plan_and_direct_generate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for route in main.app.routes:
        if getattr(route, "name", None) == "runs":
            route.app.directory = str(main.RUNS_DIR)

    def _fake_generate_story_characters(*, story_text: str, output_dir: Path, **kwargs: Any) -> list[CharacterAsset]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        p1 = out / "elena.png"
        Image.new("RGB", (64, 96), color=(150, 90, 200)).save(p1, format="PNG")
        return [CharacterAsset(path=p1, name="Elena", voice="coral", notes="Astronaut")]

    monkeypatch.setattr(main, "generate_story_characters", _fake_generate_story_characters)
    monkeypatch.setattr(
        main,
        "plan_sequential_scenes",
        lambda **kwargs: {
            "title": "Orbit Message",
            "total_target_seconds": float(kwargs["target_duration_seconds"]),
            "clip_duration_seconds": float(kwargs["clip_duration_seconds"]),
            "delivery_mode": kwargs["delivery_mode"],
            "chaining_mode": kwargs["chaining_mode"],
            "characters": [{"name": "Elena", "image_file": "elena.png", "voice": "coral"}],
            "scenes": [
                {
                    "scene_number": 1,
                    "duration_seconds": 3.8,
                    "speaker": "Elena",
                    "voice": "coral",
                    "input_source": "elena.png",
                    "dialogue": "Earth looks peaceful from up here.",
                    "motion_prompt": "Elena speaks calmly.",
                }
            ],
        },
    )

    client = TestClient(main.app)

    # Custom mode without images still returns 400
    bad_resp = client.post(
        "/api/plan",
        data={"story_text": "Hello", "auto_characters": "false"},
    )
    assert bad_resp.status_code == 400

    # Story-Only mode works without any uploaded images
    plan_resp = client.post(
        "/api/plan",
        data={
            "story_text": "Elena sends a message home from orbit.",
            "auto_characters": "true",
            "target_duration_seconds": "15",
            "delivery_mode": "omniavatar",
        },
    )
    assert plan_resp.status_code == 200
    body = plan_resp.json()
    assert body["plan"]["auto_characters"] is True
    assert body["plan"]["total_target_seconds"] == pytest.approx(15.0)
    assert "elena.png" in body["character_urls"]

    # Direct generation in Story-Only mode (no run_id / no uploaded images)
    def _fake_generate_seq(**kwargs: Any) -> dict[str, Any]:
        out_dir = Path(kwargs["output_dir"])
        out_mp4 = _make_mp4(out_dir / "final_video_synced.mp4")
        return {"output_dir": str(out_dir), "final_video_path": str(out_mp4), "clips": []}

    monkeypatch.setattr(main, "generate_sequential_video", _fake_generate_seq)

    job_resp = client.post(
        "/api/jobs/generate",
        data={
            "story_text": "Elena sends a 15-second message from orbit.",
            "auto_characters": "true",
            "target_duration_seconds": "15",
            "delivery_mode": "omniavatar",
        },
    )
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]

    final_job: dict[str, Any] = {}
    for _ in range(40):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()
        if final_job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert final_job["status"] == "completed"
    assert "elena.png" in final_job["character_urls"]
    assert final_job["final_video_url"].endswith("/final_video_synced.mp4")
