"""Automated tests for sequential character-image-to-video pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from prompts import build_scene_planner_prompt
from scene_planner import plan_sequential_scenes
from video_generator import (
    ZeroGPUQuotaError,
    ZeroGPUVideoClient,
    generate_sequential_video,
    inspect_i2v_endpoint,
)
from video_utils import extract_last_frame, prepare_input_image, stitch_videos


def _make_rgb_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return path


def _write_synthetic_mp4(path: Path, colors: list[tuple[int, int, int]], size: tuple[int, int] = (64, 64), fps: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=size,
        fps=fps,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=9,
    )
    writer.send(None)
    try:
        for rgb in colors:
            frame = Image.new("RGB", size, color=rgb).tobytes()
            writer.send(frame)
    finally:
        writer.close()
    return path


def _read_mp4_frames(path: Path) -> list[tuple[int, int, int]]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        meta = next(reader)
        w, h = meta["size"]
        centers: list[tuple[int, int, int]] = []
        for frame_bytes in reader:
            img = Image.frombytes("RGB", (w, h), frame_bytes)
            centers.append(img.getpixel((w // 2, h // 2)))
        return centers
    finally:
        reader.close()


def _is_dominant_channel(rgb: tuple[int, int, int], channel: int) -> bool:
    return rgb[channel] > 180 and all(rgb[i] < 80 for i in range(3) if i != channel)


def test_prompt_computes_required_clip_count() -> None:
    prompt_8s = build_scene_planner_prompt(
        story_text="Tenali solves a riddle in the royal court.",
        character_images=[{"image_file": "tenali.png", "name": "Tenali"}],
        target_duration_seconds=30.0,
        clip_duration_seconds=8.0,
    )
    assert "Required number of sequential scenes/clips: 4" in prompt_8s

    prompt_5s = build_scene_planner_prompt(
        story_text="Tenali solves a riddle in the royal court.",
        character_images=[{"image_file": "tenali.png", "name": "Tenali"}],
        target_duration_seconds=30.0,
        clip_duration_seconds=5.0,
    )
    assert "Required number of sequential scenes/clips: 6" in prompt_5s


def test_scene_planner_encodes_vision_and_enforces_last_frame_chaining(tmp_path: Path) -> None:
    img1 = _make_rgb_image(tmp_path / "tenali.png", (255, 0, 0), size=(80, 120))
    img2 = _make_rgb_image(tmp_path / "king.png", (0, 255, 0), size=(80, 120))

    captured_calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_calls.append(kwargs)
            payload = {
                "title": "Royal Riddle",
                "scenes": [
                    {
                        "scene_number": 1,
                        "input_source": "tenali.png",
                        "motion_prompt": "Tenali smiles and bows slightly.",
                    },
                    {
                        "scene_number": 2,
                        # Intentionally pass king.png to test strict last_frame enforcement
                        "input_source": "king.png",
                        "motion_prompt": "Camera pans smoothly across the court.",
                    },
                ],
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    plan = plan_sequential_scenes(
        story_text="Tenali answers the king.",
        character_images=[img1, img2],
        target_duration_seconds=16.0,
        clip_duration_seconds=8.0,
        chaining_mode="last_frame",
        client=fake_openai,  # type: ignore[arg-type]
    )

    assert len(captured_calls) == 1
    user_parts = captured_calls[0]["messages"][1]["content"]
    image_parts = [p for p in user_parts if p["type"] == "image_url"]
    assert len(image_parts) == 2
    assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    assert len(plan["scenes"]) == 2
    assert plan["scenes"][0]["input_source"] == "tenali.png"
    assert plan["scenes"][1]["input_source"] == "previous_last_frame"

    auto_plan = plan_sequential_scenes(
        story_text="Tenali answers the king.",
        character_images=[img1, img2],
        target_duration_seconds=16.0,
        clip_duration_seconds=8.0,
        chaining_mode="auto",
        client=fake_openai,  # type: ignore[arg-type]
    )
    assert auto_plan["scenes"][1]["input_source"] == "king.png"


def test_prepare_extract_and_stitch_real_mp4(tmp_path: Path) -> None:
    rgba_path = tmp_path / "char_rgba.png"
    Image.new("RGBA", (73, 105), color=(200, 100, 50, 255)).save(rgba_path)
    norm_path = prepare_input_image(rgba_path, tmp_path / "norm.png", align_multiple=16)
    with Image.open(norm_path) as norm_img:
        assert norm_img.mode == "RGB"
        assert norm_img.size[0] % 16 == 0
        assert norm_img.size[1] % 16 == 0

    clip1 = _write_synthetic_mp4(
        tmp_path / "clip1.mp4",
        [(255, 0, 0), (0, 255, 0)],
    )
    clip2 = _write_synthetic_mp4(
        tmp_path / "clip2.mp4",
        [(0, 255, 0), (0, 0, 255)],
    )

    last_frame = extract_last_frame(clip1, tmp_path / "last1.png")
    with Image.open(last_frame) as lf:
        assert _is_dominant_channel(lf.getpixel((32, 32)), 1)  # green

    stitched_trimmed = stitch_videos(
        [clip1, clip2],
        tmp_path / "stitched_trimmed.mp4",
        trim_boundary_frame=True,
    )
    frames_trimmed = _read_mp4_frames(stitched_trimmed)
    assert len(frames_trimmed) == 3
    assert _is_dominant_channel(frames_trimmed[0], 0)
    assert _is_dominant_channel(frames_trimmed[1], 1)
    assert _is_dominant_channel(frames_trimmed[2], 2)

    stitched_untrimmed = stitch_videos(
        [clip1, clip2],
        tmp_path / "stitched_untrimmed.mp4",
        trim_boundary_frame=False,
    )
    assert len(_read_mp4_frames(stitched_untrimmed)) == 4


def test_inspect_endpoint_and_sequential_chaining(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api_info = {
        "named_endpoints": {
            "/helper": {
                "parameters": [{"parameter_name": "text", "component": "Textbox"}],
                "returns": [{"component": "Textbox"}],
            },
            "/generate_video": {
                "parameters": [
                    {"parameter_name": "input_image", "component": "Image"},
                    {"parameter_name": "prompt", "component": "Textbox"},
                    {"parameter_name": "negative_prompt", "component": "Textbox"},
                    {"parameter_name": "duration_seconds", "component": "Slider"},
                    {"parameter_name": "steps", "component": "Slider"},
                    {"parameter_name": "seed", "component": "Number"},
                    {"parameter_name": "randomize_seed", "component": "Checkbox"},
                ],
                "returns": [
                    {"component": "Video"},
                    {"component": "Number"},
                ],
            },
        }
    }
    config = {
        "components": [
            {"id": 10, "type": "image", "props": {"label": "Input Image"}},
            {"id": 11, "type": "textbox", "props": {"label": "Prompt"}},
            {"id": 12, "type": "textbox", "props": {"label": "Negative Prompt"}},
            {"id": 13, "type": "slider", "props": {"label": "Video Length", "minimum": 0.5, "maximum": 5.1}},
            {"id": 14, "type": "slider", "props": {"label": "Steps", "minimum": 1, "maximum": 20}},
            {"id": 15, "type": "number", "props": {"label": "Seed"}},
            {"id": 16, "type": "checkbox", "props": {"label": "Randomize seed"}},
        ],
        "dependencies": [
            {"api_name": "generate_video", "inputs": [10, 11, 12, 13, 14, 15, 16]},
        ],
    }
    mapping = inspect_i2v_endpoint(api_info, config=config)
    assert mapping.api_name == "/generate_video"
    assert mapping.image_param == "input_image"
    assert mapping.duration_param == "duration_seconds"
    assert mapping.duration_max == 5.1

    char_img = _make_rgb_image(tmp_path / "hero.png", (255, 0, 0), size=(64, 64))
    submit_calls: list[dict[str, Any]] = []
    client_init_kwargs: list[dict[str, Any]] = []
    # Avoid real sleep during retry test
    monkeypatch.setattr("gradio_helpers.time.sleep", lambda _s: None)

    class FakeJob:
        def __init__(self, result_path: Path, fail_once: bool = False) -> None:
            self._result_path = result_path
            self._fail_once = fail_once
            self._attempts = 0

        def result(self, timeout: float | None = None) -> Any:
            if self._fail_once and self._attempts == 0:
                self._attempts += 1
                raise RuntimeError("No GPU is currently available")
            return ({"video": {"path": str(self._result_path)}, "subtitles": None}, 42)

    class FakeGradioClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            client_init_kwargs.append({"space_id": space_id, **kwargs})
            self.config = config
            self._call_num = 0

        def view_api(self, print_info: bool = True, return_format: str | None = None) -> dict[str, Any]:
            return api_info

        def submit(self, **kwargs: Any) -> FakeJob:
            submit_calls.append(kwargs)
            self._call_num += 1
            if "steps forward" in kwargs["prompt"]:
                clip_out = _write_synthetic_mp4(
                    tmp_path / "remote_clip_1.mp4",
                    [(255, 0, 0), (0, 255, 0)],
                )
                return FakeJob(clip_out, fail_once=(self._call_num == 1))
            clip_out = _write_synthetic_mp4(
                tmp_path / "remote_clip_2.mp4",
                [(0, 255, 0), (0, 0, 255)],
            )
            return FakeJob(clip_out)

        def close(self) -> None:
            pass

    zg_client = ZeroGPUVideoClient(
        space_id="zerogpu-aoti/wan2-2-fp8da-aoti-faster",
        hf_token="hf_test_token",
        client_factory=FakeGradioClient,
    )

    scene_plan = {
        "title": "Test Chain",
        "clip_duration_seconds": 8.0,
        "scenes": [
            {
                "scene_number": 1,
                "duration_seconds": 8.0,
                "input_source": "hero.png",
                "motion_prompt": "Hero steps forward.",
                "negative_prompt": "blur",
            },
            {
                "scene_number": 2,
                "duration_seconds": 8.0,
                "input_source": "previous_last_frame",
                "motion_prompt": "Hero raises sword.",
                "negative_prompt": "blur",
            },
        ],
    }

    out_dir = tmp_path / "run_01"
    result = generate_sequential_video(
        scene_plan=scene_plan,
        character_images=[char_img],
        output_dir=out_dir,
        video_client=zg_client,
        sync_audio=False,
        steps=4,
        seed=100,
    )

    assert len(submit_calls) == 3  # 1 failed + 1 retry for clip 1, 1 for clip 2
    assert client_init_kwargs[0]["token"] == "hf_test_token"
    assert submit_calls[0]["duration_seconds"] == 5.1  # clamped from 8.0 -> 5.1
    assert submit_calls[0]["steps"] == 4
    assert submit_calls[0]["seed"] == 100
    assert submit_calls[-1]["seed"] == 101
    assert "last_frame_01.png" in str(submit_calls[-1]["input_image"])

    # Verify clip 2 received clip 1's extracted last frame (which is green)!
    clip2_input = Path(result["clips"][1]["input_image"])
    assert clip2_input.name == "last_frame_01.png"
    with Image.open(clip2_input) as c2_in:
        assert _is_dominant_channel(c2_in.getpixel((32, 32)), 1)

    final_mp4 = Path(result["final_video_path"])
    assert final_mp4.is_file()
    assert len(_read_mp4_frames(final_mp4)) == 3

    # Verify resume skips existing clips without new Gradio submissions
    prev_submits = len(submit_calls)
    generate_sequential_video(
        scene_plan=scene_plan,
        character_images=[char_img],
        output_dir=out_dir,
        video_client=zg_client,
        sync_audio=False,
        resume=True,
    )
    assert len(submit_calls) == prev_submits


def test_zerogpu_quota_error_fails_fast(tmp_path: Path) -> None:
    char_img = _make_rgb_image(tmp_path / "hero.png", (255, 0, 0))

    class QuotaJob:
        def result(self, timeout: float | None = None) -> Any:
            raise RuntimeError("You have exceeded your GPU quota. Please retry in 0:30:00.")

    class QuotaClient:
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

        def submit(self, **kwargs: Any) -> QuotaJob:
            return QuotaJob()

    client = ZeroGPUVideoClient(hf_token="hf_test", client_factory=QuotaClient)
    with pytest.raises(ZeroGPUQuotaError):
        client.generate_clip(
            image_path=char_img,
            prompt="Move forward",
            output_path=tmp_path / "out.mp4",
            max_retries=3,
        )


def test_fastapi_health_and_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    char_img = _make_rgb_image(tmp_path / "hero.png", (255, 0, 0))

    monkeypatch.setattr(
        main,
        "plan_sequential_scenes",
        lambda **kwargs: {
            "title": "Demo",
            "scenes": [{"scene_number": 1, "input_source": "hero.png", "motion_prompt": "Walk"}],
        },
    )

    api_client = TestClient(main.app)
    assert api_client.get("/health").json() == {"status": "ok"}

    resp = api_client.post(
        "/plan",
        json={
            "story_text": "Hero walks forward.",
            "character_images": [str(char_img)],
            "target_duration_seconds": 30,
            "clip_duration_seconds": 8,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["title"] == "Demo"
