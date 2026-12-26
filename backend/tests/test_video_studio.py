"""Unit tests for Story Builder's 3D animated scenes and full-context prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import (  # noqa: E402
    SCENE_COUNT,
    SCENE_DURATION_SECONDS,
    TOTAL_VIDEO_SECONDS,
    get_static_characters,
)
from app.core.prompts import build_full_context_video_prompt  # noqa: E402
from app.services.story_planner import COMPOSITE_PREFIX, plan_60s_story  # noqa: E402
from app.services.video_generator import _resolve_scene_input  # noqa: E402


def test_static_characters_exist() -> None:
    chars = get_static_characters()
    assert len(chars) == 2
    assert {c["name"] for c in chars} == {"Tenali Ramakrishna", "Sri Krishnadevaraya"}
    for ch in chars:
        assert Path(ch["path"]).is_file()


def test_60s_constants() -> None:
    assert SCENE_COUNT == 6
    assert SCENE_DURATION_SECONDS == 10.0
    assert TOTAL_VIDEO_SECONDS == 60.0


def test_video_scene_inputs_start_with_input_image_then_chain_frames(tmp_path: Path) -> None:
    input_image = tmp_path / "input.png"
    previous_frame = tmp_path / "last_frame.png"

    assert _resolve_scene_input(input_image, None, 1) == input_image
    assert _resolve_scene_input(input_image, previous_frame, 2) == previous_frame
    assert _resolve_scene_input(input_image, None, 2) == input_image


def test_dynamic_two_shot_and_full_context_prompt() -> None:
    fake_client = MagicMock()
    expand_resp = MagicMock()
    expand_resp.choices = [
        MagicMock(message=MagicMock(content="Rich detailed Vijayanagara visual story."))
    ]
    scenes_payload = {
        "title": "The Royal Mirror",
        "visual_bible": {
            "style": "Stylized 3D animated golden period drama",
            "setting": "Vijayanagara carved sandstone royal court",
            "character_anchors": {
                "Tenali Ramakrishna": "Clever advisor in silk angavastram",
                "Sri Krishnadevaraya": "Emperor in golden crown and crimson robes",
            },
        },
        "scenes": [
            {
                "scene_number": 1,
                "duration_seconds": 10.0,
                "framing": "single",
                "characters_in_frame": ["Tenali Ramakrishna"],
                "summary": "Tenali enters with a brass mirror.",
                "previous_beat": "Opening shot",
                "camera": "Slow dolly-in",
                "first_half_prompt": "Tenali walks into golden lamp light holding a mirror.",
                "second_half_prompt": "He turns the mirror toward the throne with a knowing smile.",
                "end_state": "Mirror angled forward",
            },
            {
                "scene_number": 2,
                "duration_seconds": 10.0,
                "framing": "two_shot",
                "characters_in_frame": ["Tenali Ramakrishna", "Sri Krishnadevaraya"],
                "supporting_cast": "Six court ministers in muted silk turbans leaning forward in awe; two spear-bearing guards flanking the carved sandstone pillars.",
                "summary": "Both stand together examining the reflection.",
                "previous_beat": "Mirror angled forward",
                "camera": "Gentle lateral track",
                "first_half_prompt": "Tenali presents the mirror to the King.",
                "second_half_prompt": "The King laughs warmly while nodding at Tenali.",
                "end_state": "Shared smile in warm amber light",
            },
        ],
    }
    scenes_resp = MagicMock()
    scenes_resp.choices = [MagicMock(message=MagicMock(content=json.dumps(scenes_payload)))]
    fake_client.chat.completions.create.side_effect = [expand_resp, scenes_resp]

    plan = plan_60s_story(
        "Tenali surprises the King with a mirror.",
        client=fake_client,
    )
    expand_request = fake_client.chat.completions.create.call_args_list[0].kwargs
    scene_request = fake_client.chat.completions.create.call_args_list[1].kwargs
    assert expand_request["max_completion_tokens"] == 1600
    assert scene_request["max_completion_tokens"] == 12000
    assert "max_tokens" not in expand_request
    assert "max_tokens" not in scene_request
    assert isinstance(scene_request["messages"][1]["content"], str)
    assert "image_file" not in scene_request["messages"][1]["content"]
    assert len(plan["scenes"]) == 6
    assert plan["scenes"][0]["input_source"] == "tenali_ramakrishna.jpg"
    assert plan["scenes"][1]["framing"] == "two_shot"
    assert plan["scenes"][1]["input_source"].startswith(COMPOSITE_PREFIX)
    assert len(plan["scenes"][1]["characters_in_frame"]) == 2
    assert "photorealistic" in plan["scenes"][1]["negative_prompt"]

    prompt = build_full_context_video_prompt(plan, plan["scenes"][1], part_index=1, total_parts=2)
    assert "The Royal Mirror" in prompt
    assert "Stylized 3D animated golden period drama" in prompt
    assert "Never use live-action, photographic, or photorealistic rendering." in prompt
    assert "LEFT side of frame" in prompt
    assert "RIGHT side of frame" in prompt
    assert "Tenali presents the mirror to the King." in prompt

    mid_prompt = build_full_context_video_prompt(plan, plan["scenes"][1], part_index=2, total_parts=3)
    assert "Smoothly bridge the ongoing action" in mid_prompt
    assert "The King laughs warmly" not in mid_prompt

    end_prompt = build_full_context_video_prompt(plan, plan["scenes"][1], part_index=3, total_parts=3)
    assert "The King laughs warmly" in end_prompt
    assert "Shared smile in warm amber light" in end_prompt
    assert len(end_prompt.split()) <= 360
    assert "deformed" in plan["scenes"][1]["negative_prompt"] or "deformed" in video_studio_neg()


def video_studio_neg() -> str:
    from app.core.prompts import merge_negative_prompt

    return merge_negative_prompt("")


def test_generate_60s_video_uses_5s_clips_and_consistent_seed(tmp_path: Path, monkeypatch) -> None:
    from app.services import video_generator

    calls: list[dict[str, object]] = []

    class FakeClient:
        space_id = "fake/space"

        def max_clip_duration(self, default_max: float = 5.0) -> float:
            return 5.0

        def generate_clip(self, **kwargs):
            calls.append(kwargs)
            out = Path(kwargs["output_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"mp4")
            return out

    fake_img = tmp_path / "input.png"
    fake_img.write_bytes(b"png")
    monkeypatch.setattr(video_generator, "prepare_input_image", lambda src, dst: dst.write_bytes(b"png") or dst)
    monkeypatch.setattr(video_generator, "extract_last_frame", lambda mp4, png: png.write_bytes(b"png") or png)
    monkeypatch.setattr(video_generator, "stitch_videos", lambda paths, out, **kw: out.write_bytes(b"mp4") or out)

    plan = {
        "title": "Test",
        "visual_bible": {},
        "scenes": [
            {
                "scene_number": 1,
                "duration_seconds": 11.27,
                "character": "Tenali Ramakrishna",
                "first_half_prompt": "Part one action.",
                "second_half_prompt": "Part two action.",
            }
        ],
    }

    video_generator.generate_60s_video(plan, tmp_path / "run", video_client=FakeClient(), resume=False)
    assert len(calls) == 2
    assert all(c["duration_seconds"] == 5.0 for c in calls)
    assert calls[0]["seed"] is not None
    assert calls[1]["seed"] is not None
    assert calls[0]["seed"] != calls[1]["seed"]
