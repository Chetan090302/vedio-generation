"""Unit tests for Story Builder (pure video, dynamic multi-character, full-context prompts)."""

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


def test_dynamic_two_shot_and_full_context_prompt() -> None:
    fake_client = MagicMock()
    expand_resp = MagicMock()
    expand_resp.choices = [
        MagicMock(message=MagicMock(content="Rich detailed Vijayanagara visual story."))
    ]
    scenes_payload = {
        "title": "The Royal Mirror",
        "visual_bible": {
            "style": "35mm anamorphic golden period drama",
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
        include_vision=False,
    )
    assert len(plan["scenes"]) == 6
    assert plan["scenes"][0]["input_source"] == "tenali_ramakrishna.jpg"
    assert plan["scenes"][1]["framing"] == "two_shot"
    assert plan["scenes"][1]["input_source"].startswith(COMPOSITE_PREFIX)
    assert len(plan["scenes"][1]["characters_in_frame"]) == 2

    prompt = build_full_context_video_prompt(plan, plan["scenes"][1], part_index=1, total_parts=2)
    assert "The Royal Mirror" in prompt
    assert "35mm anamorphic golden period drama" in prompt
    assert "LEFT side of frame" in prompt
    assert "RIGHT side of frame" in prompt
    assert "Tenali presents the mirror to the King." in prompt
