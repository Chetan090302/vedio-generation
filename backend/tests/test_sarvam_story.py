from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sarvam import generate_story, validate_story
from app.api import routes


def _story_with_scenes(scene_count: int) -> dict:
    return {
        "title": "A clever Tenali story",
        "scenes": [
            {
                "english_text": "A short story beat.",
                "telugu_text": "Telugu narration.",
                "visual_prompt": "A cinematic royal court.",
                "emotion": "normal",
            }
            for _ in range(scene_count)
        ]
    }


def test_story_validation_requires_six_scenes() -> None:
    validate_story(_story_with_scenes(6))

    with pytest.raises(ValueError, match="exactly 6 scenes"):
        validate_story(_story_with_scenes(5))


def test_generate_story_requests_six_scenes() -> None:
    client = MagicMock()
    story = _story_with_scenes(6)
    response = MagicMock()
    response.choices[0].message.content = json.dumps(story)
    client.chat.completions.create.return_value = response

    generated = generate_story(client=client)

    assert generated["title"] == story["title"]
    prompt = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "exactly 6 scenes" in prompt


def test_generate_endpoint_accepts_empty_story(monkeypatch, tmp_path) -> None:
    launched: dict[str, object] = {}
    monkeypatch.setattr(routes, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        routes,
        "_launch_video_job",
        lambda **kwargs: (launched.update(kwargs) or {"job_id": "test-job"}),
    )

    result = routes.api_generate(story_text="", run_id=None)

    assert result["job_id"] == "test-job"
    assert launched["resume"] is False
    assert (tmp_path / str(launched["run_id"])).is_dir()
