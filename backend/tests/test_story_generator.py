from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.story_generator import _validate_story, generate_story


def _response(content: str) -> MagicMock:
    return MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )


def test_generates_telugu_before_translating_to_english() -> None:
    telugu_story = {
        "title": "వింత గంట",
        "category": "Tenali Raman and Vijayanagara",
        "characters": [
            {"name": "Tenali Ramakrishna", "description": "Court poet"}
        ],
        "scenes": [
            {
                "scene_number": index,
                "speaker": "Narrator",
                "emotion": "normal",
                "telugu_text": "తెనాలి సమస్యను పరిశీలించాడు.",
                "visual_prompt": "Tenali investigates a strange problem.",
            }
            for index in range(1, 7)
        ],
    }
    english_translation = {
        "english_title": "The Strange Bell",
        "scenes": [
            {
                "scene_number": index,
                "english_text": "Tenali examined the strange problem.",
            }
            for index in range(1, 7)
        ],
    }
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _response(json.dumps(telugu_story, ensure_ascii=False)),
        _response(json.dumps(english_translation)),
    ]

    story = generate_story(client=client)

    assert client.chat.completions.create.call_count == 2
    first_prompt = client.chat.completions.create.call_args_list[0].kwargs[
        "messages"
    ][1]["content"]
    second_prompt = client.chat.completions.create.call_args_list[1].kwargs[
        "messages"
    ][1]["content"]
    assert "Do not write English" in first_prompt
    assert "Telugu source:" in second_prompt
    assert story["scenes"][0]["telugu_text"] == "తెనాలి సమస్యను పరిశీలించాడు."
    assert story["scenes"][0]["english_text"] == (
        "Tenali examined the strange problem."
    )
    assert story["english_title"] == "The Strange Bell"


def test_warns_but_keeps_english_translation_over_recommended_limit(
    capsys,
) -> None:
    story = {
        "title": "వింత గంట",
        "english_title": "The Strange Bell",
        "category": "Tenali Raman and Vijayanagara",
        "characters": [{"name": "Tenali Ramakrishna"}],
        "scenes": [
            {
                "scene_number": index,
                "speaker": "Narrator",
                "emotion": "normal",
                "telugu_text": "తెనాలి పరిశీలించాడు.",
                "english_text": " ".join(["Tenali"] * 31),
                "visual_prompt": "Tenali investigates.",
            }
            for index in range(1, 7)
        ],
    }

    _validate_story(story, require_english=True)

    assert "Warning: English translation is 186 words" in capsys.readouterr().out
    assert len(story["scenes"][0]["english_text"].split()) == 31
