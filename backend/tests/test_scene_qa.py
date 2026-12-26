"""Unit tests for deterministic A/V sync metrics and OpenAI keyframe semantic QA."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services import sarvam_audio  # noqa: E402
from app.services.scene_qa import (  # noqa: E402
    direct_and_evaluate_scene_from_frames,
    evaluate_scene_alignment,
    run_semantic_qa,
)


def test_measure_sync_metrics_flags_drift(tmp_path: Path, monkeypatch) -> None:
    vid = tmp_path / "scene_01.mp4"
    vid.write_bytes(b"mp4")
    monkeypatch.setattr(sarvam_audio, "_video_duration", lambda _: 10.04)
    ok = sarvam_audio.measure_sync_metrics(vid, 10.0)
    assert ok["in_sync"] is True
    assert ok["drift_ms"] == 40.0

    monkeypatch.setattr(sarvam_audio, "_video_duration", lambda _: 10.45)
    bad = sarvam_audio.measure_sync_metrics(vid, 10.0)
    assert bad["in_sync"] is False
    assert bad["drift_ms"] == 450.0


def test_evaluate_scene_alignment_parses_verdict(tmp_path: Path) -> None:
    vid = tmp_path / "scene_01.mp4"
    vid.write_bytes(b"mp4")
    fake_client = MagicMock()
    resp = MagicMock()
    resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "matches_narration": True,
                        "emotion_match": True,
                        "visual_quality_ok": True,
                        "score": 9,
                        "issues": [],
                        "reason": "Visuals match the golden mango reveal cleanly.",
                        "suggested_fix": "",
                    }
                )
            )
        )
    ]
    fake_client.chat.completions.create.return_value = resp

    qa = evaluate_scene_alignment(
        vid,
        scene_number=1,
        telugu_text="రాజా బంగారు మామిడి చూపించాడు",
        english_text="The King showed a golden mango.",
        emotion="happy",
        visual_summary="King holding a glowing mango.",
        client=fake_client,
        keyframe_extractor=lambda _: ["data:image/jpeg;base64,a", "data:image/jpeg;base64,b"],
    )
    assert qa["matches_narration"] is True
    assert qa["score"] == 9
    assert qa["issues"] == []


def test_run_semantic_qa_flags_mismatch_and_drift(tmp_path: Path) -> None:
    clips = [tmp_path / f"scene_{i}.mp4" for i in (1, 2)]
    for c in clips:
        c.write_bytes(b"mp4")

    fake_client = MagicMock()
    r1 = MagicMock()
    r1.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "matches_narration": True,
                        "emotion_match": True,
                        "visual_quality_ok": True,
                        "score": 8,
                        "issues": [],
                        "reason": "Good match.",
                        "suggested_fix": "",
                    }
                )
            )
        )
    ]
    r2 = MagicMock()
    r2.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "matches_narration": False,
                        "emotion_match": False,
                        "visual_quality_ok": True,
                        "score": 4,
                        "issues": ["Wrong prop shown"],
                        "reason": "Scene shows a lantern instead of a mango.",
                        "suggested_fix": "Focus closely on the golden mango.",
                    }
                )
            )
        )
    ]
    fake_client.chat.completions.create.side_effect = [r1, r2]

    report = run_semantic_qa(
        clips,
        [{"telugu_text": "t1", "english_text": "e1"}, {"telugu_text": "t2", "english_text": "e2"}],
        [{"summary": "s1"}, {"summary": "s2"}],
        [10.0, 10.0],
        client=fake_client,
        keyframe_extractor=lambda _: ["data:image/jpeg;base64,a"],
        sync_measurer=lambda path, exp: {
            "actual_seconds": exp,
            "expected_seconds": exp,
            "drift_ms": 12.0,
            "in_sync": True,
        },
    )
    assert report["overall_passed"] is False
    assert report["flagged_scenes"] == [2]
    assert report["average_score"] == 6.0
    assert report["max_drift_ms"] == 12.0


def test_direct_and_evaluate_scene_from_frames_single_call(tmp_path: Path) -> None:
    vid = tmp_path / "scene_01.mp4"
    vid.write_bytes(b"mp4")
    fake_client = MagicMock()
    resp = MagicMock()
    resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "telugu_text": "రాజా నవ్వుతూ బంగారు మామిడిని చూపించాడు.",
                        "emotion": "happy",
                        "delivery_tag": "[warmly, amused]",
                        "visual_notes": "King smiling while holding a glowing mango.",
                        "matches_narration": True,
                        "emotion_match": True,
                        "visual_quality_ok": True,
                        "score": 9,
                        "issues": [],
                        "reason": "Frames clearly match the happy mango reveal.",
                        "suggested_fix": "",
                    }
                )
            )
        )
    ]
    fake_client.chat.completions.create.return_value = resp

    res = direct_and_evaluate_scene_from_frames(
        vid,
        scene_number=1,
        story_title="The Golden Mango",
        story_scene={"scene_number": 1, "telugu_text": "draft", "english_text": "King smiles.", "emotion": "normal"},
        planned_scene={"summary": "King holds a golden mango."},
        client=fake_client,
        keyframe_extractor=lambda _: ["data:image/jpeg;base64,a", "data:image/jpeg;base64,b"],
    )
    assert fake_client.chat.completions.create.call_count == 1
    assert res["direction"]["emotion"] == "happy"
    assert res["direction"]["delivery_tag"] == "[warmly, amused]"
    assert res["qa"]["score"] == 9
    assert res["qa"]["matches_narration"] is True
