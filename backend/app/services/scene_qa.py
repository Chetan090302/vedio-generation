"""OpenAI Vision semantic QA gate for narrated scene clips.

Timing and A/V synchronization are owned deterministically by FFmpeg/sample math
in `sarvam_audio.py`. This module owns the separate semantic quality check:
sampling 3 evenly spaced keyframes per scene and verifying with OpenAI Vision
that the visuals match the Telugu/English narration and expected emotion.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence, cast

import imageio_ffmpeg
from openai import OpenAI
from PIL import Image

from app.core.config import get_openai_api_key
from app.services.sarvam_audio import measure_sync_metrics

QA_SYSTEM_PROMPT = """\
You are a senior film editor and visual QA supervisor for a stylized 3D animated
Telugu storytelling channel featuring Tenali Ramakrishna and Sri Krishnadevaraya.

You will receive evenly spaced timestamped keyframes (~2 frames per second across
the 10-second scene) from ONE generated scene clip along with that scene's narration
(Telugu + English translation), intended emotion, and planned visual summary.

Check strictly:
1. matches_narration (bool): Do the visual actions, characters, and props match what
   the narration describes?
2. emotion_match (bool): Does the lighting, posture, and facial expression match the
   expected emotion?
3. visual_quality_ok (bool): Are the frames free of severe distortion, broken limbs,
   blank/corrupted frames, or unwanted watermarks/text?
4. score (integer 1-10): Overall viewer engagement and story-match quality.
5. issues (list[str]): Concise list of specific problems (empty if good).
6. reason (str): One clear sentence explaining your verdict.
7. suggested_fix (str): Empty if passed; otherwise a brief prompt tweak to regenerate this scene.

Return ONLY valid JSON matching the requested schema.
"""


DEFAULT_KEYFRAME_COUNT = max(4, int(os.getenv("QA_KEYFRAME_COUNT", "10")))


def _frame_to_data_url(width: int, height: int, raw_rgb: bytes, max_side: int = 448) -> str:
    img = Image.frombytes("RGB", (width, height), raw_rgb)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=72)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_keyframes(
    video_path: str | Path,
    *,
    count: int | None = None,
    max_side: int = 448,
) -> list[str]:
    """Extract `count` evenly spaced RGB keyframes (~2 fps for a 10s clip) as JPEG data URLs."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video clip not found for QA: {src}")

    target_count = max(1, int(count if count is not None else os.getenv("QA_KEYFRAME_COUNT", str(DEFAULT_KEYFRAME_COUNT))))
    reader = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    frames: list[bytes] = []
    try:
        meta = next(reader)
        width, height = meta["size"]
        for frame_bytes in reader:
            frames.append(frame_bytes)
    finally:
        reader.close()

    if not frames:
        raise RuntimeError(f"Video contains no readable frames for QA: {src}")

    n = len(frames)
    if target_count <= 1 or n == 1:
        indices = [n // 2]
    elif target_count >= n:
        indices = list(range(n))
    else:
        indices = sorted(
            {
                min(n - 1, max(0, int(round((0.02 + 0.96 * (i / (target_count - 1))) * (n - 1)))))
                for i in range(target_count)
            }
        )
    return [_frame_to_data_url(width, height, frames[idx], max_side=max_side) for idx in indices]


def evaluate_scene_alignment(
    video_path: str | Path,
    *,
    scene_number: int,
    telugu_text: str,
    english_text: str,
    emotion: str = "normal",
    visual_summary: str = "",
    client: OpenAI | None = None,
    model: str | None = None,
    keyframe_extractor: Callable[[str | Path], list[str]] = extract_keyframes,
) -> dict[str, Any]:
    """Check whether a scene clip's keyframes semantically match its narration beat."""
    keyframes = keyframe_extractor(video_path)
    openai_client = client or OpenAI(api_key=get_openai_api_key())
    selected_model = model or os.getenv("OPENAI_QA_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Scene {scene_number}\n"
                f"Expected emotion: {emotion}\n"
                f"Narration (Telugu): {telugu_text}\n"
                f"Narration (English): {english_text}\n"
                f"Planned visual summary: {visual_summary}\n\n"
                "Return JSON with keys: matches_narration, emotion_match, "
                "visual_quality_ok, score, issues, reason, suggested_fix."
            ),
        }
    ]
    total_k = max(1, len(keyframes))
    for idx, data_url in enumerate(keyframes):
        t_sec = 0.2 + (9.6 * (idx / max(1, total_k - 1))) if total_k > 1 else 5.0
        user_content.append({"type": "text", "text": f"Frame {idx + 1}/{total_k} (t={t_sec:.2f}s):"})
        user_content.append({"type": "image_url", "image_url": {"url": data_url}})

    messages: Any = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    response = openai_client.chat.completions.create(
        model=selected_model,
        response_format={"type": "json_object"},
        messages=cast(Any, messages),
        temperature=0.2,
        max_completion_tokens=400,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)

    score = max(1, min(10, int(parsed.get("score") or 5)))
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
    return {
        "scene_number": int(scene_number),
        "matches_narration": bool(parsed.get("matches_narration", True)),
        "emotion_match": bool(parsed.get("emotion_match", True)),
        "visual_quality_ok": bool(parsed.get("visual_quality_ok", True)),
        "score": score,
        "issues": issues,
        "reason": str(parsed.get("reason") or "").strip(),
        "suggested_fix": str(parsed.get("suggested_fix") or "").strip(),
    }


def run_semantic_qa(
    muxed_clip_paths: Sequence[Path],
    story_scenes: Sequence[dict[str, Any]],
    planned_scenes: Sequence[dict[str, Any]],
    expected_durations: Sequence[float],
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    keyframe_extractor: Callable[[str | Path], list[str]] = extract_keyframes,
    sync_measurer: Callable[[Path, float], dict[str, Any]] = measure_sync_metrics,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run deterministic sync metrics + OpenAI keyframe semantic QA across all scenes."""
    openai_client = client or OpenAI(api_key=get_openai_api_key())
    results: list[dict[str, Any]] = []
    flagged: list[int] = []
    max_drift = 0.0

    for idx, (clip_path, st_scene, pl_scene, exp_dur) in enumerate(
        zip(muxed_clip_paths, story_scenes, planned_scenes, expected_durations),
        start=1,
    ):
        sync = sync_measurer(clip_path, float(exp_dur))
        max_drift = max(max_drift, abs(float(sync.get("drift_ms") or 0.0)))
        qa = evaluate_scene_alignment(
            clip_path,
            scene_number=idx,
            telugu_text=str(st_scene.get("telugu_text") or ""),
            english_text=str(st_scene.get("english_text") or ""),
            emotion=str(st_scene.get("emotion") or "normal"),
            visual_summary=str(pl_scene.get("summary") or ""),
            client=openai_client,
            model=model,
            keyframe_extractor=keyframe_extractor,
        )
        passed = (
            bool(sync.get("in_sync", True))
            and qa["matches_narration"]
            and qa["visual_quality_ok"]
            and qa["score"] >= 6
        )
        entry = {
            **qa,
            "sync": sync,
            "passed": passed,
        }
        results.append(entry)
        if not passed:
            flagged.append(idx)
        if on_status:
            verdict = "PASS" if passed else "WARN"
            on_status(
                f"QA Scene {idx}: {verdict} (score {qa['score']}/10, "
                f"drift {sync['drift_ms']} ms)"
                + (f" — {qa['reason']}" if qa["reason"] else "")
            )

    avg_score = round(sum(r["score"] for r in results) / max(1, len(results)), 1)
    return {
        "overall_passed": len(flagged) == 0,
        "average_score": avg_score,
        "max_drift_ms": round(max_drift, 1),
        "flagged_scenes": flagged,
        "scenes": results,
    }


DIRECTOR_SYSTEM_PROMPT = """\
You are a veteran Telugu film narrator and voice director.
You receive evenly spaced timestamped keyframes (~2 frames per second across the
10-second scene) from ONE ALREADY-GENERATED 10-second 3D animated video scene along
with the draft Telugu narration and English context.

Your job is to craft the FINAL, viewer-engaging Telugu voiceover line and exact vocal
modulation so the narration matches EXACTLY what is visually happening in the frames
(zero mismatch between picture and words).

Strict rules:
1. Keep "telugu_text" strictly between 15 and 20 natural Telugu words so it plays smoothly
   in ~10 seconds with natural breathing room.
2. Match the actual visual beats seen in the start -> middle -> end keyframes (characters,
   expressions, props, action, lighting).
3. Choose exactly one lowercase "emotion" from: normal, angry, happy, sad, fearful.
4. Provide a concise ElevenLabs v3 "delivery_tag" matching the real mood of the frames
   (e.g. "[warmly, amazed]", "[tense, hushed]", "[stern, commanding]", "[playfully, amused]",
   "[softly, sorrowful]", or "" for calm narration).
5. Return ONLY valid JSON with keys: telugu_text, emotion, delivery_tag, visual_notes.
"""

_VALID_EMOTIONS = {"normal", "angry", "happy", "sad", "fearful"}


def direct_narration_from_frames(
    video_scenes: Sequence[dict[str, Any]],
    story: dict[str, Any],
    planned_scenes: Sequence[dict[str, Any]],
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    keyframe_extractor: Callable[[str | Path], list[str]] = extract_keyframes,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Analyze generated video frames and tailor each scene's Telugu line + modulation."""
    openai_client = client or OpenAI(api_key=get_openai_api_key())
    selected_model = model or os.getenv("OPENAI_QA_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    orig_scenes = list(story.get("scenes") or [])
    directed_scenes: list[dict[str, Any]] = []

    for idx, (vid_scene, st_scene, pl_scene) in enumerate(
        zip(video_scenes, orig_scenes, planned_scenes),
        start=1,
    ):
        draft_te = str(st_scene.get("telugu_text") or "").strip()
        draft_en = str(st_scene.get("english_text") or "").strip()
        draft_emo = str(st_scene.get("emotion") or "normal").strip().lower()
        if draft_emo not in _VALID_EMOTIONS:
            draft_emo = "normal"

        try:
            keyframes = keyframe_extractor(vid_scene["clip_path"])
            user_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Scene {idx} (10.0 seconds)\n"
                        f"Story title: {story.get('english_title') or story.get('title') or ''}\n"
                        f"Draft Telugu: {draft_te}\n"
                        f"Draft English: {draft_en}\n"
                        f"Draft emotion: {draft_emo}\n"
                        f"Planned visual summary: {pl_scene.get('summary') or ''}\n\n"
                        "Inspect the 10 timestamped frames (~1 fps) below and return JSON with keys: "
                        "telugu_text, emotion, delivery_tag, visual_notes."
                    ),
                }
            ]
            total_k = max(1, len(keyframes))
            for k_idx, url in enumerate(keyframes):
                t_sec = 0.2 + (9.6 * (k_idx / max(1, total_k - 1))) if total_k > 1 else 5.0
                user_content.append({"type": "text", "text": f"Frame {k_idx + 1}/{total_k} (t={t_sec:.2f}s):"})
                user_content.append({"type": "image_url", "image_url": {"url": url}})

            messages: Any = [
                {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            response = openai_client.chat.completions.create(
                model=selected_model,
                response_format={"type": "json_object"},
                messages=cast(Any, messages),
                temperature=0.35,
                max_completion_tokens=300,
            )
            parsed = json.loads(response.choices[0].message.content or "{}")
            refined_te = str(parsed.get("telugu_text") or "").strip() or draft_te
            refined_emo = str(parsed.get("emotion") or draft_emo).strip().lower()
            if refined_emo not in _VALID_EMOTIONS:
                refined_emo = draft_emo
            delivery_tag = str(parsed.get("delivery_tag") or "").strip()
            visual_notes = str(parsed.get("visual_notes") or "").strip()
        except Exception as exc:
            refined_te = draft_te
            refined_emo = draft_emo
            delivery_tag = ""
            visual_notes = f"Fallback to draft line ({exc})"

        directed = {
            **st_scene,
            "telugu_text": refined_te,
            "emotion": refined_emo,
            "delivery_tag": delivery_tag,
            "visual_notes": visual_notes,
        }
        directed_scenes.append(directed)
        if on_status:
            tag_label = delivery_tag or refined_emo
            on_status(f"Directed Scene {idx} audio from frames ({refined_emo}, {tag_label}).")

    return {**story, "scenes": directed_scenes}


DIRECTOR_AND_QA_SYSTEM_PROMPT = """\
You are a veteran Telugu film narrator, voice director, and visual QA supervisor for a
stylized 3D animated storytelling channel featuring Tenali Ramakrishna and Sri Krishnadevaraya.

You receive evenly spaced timestamped keyframes from ONE ALREADY-GENERATED 10-second
3D animated video scene along with the draft Telugu narration, English context, and
planned visual summary.

In this SINGLE pass, do BOTH:
A) Direct the FINAL viewer-engaging Telugu narration so it matches EXACTLY what happens
   in the keyframes (start -> middle -> end).
B) Evaluate the visual quality and narration match for QA reporting.

Strict rules:
1. "telugu_text": strictly 15 to 20 natural Telugu words matching the actual frames (~10s).
2. "emotion": exactly one lowercase value from: normal, angry, happy, sad, fearful.
3. "delivery_tag": concise ElevenLabs v3 emotion tag matching the real mood
   (e.g. "[warmly, amazed]", "[tense, hushed]", "[stern, commanding]", "[playfully, amused]",
   "[softly, sorrowful]", or "" for calm narration).
4. "visual_notes": one brief sentence noting key actions/expressions observed in the frames.
5. "matches_narration": bool — whether the visual actions/characters/props match the narration.
6. "emotion_match": bool — whether lighting, posture, and expressions match the emotion.
7. "visual_quality_ok": bool — strictly FALSE if there is hallucination, wrong/swapped/drifting
   faces, costume changes, invented extra characters/props, severe distortion, broken limbs,
   extra fingers, blank frames, or watermarks.
8. "score": integer 1-10 overall viewer engagement and visual-story match.
9. "issues": list of concise strings (empty if good).
10. "reason": one clear sentence explaining the QA verdict.
11. "suggested_fix": empty if passed; otherwise a brief prompt tweak to regenerate this scene.

Return ONLY valid JSON with keys:
telugu_text, emotion, delivery_tag, visual_notes,
matches_narration, emotion_match, visual_quality_ok, score, issues, reason, suggested_fix.
"""


def direct_and_evaluate_scene_from_frames(
    clip_path: str | Path,
    *,
    scene_number: int,
    story_title: str,
    story_scene: dict[str, Any],
    planned_scene: dict[str, Any],
    client: OpenAI | None = None,
    model: str | None = None,
    keyframe_extractor: Callable[[str | Path], list[str]] = extract_keyframes,
) -> dict[str, Any]:
    """Single OpenAI Vision call returning BOTH narration direction AND QA verdict for one clip."""
    draft_te = str(story_scene.get("telugu_text") or "").strip()
    draft_en = str(story_scene.get("english_text") or "").strip()
    draft_emo = str(story_scene.get("emotion") or "normal").strip().lower()
    if draft_emo not in _VALID_EMOTIONS:
        draft_emo = "normal"

    try:
        openai_client = client or OpenAI(api_key=get_openai_api_key())
        selected_model = model or os.getenv("OPENAI_QA_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        keyframes = keyframe_extractor(clip_path)

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Scene {scene_number} (10.0 seconds)\n"
                    f"Story title: {story_title}\n"
                    f"Draft Telugu: {draft_te}\n"
                    f"Draft English: {draft_en}\n"
                    f"Draft emotion: {draft_emo}\n"
                    f"Planned visual summary: {planned_scene.get('summary') or ''}\n\n"
                    f"Inspect the {len(keyframes)} timestamped frames below and return the single JSON object "
                    "containing BOTH narration direction and QA fields."
                ),
            }
        ]
        total_k = max(1, len(keyframes))
        for k_idx, url in enumerate(keyframes):
            t_sec = 0.2 + (9.6 * (k_idx / max(1, total_k - 1))) if total_k > 1 else 5.0
            user_content.append({"type": "text", "text": f"Frame {k_idx + 1}/{total_k} (t={t_sec:.2f}s):"})
            user_content.append({"type": "image_url", "image_url": {"url": url}})

        messages: Any = [
            {"role": "system", "content": DIRECTOR_AND_QA_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        response = openai_client.chat.completions.create(
            model=selected_model,
            response_format={"type": "json_object"},
            messages=cast(Any, messages),
            temperature=0.3,
            max_completion_tokens=450,
        )
        parsed = json.loads(response.choices[0].message.content or "{}")
        refined_te = str(parsed.get("telugu_text") or "").strip() or draft_te
        refined_emo = str(parsed.get("emotion") or draft_emo).strip().lower()
        if refined_emo not in _VALID_EMOTIONS:
            refined_emo = draft_emo
        delivery_tag = str(parsed.get("delivery_tag") or "").strip()
        visual_notes = str(parsed.get("visual_notes") or "").strip()
        score = max(1, min(10, int(parsed.get("score") or 5)))
        issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
        qa = {
            "scene_number": int(scene_number),
            "matches_narration": bool(parsed.get("matches_narration", True)),
            "emotion_match": bool(parsed.get("emotion_match", True)),
            "visual_quality_ok": bool(parsed.get("visual_quality_ok", True)),
            "score": score,
            "issues": issues,
            "reason": str(parsed.get("reason") or "").strip(),
            "suggested_fix": str(parsed.get("suggested_fix") or "").strip(),
        }
    except Exception as exc:
        refined_te = draft_te
        refined_emo = draft_emo
        delivery_tag = ""
        visual_notes = f"Fallback to draft line ({exc})"
        qa = {
            "scene_number": int(scene_number),
            "matches_narration": True,
            "emotion_match": True,
            "visual_quality_ok": True,
            "score": 5,
            "issues": [f"Frame analysis fallback: {exc}"],
            "reason": f"Fallback to draft line ({exc})",
            "suggested_fix": "",
        }

    return {
        "scene_number": int(scene_number),
        "direction": {
            **story_scene,
            "telugu_text": refined_te,
            "emotion": refined_emo,
            "delivery_tag": delivery_tag,
            "visual_notes": visual_notes,
        },
        "qa": qa,
    }
