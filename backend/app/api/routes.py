"""REST API routes for Telugu-narrated Tenali video generation jobs."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Form, HTTPException

from app.core.config import (
    DEFAULT_VIDEO_SPACE,
    INPUT_IMAGE_PATH,
    RUNS_DIR,
    SCENE_COUNT,
    SCENE_DURATION_SECONDS,
    TOTAL_VIDEO_SECONDS,
    get_hf_tokens,
    get_static_characters,
)
from app.services.story_generator import generate_story
from app.services.story_planner import plan_60s_story
from app.services.sarvam_audio import (
    concatenate_narrated_clips,
    generate_scene_audio,
    mux_scene_audio,
    validate_final_video,
)
from app.services.video_generator import generate_60s_video
from app.services.youtube_uploader import upload_video
from app.utils.gradio_helpers import ZeroGPUQuotaError, mask_hf_token
from app.utils.video_utils import smooth_video_fps

router = APIRouter()

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_IN_MEMORY_JOBS = 50
_MAX_JOB_LOGS = 150


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON, retrying transient Windows/OneDrive file locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * (2**attempt))
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _safe_run_id(run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("._")
    if not cleaned:
        raise ValueError("Invalid run_id.")
    return cleaned


def _run_url(run_id: str, path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    run_dir = (RUNS_DIR / run_id).resolve()
    try:
        rel = p.resolve().relative_to(run_dir)
        return f"/runs/{run_id}/{rel.as_posix()}"
    except ValueError:
        return None


def _static_char_url_map() -> dict[str, str]:
    return {c["image_file"]: c["image_url"] for c in get_static_characters()}


def _build_scene_display_summary(sc: dict[str, Any], *, max_words: int = 95) -> str:
    """Return a clean combined 50-100 word scene summary covering both halves of the 10s clip."""
    explicit = str(sc.get("summary") or "").strip()
    explicit_words = explicit.split()
    if len(explicit_words) >= 45:
        if len(explicit_words) <= max_words:
            return explicit
        return " ".join(explicit_words[:max_words]).rstrip(",;:") + "..."

    first = str(sc.get("first_half_prompt") or sc.get("motion_prompt") or "").strip()
    second = str(sc.get("second_half_prompt") or sc.get("continuation_prompt") or "").strip()
    combined = " ".join(p for p in (explicit, first, second) if p).strip()
    words = combined.split()
    if len(words) <= max_words:
        return combined
    return " ".join(words[:max_words]).rstrip(",;:") + "..."


def _inspect_run_summary(run_dir: Path) -> dict[str, Any]:
    run_id = run_dir.name
    plan = _read_json_safe(run_dir / "plan.json")
    job_status = _read_json_safe(run_dir / "job_status.json")
    final_video = run_dir / "final_video.mp4"
    silent_video = run_dir / "silent_video.mp4"

    scenes_info: list[dict[str, Any]] = []
    if plan and plan.get("scenes"):
        for sc in plan["scenes"]:
            num = int(sc.get("scene_number") or 0)
            narrated_clip = run_dir / "clips_with_audio" / f"scene_{num:02d}.mp4"
            clip_file = (
                narrated_clip
                if narrated_clip.is_file()
                else run_dir / "clips" / f"scene_{num:02d}.mp4"
            )
            frame_file = run_dir / "frames" / f"last_frame_{num:02d}.png"
            scenes_info.append(
                {
                    "scene_number": num,
                    "character": sc.get("character") or "",
                    "duration_seconds": sc.get("duration_seconds") or SCENE_DURATION_SECONDS,
                    "scene_summary": _build_scene_display_summary(sc),
                    "clip_url": _run_url(run_id, clip_file) if clip_file.is_file() else None,
                    "last_frame_url": _run_url(run_id, frame_file) if frame_file.is_file() else None,
                }
            )

    return {
        "run_id": run_id,
        "title": (plan or {}).get("telugu_title") or (plan or {}).get("title") or run_id,
        "final_video_url": _run_url(run_id, final_video) if final_video.is_file() else None,
        "silent_video_url": _run_url(run_id, silent_video) if silent_video.is_file() else None,
        "character_urls": _static_char_url_map(),
        "plan": plan,
        "scenes": scenes_info,
        "youtube_video_id": (job_status or {}).get("youtube_video_id"),
        "youtube_url": (job_status or {}).get("youtube_url"),
    }


def _update_job(job_id: str, **updates: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        log_msg = updates.pop("append_log", None)
        if log_msg:
            logs = job.setdefault("logs", [])
            logs.append(log_msg)
            if len(logs) > _MAX_JOB_LOGS:
                del logs[:-_MAX_JOB_LOGS]
        job.update(updates)
        run_dir = RUNS_DIR / job["run_id"]
        if run_dir.is_dir():
            _write_json_atomic(run_dir / "job_status.json", job)


def _launch_video_job(
    *,
    run_id: str,
    resume: bool = True,
    initial_story: str = "",
    video_only: bool = False,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    initial_job: dict[str, Any] = {
        "job_id": job_id,
        "run_id": run_id,
        "status": "queued",
        "stage": "queued",
        "message": "Queued 3D video job..." if video_only else "Queued Telugu narrated video job...",
        "video_only": video_only,
        "progress_percent": 0,
        "completed_scenes": 0,
        "total_scenes": SCENE_COUNT,
        "logs": ["Job created."],
        "final_video_url": None,
        "silent_video_url": None,
        "character_urls": _static_char_url_map(),
        "plan": None,
        "scenes": [],
        "error": None,
        "quota_exceeded": False,
        "youtube_video_id": None,
        "youtube_url": None,
    }
    with _JOBS_LOCK:
        if len(_JOBS) >= _MAX_IN_MEMORY_JOBS:
            oldest_key = next(iter(_JOBS))
            if _JOBS[oldest_key].get("status") in {"completed", "failed"}:
                _JOBS.pop(oldest_key, None)
        _JOBS[job_id] = initial_job

    def _worker() -> None:
        nonlocal video_only
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        plan_path = run_dir / "plan.json"
        video_resume = resume

        def _on_progress(evt: dict[str, Any]) -> None:
            total = int(evt.get("total_scenes") or SCENE_COUNT)
            done = int(evt.get("completed_scenes") or 0)
            stage = str(evt.get("stage") or "running")
            pct = 25
            if stage == "planning":
                pct = 10
            elif stage == "generating" and total > 0:
                pct = 25 + int((done / total) * 65)
            elif stage == "stitching":
                pct = 92
            summary = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="running",
                stage=stage,
                message=evt.get("message") or "",
                completed_scenes=done,
                total_scenes=total,
                progress_percent=pct,
                plan=summary.get("plan"),
                scenes=summary.get("scenes"),
                append_log=evt.get("message"),
            )

        try:
            if not INPUT_IMAGE_PATH.is_file():
                raise FileNotFoundError(
                    f"Required video seed image not found: {INPUT_IMAGE_PATH}. "
                    "Place input.png in the repository root."
                )
            tokens = get_hf_tokens()
            token_note = (
                f"HF tokens loaded: {len(tokens)} ({', '.join(mask_hf_token(t) for t in tokens)})"
                if tokens
                else "WARNING: 0 HF tokens in .env — running unauthenticated."
            )
            _update_job(
                job_id,
                status="running",
                stage="starting",
                message="Starting 3D animated video pipeline..." if video_only else "Starting Telugu narrated video pipeline...",
                progress_percent=5,
                append_log=f"Model: {DEFAULT_VIDEO_SPACE}. Mode: {'3D Video Only' if video_only else 'Narrated + YouTube'}. {token_note}",
            )

            characters = get_static_characters()
            if resume and plan_path.is_file():
                loaded = _read_json_safe(plan_path)
                if not loaded:
                    raise ValueError("Saved plan.json is corrupted; start a new video run.")
                scene_plan = loaded
                if scene_plan.get("video_only") is not None:
                    video_only = bool(scene_plan.get("video_only"))
                story = _read_json_safe(run_dir / "story.json")
                if not story and not video_only:
                    raise ValueError("Saved story.json is missing or corrupted; start a new video run.")
                if scene_plan.get("video_input_image") != INPUT_IMAGE_PATH.name:
                    video_resume = False
                    scene_plan["video_input_image"] = INPUT_IMAGE_PATH.name
                    _write_json_atomic(plan_path, scene_plan)
            else:
                _update_job(
                    job_id,
                    status="running",
                    stage="story",
                    message="Writing the story and visual scenes..." if video_only else "Writing the story in Telugu, then translating it into English...",
                    progress_percent=8,
                    append_log="Generating a six-scene story and visual direction.",
                )
                story = generate_story(initial_idea=initial_story)
                _write_json_atomic(run_dir / "story.json", story)
                generated_story = "\n\n".join(
                    (
                        f"Scene {scene['scene_number']}: "
                        f"{str(scene['english_text']).strip()}\n"
                        f"Visual direction: {str(scene['visual_prompt']).strip()}"
                    )
                    for scene in story["scenes"]
                )
                generated_story = (
                    f"Story title: {story['english_title']}\n\n"
                    f"{generated_story}"
                )
                scene_plan = plan_60s_story(
                    generated_story,
                    characters=characters,
                    on_status=lambda msg: _update_job(
                        job_id,
                        status="running",
                        stage="planning",
                        message=msg,
                        progress_percent=12,
                        append_log=msg,
                    ),
                )
                scene_plan["title"] = story["english_title"]
                scene_plan["telugu_title"] = story["title"]
                scene_plan["english_title"] = story["english_title"]
                scene_plan["video_input_image"] = INPUT_IMAGE_PATH.name
                scene_plan["video_only"] = video_only
                _write_json_atomic(plan_path, scene_plan)
                _update_job(
                    job_id,
                    status="running",
                    stage="planned",
                    message="Created six continuous 3D visual scenes.",
                    progress_percent=18,
                    plan=scene_plan,
                    append_log="Adapted the story into six continuous 3D animated scenes.",
                )

            planned_scenes = scene_plan.get("scenes") or []
            if len(planned_scenes) != SCENE_COUNT:
                raise ValueError(
                    f"Expected {SCENE_COUNT} planned video scenes."
                )

            if video_only:
                for planned_scene in planned_scenes:
                    planned_scene["duration_seconds"] = SCENE_DURATION_SECONDS
                scene_plan["total_duration_seconds"] = float(SCENE_COUNT * SCENE_DURATION_SECONDS)
                _write_json_atomic(plan_path, scene_plan)
                _update_job(
                    job_id,
                    status="running",
                    stage="generating",
                    message="Generating 6 continuous 3D scenes (5s clips, zero lip movement)...",
                    progress_percent=25,
                    append_log="Generating six continuous 3D animated scenes in 5-second clips.",
                )
                video_result = generate_60s_video(
                    scene_plan,
                    run_dir,
                    resume=video_resume,
                    progress_callback=_on_progress,
                )
                silent_video = run_dir / "silent_video.mp4"
                final_video = run_dir / "final_video.mp4"
                generated_silent_video = Path(video_result["final_video_path"])
                if not generated_silent_video.is_file():
                    raise FileNotFoundError(
                        f"Generated 3D video not found: {generated_silent_video}"
                    )
                smooth_video = run_dir / "smooth_3d_video.mp4"
                smooth_video_fps(generated_silent_video, smooth_video, target_fps=16.0)
                shutil.copy2(smooth_video, silent_video)
                os.replace(smooth_video, final_video)
                final = _inspect_run_summary(run_dir)
                _update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    message=f"3D animated video ready ({scene_plan['total_duration_seconds']:.0f}s, 16fps).",
                    progress_percent=100,
                    completed_scenes=SCENE_COUNT,
                    total_scenes=SCENE_COUNT,
                    plan=final.get("plan"),
                    scenes=final.get("scenes"),
                    final_video_url=final.get("final_video_url"),
                    silent_video_url=final.get("silent_video_url"),
                    append_log="Generated smooth 30fps 3D animated video (5s clips, no audio/upload).",
                )
                return

            _update_job(
                job_id,
                status="running",
                stage="narration",
                message="Generating a Telugu voice clip for each scene with Sarvam...",
                progress_percent=20,
                append_log="Generating or reusing the six Telugu scene voice clips.",
            )
            audio_dir = run_dir / "audio"
            telugu_audio_paths, audio_durations = generate_scene_audio(
                story,
                audio_dir,
                reuse_existing=resume,
            )
            for planned_scene, duration in zip(planned_scenes, audio_durations):
                planned_scene["duration_seconds"] = duration
            scene_plan["total_duration_seconds"] = sum(audio_durations)
            _write_json_atomic(plan_path, scene_plan)

            _update_job(
                job_id,
                status="running",
                stage="generating",
                message="Generating video clips timed to the Telugu narration...",
                progress_percent=25,
                append_log="Generating the six visual clips at their matching voice-clip durations.",
            )
            video_result = generate_60s_video(
                scene_plan,
                run_dir,
                resume=video_resume,
                progress_callback=_on_progress,
            )
            silent_video = run_dir / "silent_video.mp4"
            generated_silent_video = Path(video_result["final_video_path"])
            if not generated_silent_video.is_file():
                raise FileNotFoundError(
                    f"Generated silent video not found: {generated_silent_video}"
                )
            shutil.copy2(generated_silent_video, silent_video)
            video_scenes = sorted(
                video_result["scenes"],
                key=lambda scene: int(scene["scene_number"]),
            )
            if len(video_scenes) != SCENE_COUNT:
                raise RuntimeError(
                    f"Video generator returned {len(video_scenes)} clips; "
                    f"expected {SCENE_COUNT}."
                )

            _update_job(
                job_id,
                status="running",
                stage="muxing",
                message="Attaching each Telugu voice clip to its matching video scene...",
                progress_percent=95,
                append_log="Muxing scene-specific Telugu narration into the six generated clips.",
            )
            clips_with_audio_dir = run_dir / "clips_with_audio"
            clips_with_audio: list[Path] = []
            for index, (video_scene, audio_path, duration) in enumerate(
                zip(video_scenes, telugu_audio_paths, audio_durations),
                start=1,
            ):
                scene_number = int(video_scene["scene_number"])
                if scene_number != index:
                    raise RuntimeError(
                        f"Expected generated scene {index}, got {scene_number}."
                    )
                muxed_clip = clips_with_audio_dir / f"scene_{scene_number:02d}.mp4"
                mux_scene_audio(
                    Path(video_scene["clip_path"]),
                    audio_path,
                    duration,
                    muxed_clip,
                )
                clips_with_audio.append(muxed_clip)

            final_video = run_dir / "final_video.mp4"
            muxed_video = run_dir / "final_video_with_audio.mp4"
            concatenate_narrated_clips(
                clips_with_audio,
                muxed_video,
                run_dir / "narrated_clips.txt",
            )
            final_duration = validate_final_video(muxed_video)
            os.replace(muxed_video, final_video)
            video_files = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                final_video_url=video_files.get("final_video_url"),
                silent_video_url=video_files.get("silent_video_url"),
            )

            _update_job(
                job_id,
                status="running",
                stage="uploading",
                message="Uploading the finished video to YouTube...",
                progress_percent=98,
                append_log="Uploading the narrated Telugu video privately to YouTube.",
            )
            video_id = upload_video(
                video_path=final_video,
                title=story["title"],
                description=(
                    f"{story['english_title']} — an original Telugu "
                    "Tenali Ramakrishna story narrated with Sarvam."
                ),
                tags=["Telugu stories", "Tenali Ramakrishna", "moral stories", "shorts"],
                privacy="private",
            )
            youtube_url = f"https://youtu.be/{video_id}"
            final = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                message=f"Telugu narrated video ready ({final_duration:.1f}s).",
                progress_percent=100,
                completed_scenes=SCENE_COUNT,
                total_scenes=SCENE_COUNT,
                plan=final.get("plan"),
                scenes=final.get("scenes"),
                final_video_url=final.get("final_video_url"),
                silent_video_url=final.get("silent_video_url"),
                youtube_video_id=video_id,
                youtube_url=youtube_url,
                append_log="Six narrated clips were combined and uploaded privately.",
            )
        except ZeroGPUQuotaError as exc:
            partial = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="failed",
                stage="quota_exceeded",
                message="Hugging Face ZeroGPU quota reached. Finished scenes are saved — click Resume to finish.",
                error=str(exc),
                quota_exceeded=True,
                plan=partial.get("plan"),
                scenes=partial.get("scenes"),
                final_video_url=partial.get("final_video_url"),
                silent_video_url=partial.get("silent_video_url"),
                append_log=f"Quota reached: {exc}",
            )
        except Exception as exc:
            partial = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="failed",
                stage="failed",
                message=str(exc),
                error=str(exc),
                plan=partial.get("plan"),
                scenes=partial.get("scenes"),
                final_video_url=partial.get("final_video_url"),
                silent_video_url=partial.get("silent_video_url"),
                append_log=f"Error: {exc}",
            )

    threading.Thread(target=_worker, daemon=True).start()
    return initial_job


@router.get("/health")
@router.get("/api/health")
def health() -> dict[str, Any]:
    tokens = get_hf_tokens()
    return {
        "status": "ok",
        "model": DEFAULT_VIDEO_SPACE,
        "hf_token_count": len(tokens),
        "hf_tokens_masked": [mask_hf_token(t) for t in tokens],
        "characters": [c["name"] for c in get_static_characters()],
        "scene_count": SCENE_COUNT,
        "scene_duration_seconds": SCENE_DURATION_SECONDS,
        "total_video_seconds": TOTAL_VIDEO_SECONDS,
    }


@router.get("/api/characters")
def list_characters() -> dict[str, Any]:
    return {
        "characters": get_static_characters(),
        "model": DEFAULT_VIDEO_SPACE,
        "scene_count": SCENE_COUNT,
        "scene_duration_seconds": SCENE_DURATION_SECONDS,
        "total_video_seconds": TOTAL_VIDEO_SECONDS,
    }


@router.get("/api/runs")
def list_runs() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if RUNS_DIR.is_dir():
        for d in sorted((x for x in RUNS_DIR.iterdir() if x.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "plan.json").is_file() or (d / "final_video.mp4").is_file():
                runs.append(_inspect_run_summary(d))
    return {"runs": runs}


@router.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    safe_id = _safe_run_id(run_id)
    run_dir = RUNS_DIR / safe_id
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found.")
    return _inspect_run_summary(run_dir)


@router.post("/api/generate")
def api_generate(
    story_text: str = Form(""),
    run_id: str | None = Form(None),
    video_only: bool = Form(False),
) -> dict[str, Any]:
    try:
        safe_id = _safe_run_id(run_id) if run_id else datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        run_dir = RUNS_DIR / safe_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return _launch_video_job(
            run_id=safe_id,
            resume=bool(run_id),
            initial_story=story_text,
            video_only=video_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/runs/{run_id}/resume")
def api_resume(run_id: str) -> dict[str, Any]:
    try:
        safe_id = _safe_run_id(run_id)
        run_dir = RUNS_DIR / safe_id
        if not run_dir.is_dir() or not (run_dir / "plan.json").is_file():
            raise FileNotFoundError(f"Run '{safe_id}' is missing plan.json.")
        return _launch_video_job(run_id=safe_id, resume=True)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return dict(job)
