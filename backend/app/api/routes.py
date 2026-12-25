"""Clean REST API routes for the pure-video 60s Tenali & Sri Krishnadevaraya studio."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Form, HTTPException

from app.core.config import (
    DEFAULT_VIDEO_SPACE,
    RUNS_DIR,
    SCENE_COUNT,
    SCENE_DURATION_SECONDS,
    TOTAL_VIDEO_SECONDS,
    get_hf_tokens,
    get_static_characters,
)
from app.services.story_planner import plan_60s_story
from app.services.video_generator import generate_60s_video
from app.utils.gradio_helpers import ZeroGPUQuotaError, mask_hf_token

router = APIRouter()

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_IN_MEMORY_JOBS = 50
_MAX_JOB_LOGS = 200
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + replace so readers never see truncated files."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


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

    scenes_info: list[dict[str, Any]] = []
    if plan and plan.get("scenes"):
        for sc in plan["scenes"]:
            num = int(sc.get("scene_number") or 0)
            clip_file = run_dir / "clips" / f"scene_{num:02d}.mp4"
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
        "title": (plan or {}).get("title") or run_id,
        "final_video_url": _run_url(run_id, final_video) if final_video.is_file() else None,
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


def _launch_video_job(*, run_id: str, resume: bool = True) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    initial_job: dict[str, Any] = {
        "job_id": job_id,
        "run_id": run_id,
        "status": "queued",
        "stage": "queued",
        "message": "Queued 60s video job...",
        "progress_percent": 0,
        "completed_scenes": 0,
        "total_scenes": SCENE_COUNT,
        "logs": ["Job created."],
        "final_video_url": None,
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
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        plan_path = run_dir / "plan.json"

        def _on_progress(evt: dict[str, Any]) -> None:
            total = int(evt.get("total_scenes") or SCENE_COUNT)
            done = int(evt.get("completed_scenes") or 0)
            stage = str(evt.get("stage") or "running")
            pct = 15
            if stage == "planning":
                pct = 10
            elif stage == "generating" and total > 0:
                pct = 20 + int((done / total) * 70)
            elif stage == "stitching":
                pct = 93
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
                message="Starting 60-second video pipeline...",
                progress_percent=5,
                append_log=f"Model: {DEFAULT_VIDEO_SPACE}. {token_note}",
            )

            characters = get_static_characters()
            if resume and plan_path.is_file():
                loaded = _read_json_safe(plan_path)
                if not loaded:
                    raise ValueError("Saved plan.json is corrupted; start a new video run.")
                scene_plan = loaded
                story = _read_json_safe(run_dir / "story.json")
                if not story:
                    raise ValueError("Saved story.json is missing or corrupted; start a new video run.")
            else:
                if str(_REPO_ROOT) not in sys.path:
                    sys.path.insert(0, str(_REPO_ROOT))
                from sarvam import generate_story

                _update_job(
                    job_id,
                    status="running",
                    stage="story",
                    message="Generating a random story...",
                    progress_percent=8,
                    append_log="Generating a random six-scene story.",
                )
                story = generate_story()
                _write_json_atomic(run_dir / "story.json", story)
                generated_story = "\n".join(
                    str(scene["english_text"]).strip()
                    for scene in story["scenes"]
                )
                generated_story = f"{story['title']}\n\n{generated_story}"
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
                _write_json_atomic(plan_path, scene_plan)
                _update_job(
                    job_id,
                    status="running",
                    stage="planned",
                    message="Expanded story and created 6 × 10s scenes.",
                    progress_percent=20,
                    plan=scene_plan,
                    append_log="The generated story was adapted into 6 × 10s visual scenes.",
                )

            generate_60s_video(
                scene_plan,
                run_dir,
                characters=characters,
                resume=resume,
                progress_callback=_on_progress,
            )
            if str(_REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(_REPO_ROOT))
            _update_job(
                job_id,
                status="running",
                stage="narration",
                message="Generating Telugu narration with Sarvam...",
                progress_percent=94,
                append_log="Generating Telugu narration for each scene.",
            )
            from sarvam import (
                combine_telugu_audio,
                create_final_video,
                fit_audio_duration,
                generate_telugu_audio,
            )

            audio_dir = run_dir / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            telugu_audio_paths: list[Path] = []
            for index, scene in enumerate(story["scenes"], start=1):
                audio_path = audio_dir / f"telugu_scene_{index:02d}.wav"
                generate_telugu_audio(
                    text=scene["telugu_text"],
                    emotion=scene["emotion"],
                    output_path=audio_path,
                )
                telugu_audio_paths.append(audio_path)

            combined_audio = audio_dir / "telugu_complete.wav"
            combine_telugu_audio(telugu_audio_paths, combined_audio)
            final_audio = audio_dir / "telugu_final.wav"
            fit_audio_duration(combined_audio, final_audio)

            _update_job(
                job_id,
                status="running",
                stage="muxing",
                message="Combining Telugu narration with the generated video...",
                progress_percent=96,
                append_log="Combining Telugu narration with the 60-second video.",
            )
            final_video = run_dir / "final_video.mp4"
            muxed_video = run_dir / "final_video_with_audio.mp4"
            create_final_video(final_video, final_audio, muxed_video)
            os.replace(muxed_video, final_video)

            _update_job(
                job_id,
                status="running",
                stage="uploading",
                message="Uploading the finished video to YouTube...",
                progress_percent=98,
                append_log="Uploading the finished video to YouTube.",
            )
            from upload import upload_vedio

            video_id = upload_vedio(
                path=final_video,
                title=story["title"],
                description="An original Telugu Tenali Ramakrishna story, narrated with Sarvam.",
                tags=["Telugu stories", "Tenali Ramakrishna", "moral stories", "shorts"],
                category="22",
                privacy="private",
            )
            youtube_url = f"https://youtu.be/{video_id}"
            final = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                message="60-second video ready!",
                progress_percent=100,
                completed_scenes=SCENE_COUNT,
                total_scenes=SCENE_COUNT,
                plan=final.get("plan"),
                scenes=final.get("scenes"),
                final_video_url=final.get("final_video_url"),
                youtube_video_id=video_id,
                youtube_url=youtube_url,
                append_log="60-second video completed successfully.",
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
) -> dict[str, Any]:
    try:
        safe_id = _safe_run_id(run_id) if run_id else datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        run_dir = RUNS_DIR / safe_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return _launch_video_job(run_id=safe_id, resume=bool(run_id))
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
