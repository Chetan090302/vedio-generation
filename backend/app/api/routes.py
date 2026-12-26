"""REST API routes for Telugu-narrated Tenali video generation jobs."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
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
    get_openai_api_key,
    get_static_characters,
)
from app.services.story_generator import generate_story
from app.services.story_planner import plan_60s_story
from app.services.sarvam_audio import (
    concatenate_audio_clips,
    concatenate_narrated_clips,
    generate_scene_audio,
    get_tts_provider,
    measure_sync_metrics,
    mux_scene_audio,
    validate_final_video,
)
from app.services.scene_qa import direct_and_evaluate_scene_from_frames
from app.services.video_generator import generate_60s_video
from app.services.youtube_uploader import upload_video
from app.utils.gradio_helpers import ZeroGPUQuotaError, mask_hf_token
from app.utils.video_utils import smooth_video_fps, stitch_videos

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
    qa_report = _read_json_safe(run_dir / "qa_report.json")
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
            cum_file = run_dir / "clips" / f"cumulative_{num:02d}.mp4"
            if num >= 2 and not cum_file.is_file():
                prior_clips = [run_dir / "clips" / f"scene_{k:02d}.mp4" for k in range(1, num + 1)]
                if all(p.is_file() and p.stat().st_size > 0 for p in prior_clips):
                    try:
                        stitch_videos(prior_clips, cum_file, trim_boundary_frame=True)
                    except Exception:
                        pass
            scenes_info.append(
                {
                    "scene_number": num,
                    "character": sc.get("character") or "",
                    "duration_seconds": sc.get("duration_seconds") or SCENE_DURATION_SECONDS,
                    "scene_summary": _build_scene_display_summary(sc),
                    "clip_url": _run_url(run_id, clip_file) if clip_file.is_file() else None,
                    "cumulative_url": (
                        _run_url(run_id, cum_file) if num >= 2 and cum_file.is_file() else None
                    ),
                    "last_frame_url": _run_url(run_id, frame_file) if frame_file.is_file() else None,
                }
            )

    audio_clips_info: list[dict[str, Any]] = []
    combined_audio_url: str | None = None
    audio_dir = run_dir / "audio"
    story_data = _read_json_safe(run_dir / "story.json")
    story_scenes = (story_data or {}).get("scenes") or []
    wav_paths: list[Path] = []
    if audio_dir.is_dir():
        for idx in range(1, SCENE_COUNT + 1):
            fitted = audio_dir / f"telugu_scene_{idx:02d}_fitted.wav"
            raw_wav = audio_dir / f"telugu_scene_{idx:02d}.wav"
            wav_file = fitted if fitted.is_file() else raw_wav
            if wav_file.is_file():
                wav_paths.append(wav_file)
                st_scene = story_scenes[idx - 1] if idx - 1 < len(story_scenes) else {}
                audio_clips_info.append(
                    {
                        "scene_number": idx,
                        "emotion": st_scene.get("emotion") or "normal",
                        "telugu_text": st_scene.get("telugu_text") or "",
                        "audio_url": _run_url(run_id, wav_file),
                    }
                )
        combined_mp3 = audio_dir / "combined_audio.mp3"
        if not combined_mp3.is_file() and len(wav_paths) == SCENE_COUNT:
            try:
                concatenate_audio_clips(wav_paths, combined_mp3, audio_dir / "audio_concat.txt")
            except Exception:
                pass
        if combined_mp3.is_file():
            combined_audio_url = _run_url(run_id, combined_mp3)

    return {
        "run_id": run_id,
        "title": (plan or {}).get("telugu_title") or (plan or {}).get("title") or run_id,
        "final_video_url": _run_url(run_id, final_video) if final_video.is_file() else None,
        "silent_video_url": _run_url(run_id, silent_video) if silent_video.is_file() else None,
        "combined_audio_url": combined_audio_url,
        "character_urls": _static_char_url_map(),
        "plan": plan,
        "qa_report": qa_report,
        "audio_clips": audio_clips_info,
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
    audio_only: bool = False,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    initial_job: dict[str, Any] = {
        "job_id": job_id,
        "run_id": run_id,
        "status": "queued",
        "stage": "queued",
        "message": (
            "Queued audio-only TTS test..."
            if audio_only
            else "Queued 3D video job..."
            if video_only
            else "Queued Telugu narrated video job..."
        ),
        "video_only": video_only,
        "audio_only": audio_only,
        "progress_percent": 0,
        "completed_scenes": 0,
        "total_scenes": SCENE_COUNT,
        "logs": ["Job created."],
        "final_video_url": None,
        "silent_video_url": None,
        "combined_audio_url": None,
        "audio_clips": [],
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
            if audio_only:
                active_tts = get_tts_provider()
                _update_job(
                    job_id,
                    status="running",
                    stage="story",
                    message=f"Writing 6-scene Telugu story for {active_tts} audio test...",
                    progress_percent=15,
                    append_log=f"Audio-Only mode started (TTS_PROVIDER={active_tts}).",
                )
                story = generate_story(initial_idea=initial_story)
                _write_json_atomic(run_dir / "story.json", story)

                _update_job(
                    job_id,
                    status="running",
                    stage="narration",
                    message=f"Generating 6 Telugu audio clips with {active_tts}...",
                    progress_percent=45,
                    append_log=f"Generating Telugu narration with {active_tts} (no video / no upload).",
                )
                audio_dir = run_dir / "audio"
                audio_paths, audio_durations = generate_scene_audio(
                    story,
                    audio_dir,
                    reuse_existing=resume,
                )
                concatenate_audio_clips(
                    audio_paths,
                    audio_dir / "combined_audio.mp3",
                    audio_dir / "audio_concat.txt",
                )
                light_plan = {
                    "title": story.get("english_title") or run_id,
                    "telugu_title": story.get("title") or run_id,
                    "english_title": story.get("english_title") or run_id,
                    "audio_only": True,
                    "tts_provider": active_tts,
                    "total_duration_seconds": round(sum(audio_durations), 2),
                    "scenes": [
                        {
                            "scene_number": i,
                            "duration_seconds": round(float(dur), 2),
                            "summary": str(sc.get("telugu_text") or "").strip(),
                            "emotion": sc.get("emotion") or "normal",
                        }
                        for i, (sc, dur) in enumerate(
                            zip(story.get("scenes") or [], audio_durations),
                            start=1,
                        )
                    ],
                }
                _write_json_atomic(plan_path, light_plan)
                final = _inspect_run_summary(run_dir)
                _update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    message=f"Audio ready with {active_tts} ({sum(audio_durations):.1f}s total).",
                    progress_percent=100,
                    completed_scenes=SCENE_COUNT,
                    total_scenes=SCENE_COUNT,
                    plan=final.get("plan"),
                    audio_clips=final.get("audio_clips"),
                    combined_audio_url=final.get("combined_audio_url"),
                    append_log=f"Generated & combined {len(final.get('audio_clips') or [])} audio clips using {active_tts}.",
                )
                return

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
                    append_log="Generated smooth 16fps 3D animated video (5s clips, no audio/upload).",
                )
                return

            if story is None:
                raise RuntimeError("Story data is missing for narrated video generation.")

            # Video-first pipeline with overlapped single-pass background frame analysis:
            # As soon as each 10s scene clip finishes, launch ONE OpenAI Vision call in a
            # background thread to produce BOTH narration direction AND QA verdict.
            for planned_scene in planned_scenes:
                planned_scene["duration_seconds"] = SCENE_DURATION_SECONDS
            scene_plan["total_duration_seconds"] = float(SCENE_COUNT * SCENE_DURATION_SECONDS)
            _write_json_atomic(plan_path, scene_plan)

            orig_story_scenes = list(story.get("scenes") or [])
            story_title = str(story.get("english_title") or story.get("title") or "")
            cached_dir_data = _read_json_safe(run_dir / "narration_direction.json") if video_resume else None
            cached_qa_data = _read_json_safe(run_dir / "qa_report.json") if video_resume else None
            cached_dir_by_scene: dict[int, dict[str, Any]] = {}
            cached_qa_by_scene: dict[int, dict[str, Any]] = {}
            if cached_dir_data and cached_dir_data.get("scenes"):
                for i, sc in enumerate(cached_dir_data["scenes"], start=1):
                    cached_dir_by_scene[i] = sc
            if cached_qa_data and cached_qa_data.get("scenes"):
                for qa_sc in cached_qa_data["scenes"]:
                    snum = int(qa_sc.get("scene_number") or 0)
                    if snum:
                        cached_qa_by_scene[snum] = qa_sc

            shared_openai_client: Any = None
            analysis_futures: dict[int, Future[dict[str, Any]]] = {}
            analysis_results: dict[int, dict[str, Any]] = {}

            _update_job(
                job_id,
                status="running",
                stage="generating",
                message="Step 1/3: Generating 6 continuous 10s scenes (background frame analysis runs per clip)...",
                progress_percent=20,
                append_log="Generating 6 × 10s scenes; single-pass OpenAI Vision analysis starts in background after each clip.",
            )

            with ThreadPoolExecutor(max_workers=3) as analysis_pool:
                def _on_scene_complete(rec: dict[str, Any]) -> None:
                    nonlocal shared_openai_client
                    snum = int(rec["scene_number"])
                    if snum in cached_dir_by_scene and snum in cached_qa_by_scene:
                        analysis_results[snum] = {
                            "scene_number": snum,
                            "direction": cached_dir_by_scene[snum],
                            "qa": cached_qa_by_scene[snum],
                        }
                        _update_job(
                            job_id,
                            append_log=f"Scene {snum} frame analysis reused from cache.",
                        )
                        return
                    if snum < 1 or snum > len(orig_story_scenes) or snum > len(planned_scenes):
                        return
                    if shared_openai_client is None:
                        from openai import OpenAI

                        shared_openai_client = OpenAI(api_key=get_openai_api_key())
                    st_scene = orig_story_scenes[snum - 1]
                    pl_scene = planned_scenes[snum - 1]
                    _update_job(
                        job_id,
                        append_log=f"Background frame analysis started for Scene {snum}...",
                    )
                    analysis_futures[snum] = analysis_pool.submit(
                        direct_and_evaluate_scene_from_frames,
                        rec["clip_path"],
                        scene_number=snum,
                        story_title=story_title,
                        story_scene=st_scene,
                        planned_scene=pl_scene,
                        client=shared_openai_client,
                    )

                video_result = generate_60s_video(
                    scene_plan,
                    run_dir,
                    resume=video_resume,
                    progress_callback=_on_progress,
                    on_scene_complete=_on_scene_complete,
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

                pending_count = sum(1 for fut in analysis_futures.values() if not fut.done())
                if pending_count:
                    _update_job(
                        job_id,
                        status="running",
                        stage="directing_audio",
                        message=f"Finishing background frame analysis ({pending_count} clip{'s' if pending_count > 1 else ''} left)...",
                        progress_percent=88,
                        append_log=f"Waiting for {pending_count} remaining background frame analysis job(s).",
                    )
                for snum, fut in sorted(analysis_futures.items()):
                    res = fut.result()
                    analysis_results[snum] = res
                    d = res["direction"]
                    q = res["qa"]
                    tag_label = d.get("delivery_tag") or d.get("emotion") or "normal"
                    _update_job(
                        job_id,
                        append_log=f"Scene {snum} frame analysis ready ({d.get('emotion')}, {tag_label}, score {q.get('score')}/10).",
                    )

            directed_scenes: list[dict[str, Any]] = []
            qa_by_scene: dict[int, dict[str, Any]] = {}
            for snum in range(1, SCENE_COUNT + 1):
                entry = analysis_results.get(snum)
                if entry:
                    directed_scenes.append(entry["direction"])
                    qa_by_scene[snum] = entry["qa"]
                else:
                    directed_scenes.append(orig_story_scenes[snum - 1])
                    qa_by_scene[snum] = {
                        "scene_number": snum,
                        "matches_narration": True,
                        "emotion_match": True,
                        "visual_quality_ok": True,
                        "score": 5,
                        "issues": ["Missing background analysis result"],
                        "reason": "Fallback to draft line.",
                        "suggested_fix": "",
                    }

            directed_story = {**story, "scenes": directed_scenes}
            _write_json_atomic(run_dir / "narration_direction.json", directed_story)
            story = directed_story

            active_tts = get_tts_provider()
            _update_job(
                job_id,
                status="running",
                stage="narration",
                message=f"Step 2/3: All frame analyses ready — generating 10s narration with {active_tts}...",
                progress_percent=90,
                append_log=f"All {SCENE_COUNT} background analyses ready (single-pass, 6 Vision calls total) — starting {active_tts} immediately.",
            )
            audio_dir = run_dir / "audio"
            telugu_audio_paths, audio_durations = generate_scene_audio(
                story,
                audio_dir,
                reuse_existing=resume,
            )
            concatenate_audio_clips(
                telugu_audio_paths,
                audio_dir / "combined_audio.mp3",
                audio_dir / "audio_concat.txt",
            )
            for planned_scene, duration in zip(planned_scenes, audio_durations):
                planned_scene["duration_seconds"] = duration
            scene_plan["total_duration_seconds"] = sum(audio_durations)
            _write_json_atomic(plan_path, scene_plan)

            _update_job(
                job_id,
                status="running",
                stage="muxing",
                message="Step 3/3: Attaching each Telugu voice clip to its matching video scene...",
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
            final_duration = validate_final_video(
                muxed_video,
                expected_duration=sum(audio_durations),
                max_drift_ms=500.0,
            )
            os.replace(muxed_video, final_video)

            # Reuse QA verdicts computed in the background — only run fast deterministic sync checks here.
            qa_report: dict[str, Any] | None = None
            try:
                qa_entries: list[dict[str, Any]] = []
                flagged: list[int] = []
                max_drift = 0.0
                for idx, (muxed_clip, exp_dur) in enumerate(
                    zip(clips_with_audio, audio_durations),
                    start=1,
                ):
                    sync = measure_sync_metrics(muxed_clip, float(exp_dur))
                    max_drift = max(max_drift, abs(float(sync.get("drift_ms") or 0.0)))
                    qa = qa_by_scene[idx]
                    passed = (
                        bool(sync.get("in_sync", True))
                        and bool(qa.get("matches_narration", True))
                        and bool(qa.get("visual_quality_ok", True))
                        and int(qa.get("score") or 0) >= 6
                    )
                    qa_entries.append({**qa, "sync": sync, "passed": passed})
                    if not passed:
                        flagged.append(idx)
                    verdict = "PASS" if passed else "WARN"
                    _update_job(
                        job_id,
                        append_log=(
                            f"QA Scene {idx}: {verdict} (score {qa['score']}/10, "
                            f"drift {sync['drift_ms']} ms)"
                            + (f" — {qa['reason']}" if qa.get("reason") else "")
                        ),
                    )
                avg_score = round(sum(r["score"] for r in qa_entries) / max(1, len(qa_entries)), 1)
                qa_report = {
                    "overall_passed": len(flagged) == 0,
                    "average_score": avg_score,
                    "max_drift_ms": round(max_drift, 1),
                    "flagged_scenes": flagged,
                    "scenes": qa_entries,
                }
                _write_json_atomic(run_dir / "qa_report.json", qa_report)
                _update_job(job_id, qa_report=qa_report)
            except Exception as qa_exc:
                _update_job(
                    job_id,
                    append_log=f"Deterministic QA report skipped (non-blocking): {qa_exc}",
                )

            video_files = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                final_video_url=video_files.get("final_video_url"),
                silent_video_url=video_files.get("silent_video_url"),
                qa_report=video_files.get("qa_report"),
            )

            active_tts = get_tts_provider()
            video_id: str | None = None
            youtube_url: str | None = None
            has_youtube_creds = (
                (Path(__file__).resolve().parents[3] / "client_secret.json").is_file()
                or (Path(__file__).resolve().parents[3] / "token.json").is_file()
            )
            if has_youtube_creds:
                _update_job(
                    job_id,
                    status="running",
                    stage="uploading",
                    message="Uploading the finished video to YouTube...",
                    progress_percent=98,
                    append_log=f"Uploading the narrated Telugu video ({active_tts}) privately to YouTube.",
                )
                video_id = upload_video(
                    video_path=final_video,
                    title=story["title"],
                    description=(
                        f"{story['english_title']} — an original Telugu "
                        f"Tenali Ramakrishna story narrated with {active_tts}."
                    ),
                    tags=["Telugu stories", "Tenali Ramakrishna", "moral stories", "shorts"],
                    privacy="private",
                )
                youtube_url = f"https://youtu.be/{video_id}"
            else:
                _update_job(
                    job_id,
                    append_log=(
                        "YouTube upload skipped (client_secret.json / token.json not found). "
                        "Narrated MP4 is saved and ready to play/download."
                    ),
                )

            final = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                message=f"Narrated video ready with {active_tts} ({final_duration:.1f}s).",
                progress_percent=100,
                completed_scenes=SCENE_COUNT,
                total_scenes=SCENE_COUNT,
                plan=final.get("plan"),
                scenes=final.get("scenes"),
                audio_clips=final.get("audio_clips"),
                combined_audio_url=final.get("combined_audio_url"),
                final_video_url=final.get("final_video_url"),
                silent_video_url=final.get("silent_video_url"),
                qa_report=final.get("qa_report"),
                youtube_video_id=video_id,
                youtube_url=youtube_url,
                append_log=(
                    f"Six narrated ({active_tts}) clips synced, QA-checked, and uploaded privately."
                    if youtube_url
                    else f"Six narrated ({active_tts}) clips synced and QA-checked (ready locally)."
                ),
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
    try:
        tts_provider = get_tts_provider()
    except ValueError:
        tts_provider = "invalid"
    return {
        "status": "ok",
        "model": DEFAULT_VIDEO_SPACE,
        "tts_provider": tts_provider,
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
    audio_only: bool = Form(False),
) -> dict[str, Any]:
    try:
        safe_id = _safe_run_id(run_id) if run_id else datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        run_dir = RUNS_DIR / safe_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return _launch_video_job(
            run_id=safe_id,
            resume=bool(run_id),
            initial_story=story_text,
            video_only=video_only and not audio_only,
            audio_only=audio_only,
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
