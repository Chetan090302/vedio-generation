"""FastAPI server, background job runner, and CLI for lip-synced sequential videos."""

from __future__ import annotations

import argparse
import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Sequence

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from audio_sync import DEFAULT_VOICE, sync_audio_to_run
from character_generator import generate_story_characters
from config import REPO_ROOT, RUNS_DIR, get_hf_tokens, load_repo_env
from gradio_helpers import mask_hf_token
from lipsync_generator import OMNIAVATAR_MAX_AUDIO_SECONDS
from prompts import AVAILABLE_LANGUAGES, AVAILABLE_TTS_VOICES, normalize_language
from scene_planner import CharacterAsset, normalize_character_assets, plan_sequential_scenes
from telugu_tts import (
    AVAILABLE_OPENAI_VOICE_MODELS,
    AVAILABLE_TELUGU_TTS_MODELS,
    DEFAULT_OPENAI_VOICE_MODEL,
    DEFAULT_TELUGU_TTS_MODEL,
)
from video_generator import (
    DEFAULT_VIDEO_SPACE,
    ZeroGPUQuotaError,
    ZeroGPUVideoClient,
    generate_sequential_video,
)

load_repo_env()
RUNS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Lip-Synced Character Video Studio API",
    description=(
        "Generate ~30s character-delivered lip-synced videos sequentially from character "
        "images, character names, and an initial story."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _safe_run_id(run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("._")
    if not cleaned:
        raise ValueError("Invalid run_id.")
    return cleaned


def _safe_filename(filename: str | None, fallback: str) -> str:
    name = Path(filename or fallback).name
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return cleaned or fallback


def _run_url(run_id: str, path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    run_dir = (RUNS_DIR / run_id).resolve()
    try:
        rel = p.resolve().relative_to(run_dir)
        return f"/runs/{run_id}/{rel.as_posix()}"
    except ValueError:
        # Handle relative paths stored like runs/demo_v2/final_video_synced.mp4
        parts = p.as_posix().split(f"{run_id}/", 1)
        if len(parts) == 2:
            return f"/runs/{run_id}/{parts[1]}"
        return None


def _compute_effective_clip_duration(
    *,
    requested_clip_duration: float,
    delivery_mode: str,
    space_id: str,
    api_name: str | None = None,
    video_client: ZeroGPUVideoClient | None = None,
) -> float:
    if delivery_mode == "omniavatar":
        return min(float(requested_clip_duration), OMNIAVATAR_MAX_AUDIO_SECONDS)

    owns_client = video_client is None
    client = video_client or ZeroGPUVideoClient(space_id=space_id, api_name=api_name)
    try:
        return client.clamp_duration(requested_clip_duration)
    finally:
        if owns_client:
            client.close()


class CharacterInput(BaseModel):
    path: str = Field(..., description="Local path to character/reference image.")
    name: str = Field("", description="Character display name.")
    voice: str = Field("", description="Optional OpenAI voice name.")
    notes: str = Field("", description="Optional visual or role notes.")


class PlanRequest(BaseModel):
    story_text: str = Field(..., min_length=1)
    character_images: list[str | CharacterInput] = Field(default_factory=list)
    auto_characters: bool = False
    target_duration_seconds: float = Field(30.0, gt=0, le=120)
    clip_duration_seconds: float = Field(4.8, gt=0.5, le=15)
    delivery_mode: Literal["omniavatar", "latentsync", "narration"] = "omniavatar"
    chaining_mode: Literal["last_frame", "auto"] = "auto"
    aspect_ratio: str = "9:16"
    language: Literal["en", "te", "english", "telugu"] = "en"
    tts_model: str | None = None
    telugu_tts_model: str | None = None
    openai_model: str | None = None
    openai_image_model: str | None = None
    include_vision: bool = True

    @model_validator(mode="after")
    def _validate_character_source(self) -> "PlanRequest":
        if not self.auto_characters and not self.character_images:
            raise ValueError("Provide character_images or enable auto_characters.")
        return self


class GenerateRequest(PlanRequest):
    space_id: str = DEFAULT_VIDEO_SPACE
    api_name: str | None = None
    steps: int | None = None
    seed: int | None = None
    run_id: str | None = None
    resume: bool = True
    trim_boundary_frame: bool = True
    voice: str = DEFAULT_VOICE
    bgm_path: str | None = None


class SyncAudioRequest(BaseModel):
    run_id: str = Field(..., min_length=1)
    voice: str = DEFAULT_VOICE
    language: Literal["en", "te", "english", "telugu"] | None = None
    tts_model: str | None = None
    telugu_tts_model: str | None = None
    bgm_path: str | None = None
    bgm_volume: float = Field(0.18, ge=0.0, le=1.0)
    trim_boundary_frame: bool = True
    resume: bool = True


def _serialize_characters(items: Sequence[str | CharacterInput]) -> list[str | dict[str, str]]:
    return [item.model_dump() if isinstance(item, CharacterInput) else item for item in items]


def _save_cast_manifest(run_dir: Path, assets: Sequence[CharacterAsset]) -> None:
    (run_dir / "cast.json").write_text(
        json.dumps(
            [
                {"path": str(a.path), "name": a.name, "voice": a.voice, "notes": a.notes}
                for a in assets
            ],
            indent=2,
        ),
        encoding="utf-8",
    )


def run_pipeline(
    *,
    story_text: str,
    character_images: Sequence[str | Path | dict[str, Any] | CharacterAsset] = (),
    output_dir: str | Path,
    target_duration_seconds: float = 30.0,
    clip_duration_seconds: float = 4.8,
    delivery_mode: str = "omniavatar",
    chaining_mode: str = "auto",
    aspect_ratio: str = "9:16",
    language: str = "en",
    tts_model: str | None = None,
    telugu_tts_model: str | None = None,
    auto_characters: bool = False,
    space_id: str = DEFAULT_VIDEO_SPACE,
    api_name: str | None = None,
    steps: int | None = None,
    seed: int | None = None,
    openai_model: str | None = None,
    openai_image_model: str | None = None,
    include_vision: bool = True,
    plan_only: bool = False,
    resume: bool = True,
    trim_boundary_frame: bool = True,
    voice: str = DEFAULT_VOICE,
    bgm_path: str | Path | None = None,
    video_client: ZeroGPUVideoClient | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Execute planning (OpenAI) and sequential lip-synced video generation (ZeroGPU)."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / "plan.json"
    cast_path = out_root / "cast.json"
    normalized_language = normalize_language(language)

    if character_images:
        assets = normalize_character_assets(character_images)
    elif resume and cast_path.is_file():
        assets = normalize_character_assets(json.loads(cast_path.read_text(encoding="utf-8")))
    elif auto_characters:
        def _on_char_progress(msg: str) -> None:
            if progress_callback:
                progress_callback(
                    {
                        "stage": "generating_characters",
                        "message": msg,
                        "completed_clips": 0,
                        "total_clips": 0,
                    }
                )

        assets = generate_story_characters(
            story_text=story_text,
            output_dir=out_root / "characters",
            target_duration_seconds=target_duration_seconds,
            aspect_ratio=aspect_ratio,
            chat_model=openai_model,
            image_model=openai_image_model,
            progress_callback=_on_char_progress,
        )
        _save_cast_manifest(out_root, assets)
    else:
        raise ValueError("At least one character or starting image must be provided.")

    effective_clip_duration = float(clip_duration_seconds)

    if delivery_mode == "omniavatar":
        effective_clip_duration = min(effective_clip_duration, OMNIAVATAR_MAX_AUDIO_SECONDS)
    elif not plan_only:
        effective_clip_duration = _compute_effective_clip_duration(
            requested_clip_duration=clip_duration_seconds,
            delivery_mode=delivery_mode,
            space_id=space_id,
            api_name=api_name,
            video_client=video_client,
        )

    if resume and plan_path.is_file():
        scene_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        if progress_callback:
            progress_callback(
                {
                    "stage": "planning",
                    "message": "Planning character dialogue and sequential scenes with OpenAI...",
                    "completed_clips": 0,
                    "total_clips": 0,
                }
            )
        scene_plan = plan_sequential_scenes(
            story_text=story_text,
            character_images=assets,
            target_duration_seconds=target_duration_seconds,
            clip_duration_seconds=effective_clip_duration,
            chaining_mode=chaining_mode,
            delivery_mode=delivery_mode,
            aspect_ratio=aspect_ratio,
            language=normalized_language,
            model=openai_model,
            include_vision=include_vision,
        )
        scene_plan["auto_characters"] = bool(auto_characters)
        scene_plan["aspect_ratio"] = aspect_ratio
        scene_plan["language"] = normalized_language
        if tts_model:
            scene_plan["tts_model"] = tts_model
        if telugu_tts_model:
            scene_plan["telugu_tts_model"] = telugu_tts_model
        plan_path.write_text(json.dumps(scene_plan, indent=2), encoding="utf-8")

    if plan_only:
        return {
            "output_dir": str(out_root),
            "plan_path": str(plan_path),
            "plan": scene_plan,
        }

    owns_client = False
    client = video_client
    if client is None and delivery_mode in {"latentsync", "narration"}:
        client = ZeroGPUVideoClient(
            space_id=space_id,
            api_name=api_name,
            download_dir=out_root / "downloads",
        )
        owns_client = True

    try:
        gen_result = generate_sequential_video(
            scene_plan=scene_plan,
            character_images=assets,
            output_dir=out_root,
            delivery_mode=delivery_mode,
            language=normalized_language,
            tts_model=tts_model or scene_plan.get("tts_model"),
            telugu_tts_model=telugu_tts_model or scene_plan.get("telugu_tts_model"),
            video_client=client,
            default_voice=voice,
            bgm_path=bgm_path,
            steps=steps,
            seed=seed,
            resume=resume,
            trim_boundary_frame=trim_boundary_frame,
            progress_callback=progress_callback,
        )
        return {
            "output_dir": str(out_root),
            "plan_path": str(plan_path),
            "plan": scene_plan,
            "result": gen_result,
        }
    finally:
        if owns_client and client is not None:
            client.close()


def _inspect_run_summary(run_dir: Path) -> dict[str, Any]:
    run_id = run_dir.name
    plan_path = run_dir / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
    sync_path = run_dir / "audio" / "sync_report.json"
    sync_report = (
        json.loads(sync_path.read_text(encoding="utf-8")) if sync_path.is_file() else None
    )

    final_video_file = next(
        (
            run_dir / name
            for name in ("final_video_synced.mp4", "final_video_with_audio.mp4", "final_video.mp4")
            if (run_dir / name).is_file()
        ),
        None,
    )
    clips_info: list[dict[str, Any]] = []
    if plan and plan.get("scenes"):
        for scene in plan["scenes"]:
            num = int(scene.get("scene_number") or 0)
            clip_file = run_dir / "clips" / f"clip_{num:02d}.mp4"
            frame_file = run_dir / "frames" / f"last_frame_{num:02d}.png"
            clips_info.append(
                {
                    "scene_number": num,
                    "speaker": scene.get("speaker") or "",
                    "voice": scene.get("voice") or "",
                    "dialogue": scene.get("dialogue") or scene.get("narration") or "",
                    "clip_url": _run_url(run_id, clip_file) if clip_file.is_file() else None,
                    "last_frame_url": _run_url(run_id, frame_file) if frame_file.is_file() else None,
                }
            )

    char_urls: dict[str, str] = {}
    for folder_name in ("characters", "inputs"):
        folder = run_dir / folder_name
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_file():
                    char_urls.setdefault(p.name, f"/runs/{run_id}/{folder_name}/{p.name}")

    return {
        "run_id": run_id,
        "title": (plan or {}).get("title") or run_id,
        "delivery_mode": (plan or {}).get("delivery_mode") or "narration",
        "language": normalize_language((plan or {}).get("language") or "en"),
        "tts_model": (plan or {}).get("tts_model") or DEFAULT_OPENAI_VOICE_MODEL,
        "telugu_tts_model": (plan or {}).get("telugu_tts_model") or DEFAULT_TELUGU_TTS_MODEL,
        "auto_characters": bool((plan or {}).get("auto_characters")),
        "aspect_ratio": (plan or {}).get("aspect_ratio") or "9:16",
        "final_video_url": _run_url(run_id, final_video_file),
        "character_urls": char_urls,
        "plan": plan,
        "sync_report": sync_report,
        "clips": clips_info,
    }


def _update_job(job_id: str, **updates: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        log_msg = updates.pop("append_log", None)
        if log_msg:
            job.setdefault("logs", []).append(log_msg)
        job.update(updates)
        run_dir = RUNS_DIR / job["run_id"]
        if run_dir.is_dir():
            (run_dir / "job_status.json").write_text(
                json.dumps(job, indent=2), encoding="utf-8"
            )


def _launch_generation_job(
    *,
    run_id: str,
    story_text: str,
    character_assets: list[CharacterAsset] | None,
    auto_characters: bool = False,
    target_duration_seconds: float,
    clip_duration_seconds: float,
    delivery_mode: str,
    chaining_mode: str,
    aspect_ratio: str,
    language: str = "en",
    tts_model: str | None = None,
    telugu_tts_model: str | None = None,
    steps: int | None,
    seed: int | None,
    voice: str,
    bgm_path: Path | None,
    resume: bool,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    initial_job: dict[str, Any] = {
        "job_id": job_id,
        "run_id": run_id,
        "status": "queued",
        "stage": "queued",
        "message": "Queued video generation job...",
        "progress_percent": 0,
        "completed_clips": 0,
        "total_clips": 0,
        "logs": ["Job created."],
        "final_video_url": None,
        "character_urls": {},
        "plan": None,
        "sync_report": None,
        "clips": [],
        "error": None,
        "quota_exceeded": False,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = initial_job

    def _worker() -> None:
        run_dir = RUNS_DIR / run_id

        def _on_progress(evt: dict[str, Any]) -> None:
            total = int(evt.get("total_clips") or 0)
            done = int(evt.get("completed_clips") or 0)
            stage = str(evt.get("stage") or "running")
            pct = 10
            if stage == "generating_characters":
                pct = 8
            elif stage == "planning":
                pct = 15
            elif stage == "synthesizing_audio":
                pct = 22
            elif stage in {"generating_video", "lip_syncing"} and total > 0:
                pct = 25 + int((done / total) * 65)
            elif stage == "stitching":
                pct = 92

            summary_now = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="running",
                stage=stage,
                message=evt.get("message") or "",
                completed_clips=done,
                total_clips=total,
                progress_percent=pct,
                character_urls=summary_now.get("character_urls"),
                plan=summary_now.get("plan"),
                clips=summary_now.get("clips"),
                append_log=evt.get("message"),
            )

        try:
            hf_tokens = get_hf_tokens()
            token_summary = (
                f"Loaded {len(hf_tokens)} HF token(s): "
                + ", ".join(mask_hf_token(t) for t in hf_tokens)
                if hf_tokens
                else "WARNING: 0 HF tokens loaded from .env (HF_TOKENS / HF_TOKEN empty) — ZeroGPU will run unauthenticated!"
            )
            _update_job(
                job_id,
                status="running",
                stage="starting",
                message="Starting sequential character video pipeline...",
                progress_percent=5,
                append_log=f"Pipeline started. {token_summary}",
            )
            run_pipeline(
                story_text=story_text,
                character_images=character_assets or (),
                output_dir=run_dir,
                target_duration_seconds=target_duration_seconds,
                clip_duration_seconds=clip_duration_seconds,
                delivery_mode=delivery_mode,
                chaining_mode=chaining_mode,
                aspect_ratio=aspect_ratio,
                language=language,
                tts_model=tts_model,
                telugu_tts_model=telugu_tts_model,
                auto_characters=auto_characters,
                steps=steps,
                seed=seed,
                resume=resume,
                voice=voice,
                bgm_path=bgm_path,
                progress_callback=_on_progress,
            )
            final_summary = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="completed",
                stage="completed",
                message="Lip-synced video ready!",
                progress_percent=100,
                completed_clips=len(final_summary.get("clips") or []),
                total_clips=len(final_summary.get("clips") or []),
                character_urls=final_summary.get("character_urls"),
                plan=final_summary.get("plan"),
                sync_report=final_summary.get("sync_report"),
                clips=final_summary.get("clips"),
                final_video_url=final_summary.get("final_video_url"),
                append_log="Completed successfully.",
            )
        except ZeroGPUQuotaError as exc:
            partial = _inspect_run_summary(run_dir)
            _update_job(
                job_id,
                status="failed",
                stage="quota_exceeded",
                message="Hugging Face ZeroGPU daily quota reached. Completed clips are saved—you can resume later.",
                error=str(exc),
                quota_exceeded=True,
                character_urls=partial.get("character_urls"),
                plan=partial.get("plan"),
                clips=partial.get("clips"),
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
                character_urls=partial.get("character_urls"),
                plan=partial.get("plan"),
                clips=partial.get("clips"),
                append_log=f"Error: {exc}",
            )

    threading.Thread(target=_worker, daemon=True).start()
    return initial_job


def _save_uploaded_characters(
    run_dir: Path,
    images: list[UploadFile],
    characters_json: str,
) -> list[CharacterAsset]:
    if not images:
        raise ValueError("Upload at least one character image.")
    try:
        meta_list = json.loads(characters_json)
    except json.JSONDecodeError as exc:
        raise ValueError("characters_json must be valid JSON.") from exc
    if not isinstance(meta_list, list):
        raise ValueError("characters_json must be a JSON array.")

    chars_dir = run_dir / "characters"
    chars_dir.mkdir(parents=True, exist_ok=True)
    assets: list[CharacterAsset] = []

    for idx, upload in enumerate(images):
        meta = meta_list[idx] if idx < len(meta_list) and isinstance(meta_list[idx], dict) else {}
        safe_name = _safe_filename(upload.filename, f"character_{idx + 1}.png")
        dest = chars_dir / safe_name
        # Disambiguate duplicate uploaded filenames cleanly.
        if dest.exists():
            dest = chars_dir / f"{dest.stem}_{idx + 1}{dest.suffix}"
        dest.write_bytes(upload.file.read())
        assets.append(
            CharacterAsset(
                path=dest,
                name=str(meta.get("name") or dest.stem.replace("_", " ").title()).strip(),
                voice=str(meta.get("voice") or "").strip().lower(),
                notes=str(meta.get("notes") or "").strip(),
            )
        )

    return normalize_character_assets(assets)


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    tokens = get_hf_tokens()
    return {
        "status": "ok",
        "hf_token_count": len(tokens),
        "hf_tokens_masked": [mask_hf_token(t) for t in tokens],
    }


@app.get("/api/voices")
def list_voices() -> dict[str, Any]:
    return {
        "voices": list(AVAILABLE_TTS_VOICES),
        "languages": [
            {"id": "en", "label": "English"},
            {"id": "te", "label": "Telugu (తెలుగు)"},
        ],
        "openai_voice_models": list(AVAILABLE_OPENAI_VOICE_MODELS),
        "telugu_models": list(AVAILABLE_TELUGU_TTS_MODELS),
    }


@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if RUNS_DIR.is_dir():
        dirs = sorted(
            (d for d in RUNS_DIR.iterdir() if d.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for d in dirs:
            if (d / "plan.json").is_file() or (d / "final_video.mp4").is_file():
                runs.append(_inspect_run_summary(d))
    return {"runs": runs}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    safe_id = _safe_run_id(run_id)
    run_dir = RUNS_DIR / safe_id
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{safe_id}' not found.")
    return _inspect_run_summary(run_dir)


@app.post("/api/plan")
def api_plan(
    story_text: str = Form(...),
    characters_json: str = Form("[]"),
    images: list[UploadFile] = File(default=[]),
    auto_characters: bool = Form(False),
    target_duration_seconds: float = Form(30.0),
    clip_duration_seconds: float = Form(4.8),
    delivery_mode: str = Form("omniavatar"),
    chaining_mode: str = Form("auto"),
    aspect_ratio: str = Form("9:16"),
    language: str = Form("en"),
    tts_model: str | None = Form(None),
    telugu_tts_model: str | None = Form(None),
) -> dict[str, Any]:
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        norm_lang = normalize_language(language)
        (run_dir / "story.txt").write_text(story_text, encoding="utf-8")
        if auto_characters:
            assets = generate_story_characters(
                story_text=story_text,
                output_dir=run_dir / "characters",
                target_duration_seconds=target_duration_seconds,
                aspect_ratio=aspect_ratio,
            )
        else:
            assets = _save_uploaded_characters(run_dir, images, characters_json)
        _save_cast_manifest(run_dir, assets)
        effective_dur = (
            min(float(clip_duration_seconds), OMNIAVATAR_MAX_AUDIO_SECONDS)
            if delivery_mode == "omniavatar"
            else min(float(clip_duration_seconds), 5.0)
        )
        plan = plan_sequential_scenes(
            story_text=story_text,
            character_images=assets,
            target_duration_seconds=target_duration_seconds,
            clip_duration_seconds=effective_dur,
            chaining_mode=chaining_mode,
            delivery_mode=delivery_mode,
            aspect_ratio=aspect_ratio,
            language=norm_lang,
        )
        plan["auto_characters"] = bool(auto_characters)
        plan["aspect_ratio"] = aspect_ratio
        plan["language"] = norm_lang
        if tts_model:
            plan["tts_model"] = tts_model
        if telugu_tts_model:
            plan["telugu_tts_model"] = telugu_tts_model
        (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        summary = _inspect_run_summary(run_dir)
        return {
            "run_id": run_id,
            "plan": plan,
            "character_urls": summary["character_urls"],
        }
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/jobs/generate")
def api_start_generate_job(
    run_id: str | None = Form(None),
    story_text: str = Form(""),
    characters_json: str = Form("[]"),
    plan_json: str | None = Form(None),
    images: list[UploadFile] = File(default=[]),
    auto_characters: bool = Form(False),
    bgm: UploadFile | None = File(default=None),
    target_duration_seconds: float = Form(30.0),
    clip_duration_seconds: float = Form(4.8),
    delivery_mode: str = Form("omniavatar"),
    chaining_mode: str = Form("auto"),
    aspect_ratio: str = Form("9:16"),
    language: str = Form("en"),
    tts_model: str | None = Form(None),
    telugu_tts_model: str | None = Form(None),
    steps: int | None = Form(None),
    seed: int | None = Form(None),
    voice: str = Form(DEFAULT_VOICE),
    resume: bool = Form(True),
) -> dict[str, Any]:
    try:
        norm_lang = normalize_language(language)
        if run_id:
            safe_id = _safe_run_id(run_id)
            run_dir = RUNS_DIR / safe_id
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Run '{safe_id}' not found.")
        else:
            safe_id = datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            run_dir = RUNS_DIR / safe_id
            run_dir.mkdir(parents=True, exist_ok=True)

        character_assets: list[CharacterAsset] | None = None
        if images:
            character_assets = _save_uploaded_characters(run_dir, images, characters_json)
            _save_cast_manifest(run_dir, character_assets)
        else:
            cast_file = run_dir / "cast.json"
            if cast_file.is_file():
                cast_data = json.loads(cast_file.read_text(encoding="utf-8"))
                character_assets = normalize_character_assets(cast_data)
            else:
                # Fallback for legacy CLI runs that saved inputs/ or characters/ + plan.json
                fallback_paths: list[dict[str, str]] = []
                for folder_name in ("characters", "inputs"):
                    folder = run_dir / folder_name
                    if folder.is_dir():
                        for img_p in sorted(folder.iterdir()):
                            if img_p.is_file():
                                fallback_paths.append({"path": str(img_p)})
                        if fallback_paths:
                            break
                if fallback_paths:
                    character_assets = normalize_character_assets(fallback_paths)
                elif auto_characters:
                    if not story_text.strip():
                        raise ValueError("Please enter the story before generating.")
                else:
                    raise ValueError(
                        "Provide character images, enable Story-Only AI characters, or provide a planned run_id."
                    )

        if plan_json:
            edited_plan = json.loads(plan_json)
            edited_plan.setdefault("language", norm_lang)
            if tts_model:
                edited_plan["tts_model"] = tts_model
            if telugu_tts_model:
                edited_plan["telugu_tts_model"] = telugu_tts_model
            (run_dir / "plan.json").write_text(
                json.dumps(edited_plan, indent=2), encoding="utf-8"
            )
            effective_story = story_text or edited_plan.get("title") or "Story video"
        else:
            effective_story = story_text or (
                (run_dir / "story.txt").read_text(encoding="utf-8")
                if (run_dir / "story.txt").is_file()
                else ""
            )
            if effective_story:
                (run_dir / "story.txt").write_text(effective_story, encoding="utf-8")

        bgm_dest: Path | None = None
        if bgm and bgm.filename:
            bgm_dest = run_dir / _safe_filename(bgm.filename, "bgm.mp3")
            bgm_dest.write_bytes(bgm.file.read())

        return _launch_generation_job(
            run_id=safe_id,
            story_text=effective_story,
            character_assets=character_assets,
            auto_characters=auto_characters,
            target_duration_seconds=target_duration_seconds,
            clip_duration_seconds=clip_duration_seconds,
            delivery_mode=delivery_mode,
            chaining_mode=chaining_mode,
            aspect_ratio=aspect_ratio,
            language=norm_lang,
            tts_model=tts_model,
            telugu_tts_model=telugu_tts_model,
            steps=steps,
            seed=seed,
            voice=voice,
            bgm_path=bgm_dest,
            resume=resume,
        )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/resume")
def api_resume_run(run_id: str) -> dict[str, Any]:
    try:
        safe_id = _safe_run_id(run_id)
        run_dir = RUNS_DIR / safe_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run '{safe_id}' not found.")
        plan_path = run_dir / "plan.json"
        cast_path = run_dir / "cast.json"
        if not plan_path.is_file() or not cast_path.is_file():
            raise ValueError("Run is missing plan.json or cast.json and cannot be resumed.")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        assets = normalize_character_assets(json.loads(cast_path.read_text(encoding="utf-8")))
        story = (
            (run_dir / "story.txt").read_text(encoding="utf-8")
            if (run_dir / "story.txt").is_file()
            else plan.get("title", "Story")
        )
        return _launch_generation_job(
            run_id=safe_id,
            story_text=story,
            character_assets=assets,
            auto_characters=bool(plan.get("auto_characters")),
            target_duration_seconds=float(plan.get("total_target_seconds") or 30.0),
            clip_duration_seconds=float(plan.get("clip_duration_seconds") or 4.8),
            delivery_mode=str(plan.get("delivery_mode") or "omniavatar"),
            chaining_mode=str(plan.get("chaining_mode") or "auto"),
            aspect_ratio=str(plan.get("aspect_ratio") or "9:16"),
            language=normalize_language(plan.get("language") or "en"),
            tts_model=plan.get("tts_model"),
            telugu_tts_model=plan.get("telugu_tts_model"),
            steps=None,
            seed=None,
            voice=DEFAULT_VOICE,
            bgm_path=None,
            resume=True,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return dict(job)


@app.post("/plan")
def create_plan(req: PlanRequest) -> dict[str, Any]:
    try:
        if req.auto_characters:
            run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            run_dir = RUNS_DIR / run_id
            assets = generate_story_characters(
                story_text=req.story_text,
                output_dir=run_dir / "characters",
                target_duration_seconds=req.target_duration_seconds,
                aspect_ratio=req.aspect_ratio,
                chat_model=req.openai_model,
                image_model=req.openai_image_model,
            )
            _save_cast_manifest(run_dir, assets)
            return plan_sequential_scenes(
                story_text=req.story_text,
                character_images=assets,
                target_duration_seconds=req.target_duration_seconds,
                clip_duration_seconds=req.clip_duration_seconds,
                chaining_mode=req.chaining_mode,
                delivery_mode=req.delivery_mode,
                aspect_ratio=req.aspect_ratio,
                language=normalize_language(req.language),
                model=req.openai_model,
                include_vision=req.include_vision,
            )
        return plan_sequential_scenes(
            story_text=req.story_text,
            character_images=_serialize_characters(req.character_images),
            target_duration_seconds=req.target_duration_seconds,
            clip_duration_seconds=req.clip_duration_seconds,
            chaining_mode=req.chaining_mode,
            delivery_mode=req.delivery_mode,
            aspect_ratio=req.aspect_ratio,
            language=normalize_language(req.language),
            model=req.openai_model,
            include_vision=req.include_vision,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/generate")
def generate_video_endpoint(req: GenerateRequest) -> dict[str, Any]:
    run_id = _safe_run_id(req.run_id) if req.run_id else datetime.now().strftime("run_%Y%m%d_%H%M%S")
    try:
        return run_pipeline(
            story_text=req.story_text,
            character_images=_serialize_characters(req.character_images),
            output_dir=RUNS_DIR / run_id,
            target_duration_seconds=req.target_duration_seconds,
            clip_duration_seconds=req.clip_duration_seconds,
            delivery_mode=req.delivery_mode,
            chaining_mode=req.chaining_mode,
            aspect_ratio=req.aspect_ratio,
            language=normalize_language(req.language),
            tts_model=req.tts_model,
            telugu_tts_model=req.telugu_tts_model,
            auto_characters=req.auto_characters,
            space_id=req.space_id,
            api_name=req.api_name,
            steps=req.steps,
            seed=req.seed,
            openai_model=req.openai_model,
            openai_image_model=req.openai_image_model,
            include_vision=req.include_vision,
            resume=req.resume,
            trim_boundary_frame=req.trim_boundary_frame,
            voice=req.voice,
            bgm_path=req.bgm_path,
        )
    except ZeroGPUQuotaError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sync-audio")
def sync_audio_endpoint(req: SyncAudioRequest) -> dict[str, Any]:
    try:
        return sync_audio_to_run(
            RUNS_DIR / _safe_run_id(req.run_id),
            voice=req.voice,
            language=normalize_language(req.language) if req.language else None,
            tts_model=req.tts_model,
            telugu_tts_model=req.telugu_tts_model,
            bgm_path=req.bgm_path,
            bgm_volume=req.bgm_volume,
            trim_boundary_frame=req.trim_boundary_frame,
            resume=req.resume,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a ~30s lip-synced sequential video from character images and story."
    )
    parser.add_argument("--story", required=True, help="Story or video text prompt.")
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="One or more paths to character/starting images.",
    )
    parser.add_argument("--duration", type=float, default=30.0, help="Target total duration (s).")
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=4.8,
        help="Desired seconds per clip (auto-clamped to Space max).",
    )
    parser.add_argument(
        "--delivery-mode",
        choices=("omniavatar", "latentsync", "narration"),
        default="omniavatar",
        help="Lip-sync / audio delivery mode.",
    )
    parser.add_argument("--space", default=DEFAULT_VIDEO_SPACE, help="HF ZeroGPU I2V Space ID.")
    parser.add_argument("--api-name", default=None, help="Optional Gradio api_name override.")
    parser.add_argument(
        "--chaining",
        choices=("last_frame", "auto"),
        default="auto",
        help="Use 'auto' to cut between speakers and chain same-speaker clips via last frame.",
    )
    parser.add_argument("--steps", type=int, default=None, help="Optional inference steps.")
    parser.add_argument("--seed", type=int, default=None, help="Optional base seed.")
    parser.add_argument("--model", default=None, help="Optional OpenAI model name.")
    parser.add_argument("--run-dir", default=None, help="Output folder (enables resume).")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Generate OpenAI scene plan JSON only without calling ZeroGPU.",
    )
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Fallback OpenAI TTS voice name.")
    parser.add_argument("--bgm", default=None, help="Optional background music audio path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else RUNS_DIR / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    )
    summary = run_pipeline(
        story_text=args.story,
        character_images=args.images,
        output_dir=run_dir,
        target_duration_seconds=args.duration,
        clip_duration_seconds=args.clip_duration,
        delivery_mode=args.delivery_mode,
        chaining_mode=args.chaining,
        space_id=args.space,
        api_name=args.api_name,
        steps=args.steps,
        seed=args.seed,
        openai_model=args.model,
        plan_only=args.plan_only,
        voice=args.voice,
        bgm_path=args.bgm,
    )
    print(json.dumps(summary, indent=2))


FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
