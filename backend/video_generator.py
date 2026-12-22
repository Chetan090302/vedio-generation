"""Sequential Image-to-Video & Lip-Synced Character Video pipeline for ZeroGPU Spaces."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from gradio_client import Client, handle_file

from audio_sync import (
    DEFAULT_VOICE,
    measure_video_duration,
    prepare_dialogue_audio_segments,
    stitch_av_clips,
    sync_audio_to_run,
)
from config import get_hf_tokens
from gradio_helpers import (
    ZeroGPUQuotaError,
    execute_with_hf_token_rotation,
    extract_video_path,
    run_with_zerogpu_retries,
)
from lipsync_generator import (
    LatentSyncClient,
    OMNIAVATAR_MAX_AUDIO_SECONDS,
    OmniAvatarClient,
)
from prompts import normalize_language
from scene_planner import CharacterAsset, normalize_character_assets
from video_utils import extract_last_frame, prepare_input_image, stitch_videos

DEFAULT_VIDEO_SPACE = "zerogpu-aoti/wan2-2-fp8da-aoti-faster"
PREFERRED_ENDPOINTS = ("/generate_video", "/generate", "/predict", "/run")


@dataclass
class EndpointMapping:
    """Resolved Gradio endpoint name and parameter keys for an I2V Space."""

    api_name: str
    image_param: str
    prompt_param: str
    negative_prompt_param: str | None = None
    duration_param: str | None = None
    duration_min: float | None = None
    duration_max: float | None = None
    steps_param: str | None = None
    seed_param: str | None = None
    randomize_seed_param: str | None = None


def _find_slider_bounds(
    config: dict[str, Any] | None,
    api_name: str,
    param_index: int | None,
    label_or_name: str,
) -> tuple[float | None, float | None]:
    """Best-effort lookup of Slider min/max bounds from Gradio app config."""
    if not config:
        return None, None

    components = config.get("components") or []
    comp_by_id = {c.get("id"): c for c in components if "id" in c}

    norm_api = api_name.lstrip("/")
    for dep in config.get("dependencies") or []:
        dep_api = str(dep.get("api_name") or "").lstrip("/")
        if dep_api == norm_api and param_index is not None:
            non_skipped: list[dict[str, Any]] = []
            for cid in dep.get("inputs") or []:
                comp = comp_by_id.get(cid)
                if not comp:
                    continue
                comp_type = str(comp.get("type") or "").lower()
                if comp.get("skip_api", comp_type in {"state", "browser_state"}):
                    continue
                non_skipped.append(comp)
            if 0 <= param_index < len(non_skipped):
                comp = non_skipped[param_index]
                props = comp.get("props") or {}
                min_v, max_v = props.get("minimum"), props.get("maximum")
                if min_v is not None or max_v is not None:
                    return (
                        float(min_v) if min_v is not None else None,
                        float(max_v) if max_v is not None else None,
                    )

    target = label_or_name.lower()
    for comp in components:
        props = comp.get("props") or {}
        comp_type = str(comp.get("type") or "").lower()
        name = str(props.get("name") or props.get("label") or "").lower()
        if comp_type == "slider" and (
            name == target or target in name or "duration" in name
        ):
            min_v = props.get("minimum")
            max_v = props.get("maximum")
            return (
                float(min_v) if min_v is not None else None,
                float(max_v) if max_v is not None else None,
            )
    return None, None


def inspect_i2v_endpoint(
    api_info: dict[str, Any],
    *,
    preferred_api_name: str | None = None,
    config: dict[str, Any] | None = None,
) -> EndpointMapping:
    """Inspect Gradio view_api(return_format='dict') to map I2V parameters."""
    named = api_info.get("named_endpoints") or {}
    if not named:
        raise RuntimeError("Target Gradio Space exposes no named API endpoints.")

    selected_name: str | None = None
    if preferred_api_name and preferred_api_name in named:
        selected_name = preferred_api_name
    else:
        matching: list[str] = []
        for ep_name, ep_spec in named.items():
            params = ep_spec.get("parameters") or []
            returns = ep_spec.get("returns") or []
            has_image = any(
                str(p.get("component") or "").lower() == "image" for p in params
            )
            has_video = any(
                str(r.get("component") or "").lower() == "video" for r in returns
            )
            if has_image and has_video:
                matching.append(ep_name)

        for candidate in PREFERRED_ENDPOINTS:
            if candidate in matching:
                selected_name = candidate
                break
        if selected_name is None and matching:
            selected_name = matching[0]
        if selected_name is None:
            for candidate in PREFERRED_ENDPOINTS:
                if candidate in named:
                    selected_name = candidate
                    break
        if selected_name is None:
            selected_name = next(iter(named))

    params = named[selected_name].get("parameters") or []

    def _param_key(p: dict[str, Any]) -> str:
        return str(p.get("parameter_name") or p.get("label") or "")

    image_param: str | None = None
    prompt_param: str | None = None
    negative_prompt_param: str | None = None
    duration_param: str | None = None
    duration_param_idx: int | None = None
    steps_param: str | None = None
    seed_param: str | None = None
    randomize_seed_param: str | None = None

    for idx, p in enumerate(params):
        key = _param_key(p)
        low = key.lower()
        comp = str(p.get("component") or "").lower()

        if image_param is None and (comp == "image" or "image" in low):
            image_param = key
        elif negative_prompt_param is None and "negative" in low:
            negative_prompt_param = key
        elif prompt_param is None and (
            ("prompt" in low and "negative" not in low) or comp == "textbox"
        ):
            prompt_param = key
        elif duration_param is None and (
            "duration" in low or "seconds" in low or "video_length" in low
        ):
            duration_param = key
            duration_param_idx = idx
        elif steps_param is None and "step" in low and comp in {"slider", "number", ""}:
            steps_param = key
        elif randomize_seed_param is None and "randomize" in low and "seed" in low:
            randomize_seed_param = key
        elif seed_param is None and low == "seed":
            seed_param = key

    if not image_param or not prompt_param:
        available = [_param_key(p) for p in params]
        raise RuntimeError(
            f"Endpoint '{selected_name}' on Space does not look like an Image-to-Video endpoint "
            f"(parameters found: {available})."
        )

    duration_min, duration_max = (
        _find_slider_bounds(config, selected_name, duration_param_idx, duration_param)
        if duration_param
        else (None, None)
    )
    return EndpointMapping(
        api_name=selected_name,
        image_param=image_param,
        prompt_param=prompt_param,
        negative_prompt_param=negative_prompt_param,
        duration_param=duration_param,
        duration_min=duration_min,
        duration_max=duration_max,
        steps_param=steps_param,
        seed_param=seed_param,
        randomize_seed_param=randomize_seed_param,
    )


class ZeroGPUVideoClient:
    """Thin, resilient wrapper over gradio_client.Client for ZeroGPU I2V Spaces."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        api_name: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        self.space_id = space_id or os.getenv("HF_VIDEO_SPACE", DEFAULT_VIDEO_SPACE)
        self.hf_tokens = get_hf_tokens(hf_token)
        self._active_token: str | None = self.hf_tokens[0] if self.hf_tokens else None
        self.preferred_api_name = api_name
        self.download_dir = str(download_dir) if download_dir else None
        self._client_factory = client_factory
        self._client: Any | None = None
        self._mapping: EndpointMapping | None = None

    @property
    def hf_token(self) -> str | None:
        return self._active_token

    def connect(self, token: str | None = None) -> EndpointMapping:
        """Lazily open the Gradio Client and inspect the Space's I2V endpoint."""
        target_token = token if token is not None else self._active_token
        if self._client is not None and target_token != self._active_token:
            self.close()
        if self._client is None:
            kwargs: dict[str, Any] = {}
            if target_token:
                kwargs["token"] = target_token
            if self.download_dir:
                kwargs["download_files"] = self.download_dir
            self._client = self._client_factory(self.space_id, **kwargs)
            self._active_token = target_token

        if self._mapping is None:
            api_info = self._client.view_api(print_info=False, return_format="dict")
            config = getattr(self._client, "config", None)
            self._mapping = inspect_i2v_endpoint(
                api_info,
                preferred_api_name=self.preferred_api_name,
                config=config,
            )
        return self._mapping

    def clamp_duration(self, requested_seconds: float) -> float:
        """Clamp clip duration to the Space's slider bounds (e.g. 5.0s on Wan2.2 Fast)."""
        mapping = self.connect()
        duration = float(requested_seconds)
        if mapping.duration_min is not None:
            duration = max(mapping.duration_min, duration)
        if mapping.duration_max is not None:
            duration = min(mapping.duration_max, duration)
        return round(duration, 1)

    def generate_clip(
        self,
        *,
        image_path: str | Path,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str = "",
        duration_seconds: float | None = None,
        steps: int | None = None,
        seed: int | None = None,
        timeout_seconds: float = 360.0,
        max_retries: int = 3,
        on_status: Callable[[str], None] | None = None,
    ) -> Path:
        """Generate one I2V clip and copy it to output_path (rotating HF_TOKENS on quota)."""
        src_img = Path(image_path)
        if not src_img.is_file():
            raise FileNotFoundError(f"Input frame image not found: {src_img}")

        def _for_token(tok: str | None) -> Path:
            mapping = self.connect(token=tok)
            call_kwargs: dict[str, Any] = {
                mapping.image_param: handle_file(str(src_img)),
                mapping.prompt_param: prompt,
            }
            if mapping.negative_prompt_param and negative_prompt:
                call_kwargs[mapping.negative_prompt_param] = negative_prompt
            if mapping.duration_param and duration_seconds is not None:
                call_kwargs[mapping.duration_param] = self.clamp_duration(duration_seconds)
            if mapping.steps_param and steps is not None:
                call_kwargs[mapping.steps_param] = int(steps)
            if mapping.seed_param and seed is not None:
                call_kwargs[mapping.seed_param] = int(seed)
                if mapping.randomize_seed_param:
                    call_kwargs[mapping.randomize_seed_param] = False

            def _invoke() -> Path:
                job = self._client.submit(**call_kwargs, api_name=mapping.api_name)
                result = job.result(timeout=timeout_seconds)
                downloaded_mp4 = extract_video_path(result)
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(downloaded_mp4, out)
                return out

            return run_with_zerogpu_retries(
                _invoke,
                max_retries=max_retries,
                operation_name="ZeroGPU video generation",
            )

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name="ZeroGPU video generation",
            on_status=on_status,
        )

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None
        self._mapping = None


def _resolve_initial_image(
    input_source: str,
    char_map: dict[str, Path],
    fallback_path: Path,
) -> Path:
    if input_source in char_map:
        return char_map[input_source]
    stem = Path(input_source).stem
    if stem in char_map:
        return char_map[stem]
    return fallback_path


def _prepare_character_map(
    assets: Sequence[CharacterAsset],
    inputs_dir: Path,
) -> tuple[dict[str, Path], Path]:
    prepared_map: dict[str, Path] = {}
    for asset in assets:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", asset.image_file)
        prepared_path = prepare_input_image(
            asset.path, inputs_dir / f"{Path(safe_name).stem}.png"
        )
        prepared_map[asset.image_file] = prepared_path
        prepared_map[asset.path.stem] = prepared_path
    return prepared_map, prepared_map[assets[0].image_file]


def generate_sequential_video(
    scene_plan: dict[str, Any],
    character_images: Sequence[str | Path | dict[str, Any] | CharacterAsset],
    output_dir: str | Path,
    *,
    delivery_mode: str = "narration",
    language: str | None = None,
    tts_model: str | None = None,
    telugu_tts_model: str | None = None,
    video_client: ZeroGPUVideoClient | None = None,
    omniavatar_client: OmniAvatarClient | None = None,
    latentsync_client: LatentSyncClient | None = None,
    default_voice: str = DEFAULT_VOICE,
    bgm_path: str | Path | None = None,
    sync_audio: bool = True,
    openai_client: Any | None = None,
    telugu_tts_client: Any | None = None,
    steps: int | None = None,
    seed: int | None = None,
    resume: bool = True,
    trim_boundary_frame: bool = True,
    timeout_seconds: float = 360.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Generate sequential character clips, sync lip movement + speech, and stitch MP4."""
    if delivery_mode not in {"omniavatar", "latentsync", "narration"}:
        raise ValueError("delivery_mode must be 'omniavatar', 'latentsync', or 'narration'.")

    effective_lang = normalize_language(language or scene_plan.get("language") or "en")

    assets = normalize_character_assets(character_images)
    out_root = Path(output_dir)
    inputs_dir = out_root / "inputs"
    clips_dir = out_root / "clips"
    base_clips_dir = out_root / "clips_base"
    frames_dir = out_root / "frames"
    audio_dir = out_root / "audio"
    for d in (inputs_dir, clips_dir, base_clips_dir, frames_dir, audio_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, message: str, completed: int = 0, total: int = 0) -> None:
        if progress_callback:
            progress_callback(
                {
                    "stage": stage,
                    "message": message,
                    "completed_clips": completed,
                    "total_clips": total,
                }
            )

    scenes = scene_plan.get("scenes") or []
    if not scenes:
        raise ValueError("scene_plan contains no scenes.")

    prepared_map, default_img = _prepare_character_map(assets, inputs_dir)

    # 1. OmniAvatar (1-Stage Audio-Driven Character Lip-Sync)
    if delivery_mode == "omniavatar":
        _emit(
            "synthesizing_audio",
            (
                "Synthesizing Telugu character speech..."
                if effective_lang == "te"
                else "Synthesizing character dialogue speech..."
            ),
            0,
            len(scenes),
        )
        audio_segments = prepare_dialogue_audio_segments(
            scene_plan,
            audio_dir,
            default_voice=default_voice,
            language=effective_lang,
            tts_model=tts_model,
            telugu_tts_model=telugu_tts_model,
            max_segment_seconds=OMNIAVATAR_MAX_AUDIO_SECONDS,
            resume=resume,
            openai_client=openai_client,
            telugu_tts_client=telugu_tts_client,
        )
        owns_oa = omniavatar_client is None
        oa_client = omniavatar_client or OmniAvatarClient(download_dir=out_root / "downloads")
        clip_records: list[dict[str, Any]] = []
        av_items: list[dict[str, Any]] = []
        last_frame_path: Path | None = None

        try:
            for idx, (scene, seg_audio) in enumerate(zip(scenes, audio_segments), start=1):
                scene_num = int(scene.get("scene_number") or idx)
                input_source = str(scene.get("input_source") or "")
                is_chained = (
                    idx > 1
                    and input_source == "previous_last_frame"
                    and last_frame_path is not None
                )
                current_input = (
                    last_frame_path
                    if is_chained
                    else _resolve_initial_image(input_source, prepared_map, default_img)
                )
                clip_path = clips_dir / f"clip_{scene_num:02d}.mp4"
                frame_path = frames_dir / f"last_frame_{scene_num:02d}.png"

                if resume and clip_path.is_file() and clip_path.stat().st_size > 0:
                    print(f"[{idx}/{len(scenes)}] Reusing existing lip-synced {clip_path.name}")
                else:
                    _emit(
                        "lip_syncing",
                        f"Generating lip-synced clip {idx}/{len(scenes)} ({seg_audio['speaker']})...",
                        idx - 1,
                        len(scenes),
                    )
                    print(
                        f"[{idx}/{len(scenes)}] Generating OmniAvatar clip {clip_path.name} "
                        f"from {current_input.name}..."
                    )
                    oa_client.generate_talking_clip(
                        image_path=current_input,
                        audio_path=seg_audio["aligned_wav"],
                        prompt=str(scene["motion_prompt"]),
                        output_path=clip_path,
                        num_steps=steps or 4,
                        timeout_seconds=timeout_seconds,
                        on_status=lambda msg, _i=idx: _emit("lip_syncing", msg, _i - 1, len(scenes)),
                    )

                extract_last_frame(clip_path, frame_path)
                last_frame_path = frame_path
                av_items.append(
                    {
                        "video_path": clip_path,
                        "audio_wav_path": seg_audio["aligned_wav"],
                        "trim_start_frame": is_chained and trim_boundary_frame,
                    }
                )
                clip_records.append(
                    {
                        "scene_number": scene_num,
                        "speaker": seg_audio["speaker"],
                        "voice": seg_audio["voice"],
                        "dialogue": seg_audio["dialogue"],
                        "lip_synced": True,
                        "input_image": str(current_input),
                        "motion_prompt": scene["motion_prompt"],
                        "clip_path": str(clip_path),
                        "last_frame_path": str(frame_path),
                    }
                )
        finally:
            if owns_oa:
                oa_client.close()

        _emit("stitching", "Mastering audio & stitching final lip-synced MP4...", len(scenes), len(scenes))
        stitch_report = stitch_av_clips(
            av_items,
            out_root / "final_video_synced.mp4",
            bgm_path=bgm_path,
        )
        (audio_dir / "sync_report.json").write_text(
            json.dumps({**stitch_report, "segments": [
                {k: (str(v) if isinstance(v, Path) else v) for k, v in s.items()}
                for s in audio_segments
            ]}, indent=2),
            encoding="utf-8",
        )
        return {
            "output_dir": str(out_root),
            "delivery_mode": delivery_mode,
            "final_video_path": stitch_report["output_video_path"],
            "sync_report": stitch_report,
            "clips": clip_records,
        }

    # 2. Wan2.2 Sequential Base Video Generation (used by 'latentsync' & 'narration')
    owns_vid = video_client is None
    vid_client = video_client or ZeroGPUVideoClient(download_dir=out_root / "downloads")
    owns_ls = delivery_mode == "latentsync" and latentsync_client is None
    ls_client = (
        latentsync_client or LatentSyncClient(download_dir=out_root / "downloads")
        if delivery_mode == "latentsync"
        else None
    )

    clip_records = []
    clip_paths: list[Path] = []
    clip_durations: list[float] = []
    chained_flags: list[bool] = []
    last_frame_path = None

    try:
        for idx, scene in enumerate(scenes, start=1):
            scene_num = int(scene.get("scene_number") or idx)
            input_source = str(scene.get("input_source") or "")
            is_chained = (
                idx > 1
                and input_source == "previous_last_frame"
                and last_frame_path is not None
            )
            current_input = (
                last_frame_path
                if is_chained
                else _resolve_initial_image(input_source, prepared_map, default_img)
            )
            base_clip_path = (
                base_clips_dir / f"clip_{scene_num:02d}.mp4"
                if delivery_mode == "latentsync"
                else clips_dir / f"clip_{scene_num:02d}.mp4"
            )
            frame_path = frames_dir / f"last_frame_{scene_num:02d}.png"

            if resume and base_clip_path.is_file() and base_clip_path.stat().st_size > 0:
                print(f"[{idx}/{len(scenes)}] Reusing existing {base_clip_path.name}")
            else:
                _emit(
                    "generating_video",
                    f"Generating base clip {idx}/{len(scenes)} ({scene.get('speaker', '')})...",
                    idx - 1,
                    len(scenes),
                )
                print(
                    f"[{idx}/{len(scenes)}] Generating {base_clip_path.name} "
                    f"from {current_input.name}..."
                )
                vid_client.generate_clip(
                    image_path=current_input,
                    prompt=str(scene["motion_prompt"]),
                    negative_prompt=str(scene.get("negative_prompt") or ""),
                    duration_seconds=float(
                        scene.get("duration_seconds")
                        or scene_plan.get("clip_duration_seconds")
                        or 5.0
                    ),
                    steps=steps,
                    seed=(seed + idx - 1) if seed is not None else None,
                    timeout_seconds=timeout_seconds,
                    output_path=base_clip_path,
                    on_status=lambda msg, _i=idx: _emit("generating_video", msg, _i - 1, len(scenes)),
                )

            extract_last_frame(base_clip_path, frame_path)
            last_frame_path = frame_path
            clip_paths.append(base_clip_path)
            chained_flags.append(is_chained)
            _, _, clip_dur = measure_video_duration(base_clip_path)
            clip_durations.append(clip_dur)
            clip_records.append(
                {
                    "scene_number": scene_num,
                    "speaker": str(scene.get("speaker") or "Narrator"),
                    "voice": str(scene.get("voice") or default_voice),
                    "dialogue": str(scene.get("dialogue") or scene.get("narration") or ""),
                    "lip_synced": False,
                    "input_image": str(current_input),
                    "motion_prompt": scene["motion_prompt"],
                    "clip_path": str(base_clip_path),
                    "last_frame_path": str(frame_path),
                }
            )
    finally:
        if owns_vid:
            vid_client.close()

    if delivery_mode == "narration":
        _emit("stitching", "Stitching sequential clips...", len(scenes), len(scenes))
        final_video_path = stitch_videos(
            clip_paths,
            out_root / "final_video.mp4",
            trim_boundary_frame=trim_boundary_frame,
        )
        if not sync_audio:
            return {
                "output_dir": str(out_root),
                "delivery_mode": delivery_mode,
                "final_video_path": str(final_video_path),
                "clips": clip_records,
            }
        _emit(
            "synthesizing_audio",
            (
                "Synthesizing Telugu audio & locking frames..."
                if effective_lang == "te"
                else "Synthesizing & frame-locking character audio..."
            ),
            len(scenes),
            len(scenes),
        )
        sync_report = sync_audio_to_run(
            out_root,
            voice=default_voice,
            language=effective_lang,
            tts_model=tts_model,
            telugu_tts_model=telugu_tts_model,
            bgm_path=bgm_path,
            trim_boundary_frame=trim_boundary_frame,
            resume=resume,
            openai_client=openai_client,
            telugu_tts_client=telugu_tts_client,
        )
        return {
            "output_dir": str(out_root),
            "delivery_mode": delivery_mode,
            "final_video_path": sync_report["output_video_path"],
            "silent_video_path": str(final_video_path),
            "sync_report": sync_report,
            "clips": clip_records,
        }

    # delivery_mode == "latentsync"
    _emit(
        "synthesizing_audio",
        (
            "Synthesizing & aligning Telugu dialogue audio..."
            if effective_lang == "te"
            else "Synthesizing & aligning dialogue audio..."
        ),
        len(scenes),
        len(scenes),
    )
    audio_segments = prepare_dialogue_audio_segments(
        scene_plan,
        audio_dir,
        default_voice=default_voice,
        language=effective_lang,
        tts_model=tts_model,
        telugu_tts_model=telugu_tts_model,
        target_durations=clip_durations,
        resume=resume,
        openai_client=openai_client,
        telugu_tts_client=telugu_tts_client,
    )

    av_items = []
    try:
        assert ls_client is not None
        for idx, (rec, seg_audio, base_path, is_chained) in enumerate(
            zip(clip_records, audio_segments, clip_paths, chained_flags), start=1
        ):
            scene_num = rec["scene_number"]
            synced_clip_path = clips_dir / f"clip_{scene_num:02d}.mp4"
            spoken = seg_audio["dialogue"]
            is_narrator = rec["speaker"].strip().lower() == "narrator"

            if not spoken or is_narrator:
                shutil.copy2(base_path, synced_clip_path)
            elif resume and synced_clip_path.is_file() and synced_clip_path.stat().st_size > 0:
                rec["lip_synced"] = True
            else:
                _emit(
                    "lip_syncing",
                    f"Applying LatentSync lip-sync to clip {idx}/{len(scenes)} ({rec['speaker']})...",
                    idx - 1,
                    len(scenes),
                )
                try:
                    ls_client.lipsync_clip(
                        video_path=base_path,
                        audio_path=seg_audio["aligned_wav"],
                        output_path=synced_clip_path,
                        timeout_seconds=timeout_seconds,
                    )
                    rec["lip_synced"] = True
                except ZeroGPUQuotaError:
                    raise
                except Exception as exc:
                    print(
                        f"[{idx}/{len(scenes)}] Warning: LatentSync failed ({exc}); "
                        "using base video clip with frame-locked audio."
                    )
                    shutil.copy2(base_path, synced_clip_path)

            rec["clip_path"] = str(synced_clip_path)
            av_items.append(
                {
                    "video_path": synced_clip_path,
                    "audio_wav_path": seg_audio["aligned_wav"],
                    "trim_start_frame": is_chained and trim_boundary_frame,
                }
            )
    finally:
        if owns_ls and ls_client is not None:
            ls_client.close()

    _emit("stitching", "Mastering & stitching lip-synced MP4...", len(scenes), len(scenes))
    stitch_report = stitch_av_clips(
        av_items,
        out_root / "final_video_synced.mp4",
        bgm_path=bgm_path,
    )
    (audio_dir / "sync_report.json").write_text(
        json.dumps(
            {
                **stitch_report,
                "segments": [
                    {k: (str(v) if isinstance(v, Path) else v) for k, v in s.items()}
                    for s in audio_segments
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_root),
        "delivery_mode": delivery_mode,
        "final_video_path": stitch_report["output_video_path"],
        "sync_report": stitch_report,
        "clips": clip_records,
    }
