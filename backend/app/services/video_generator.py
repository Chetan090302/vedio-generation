"""Stylized 3D animated Image-to-Video runner using Hugging Face Wan2.2 Spaces.

Generates six ordered 3D animated scenes at their requested durations
(10 seconds by default). If a Space caps single calls, scenes are chained
from extracted last frames before being stitched.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from gradio_client import Client, handle_file
from PIL import Image, ImageStat

from app.core.config import (
    DEFAULT_VIDEO_SEED,
    DEFAULT_VIDEO_SPACE,
    INPUT_IMAGE_PATH,
    SCENE_DURATION_SECONDS,
    TARGET_CLIP_DURATION_SECONDS,
    get_hf_tokens,
    get_video_space_candidates,
)
from app.core.prompts import build_full_context_video_prompt, merge_negative_prompt
from app.utils.gradio_helpers import (
    ZeroGPUQuotaError,
    execute_with_hf_token_rotation,
    extract_video_path,
    run_with_zerogpu_retries,
)
from app.utils.video_utils import (
    extract_last_frame,
    prepare_input_image,
    stitch_videos,
)

PREFERRED_ENDPOINTS = ("/generate_video", "/generate", "/predict", "/run")


def _resolve_scene_input(
    input_image: Path,
    previous_frame: Path | None,
    scene_index: int,
    *,
    chain_across_scenes: bool | None = None,
) -> Path:
    """Anchor each new scene to the clean reference image by default to stop compounding hallucinations.

    Set VIDEO_CHAIN_SCENES=1 in .env only if you explicitly want Scene N to start from Scene N-1's
    last generated frame (which can drift faces/backgrounds across 12 chained sub-clips).
    """
    if chain_across_scenes is None:
        chain_across_scenes = os.getenv("VIDEO_CHAIN_SCENES", "0").strip().lower() in {"1", "true", "yes"}
    if chain_across_scenes and scene_index > 1 and previous_frame is not None:
        return previous_frame
    return input_image


def _check_frame_drift(reference_path: Path, candidate_path: Path) -> tuple[bool, str]:
    """Fast local PIL drift/corruption gate run right after each 5s sub-clip is generated.

    Catches blank/frozen-black/whiteouts and severe global color/exposure drift before a bad
    frame can poison Part 2 (or middle/final scenes). Returns (ok, reason).
    """
    try:
        with Image.open(reference_path) as ref_raw, Image.open(candidate_path) as cand_raw:
            ref = ref_raw.convert("RGB").resize((128, 128))
            cand = cand_raw.convert("RGB").resize((128, 128))
            ref_stat = ImageStat.Stat(ref)
            cand_stat = ImageStat.Stat(cand)

            cand_mean = sum(cand_stat.mean) / 3.0
            cand_std = sum(cand_stat.stddev) / 3.0
            if cand_std < 8.0:
                return False, f"blank or flat frame (stddev={cand_std:.1f})"
            if cand_mean < 10.0 or cand_mean > 248.0:
                return False, f"extreme exposure blowout (mean={cand_mean:.1f})"

            channel_shift = max(abs(cand_stat.mean[i] - ref_stat.mean[i]) for i in range(3))
            if channel_shift > 85.0:
                return False, f"severe color/lighting drift vs reference (shift={channel_shift:.1f})"
    except Exception as exc:
        return False, f"unreadable generated frame ({exc})"
    return True, "ok"


@dataclass
class EndpointMapping:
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
    if not config:
        return None, None
    components = config.get("components") or []
    comp_by_id = {c.get("id"): c for c in components if "id" in c}
    norm_api = api_name.lstrip("/")
    for dep in config.get("dependencies") or []:
        if str(dep.get("api_name") or "").lstrip("/") == norm_api and param_index is not None:
            non_skipped = [
                comp_by_id[cid]
                for cid in (dep.get("inputs") or [])
                if cid in comp_by_id
                and not comp_by_id[cid].get(
                    "skip_api",
                    str(comp_by_id[cid].get("type") or "").lower() in {"state", "browser_state"},
                )
            ]
            if 0 <= param_index < len(non_skipped):
                props = non_skipped[param_index].get("props") or {}
                min_v, max_v = props.get("minimum"), props.get("maximum")
                if min_v is not None or max_v is not None:
                    return (
                        float(min_v) if min_v is not None else None,
                        float(max_v) if max_v is not None else None,
                    )
    target = label_or_name.lower()
    for comp in components:
        props = comp.get("props") or {}
        if str(comp.get("type") or "").lower() == "slider":
            name = str(props.get("name") or props.get("label") or "").lower()
            if name == target or target in name or "duration" in name:
                min_v, max_v = props.get("minimum"), props.get("maximum")
                return (
                    float(min_v) if min_v is not None else None,
                    float(max_v) if max_v is not None else None,
                )
    return None, None


def inspect_i2v_endpoint(
    api_info: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
) -> EndpointMapping:
    named = api_info.get("named_endpoints") or {}
    if not named:
        raise RuntimeError("Target Hugging Face Space exposes no named API endpoints.")

    matching = [
        ep_name
        for ep_name, ep_spec in named.items()
        if any(str(p.get("component") or "").lower() == "image" for p in ep_spec.get("parameters") or [])
        and any(str(r.get("component") or "").lower() == "video" for r in ep_spec.get("returns") or [])
    ]
    selected_name = next((c for c in PREFERRED_ENDPOINTS if c in matching), None)
    if not selected_name:
        selected_name = matching[0] if matching else next((c for c in PREFERRED_ENDPOINTS if c in named), next(iter(named)))

    params = named[selected_name].get("parameters") or []
    image_param = prompt_param = negative_prompt_param = duration_param = None
    steps_param = seed_param = randomize_seed_param = None
    duration_idx = None

    for idx, p in enumerate(params):
        key = str(p.get("parameter_name") or p.get("label") or "")
        low = key.lower()
        comp = str(p.get("component") or "").lower()
        if image_param is None and (comp == "image" or "image" in low):
            image_param = key
        elif negative_prompt_param is None and "negative" in low:
            negative_prompt_param = key
        elif prompt_param is None and (("prompt" in low and "negative" not in low) or comp == "textbox"):
            prompt_param = key
        elif duration_param is None and ("duration" in low or "seconds" in low or "video_length" in low):
            duration_param = key
            duration_idx = idx
        elif steps_param is None and "step" in low and comp in {"slider", "number", ""}:
            steps_param = key
        elif randomize_seed_param is None and "randomize" in low and "seed" in low:
            randomize_seed_param = key
        elif seed_param is None and low == "seed":
            seed_param = key

    if not image_param or not prompt_param:
        raise RuntimeError(f"Endpoint '{selected_name}' on Space is not a valid Image-to-Video API.")

    dmin, dmax = (
        _find_slider_bounds(config, selected_name, duration_idx, duration_param)
        if duration_param
        else (None, None)
    )
    return EndpointMapping(
        api_name=selected_name,
        image_param=image_param,
        prompt_param=prompt_param,
        negative_prompt_param=negative_prompt_param,
        duration_param=duration_param,
        duration_min=dmin,
        duration_max=dmax,
        steps_param=steps_param,
        seed_param=seed_param,
        randomize_seed_param=randomize_seed_param,
    )


class ZeroGPUVideoClient:
    """Gradio client for Hugging Face ZeroGPU I2V Spaces with HF_TOKENS rotation."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        self.space_id = space_id or DEFAULT_VIDEO_SPACE
        self.hf_tokens = get_hf_tokens(hf_token)
        self._active_token: str | None = self.hf_tokens[0] if self.hf_tokens else None
        self.download_dir = str(download_dir) if download_dir else None
        self._client_factory = client_factory
        self._client: Any | None = None
        self._mapping: EndpointMapping | None = None

    def connect(self, token: str | None = None) -> EndpointMapping:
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
            self._mapping = inspect_i2v_endpoint(api_info, config=getattr(self._client, "config", None))
        return self._mapping

    def max_clip_duration(self, default_max: float = 5.0) -> float:
        mapping = self.connect()
        if mapping.duration_max is not None and mapping.duration_max > 0:
            return round(float(mapping.duration_max), 1)
        return default_max

    def clamp_duration(self, requested_seconds: float) -> float:
        mapping = self.connect()
        val = float(requested_seconds)
        if mapping.duration_min is not None:
            val = max(mapping.duration_min, val)
        if mapping.duration_max is not None:
            val = min(mapping.duration_max, val)
        return round(val, 1)

    def generate_clip(
        self,
        *,
        image_path: str | Path,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str = "",
        duration_seconds: float = 5.0,
        steps: int | None = None,
        seed: int | None = None,
        timeout_seconds: float = 360.0,
        max_retries: int = 3,
        on_status: Callable[[str], None] | None = None,
    ) -> Path:
        src_img = Path(image_path)
        if not src_img.is_file():
            raise FileNotFoundError(f"Input image not found: {src_img}")

        def _for_token(tok: str | None) -> Path:
            mapping = self.connect(token=tok)
            call_kwargs: dict[str, Any] = {
                mapping.image_param: handle_file(str(src_img)),
                mapping.prompt_param: prompt,
            }
            if mapping.negative_prompt_param and negative_prompt:
                call_kwargs[mapping.negative_prompt_param] = negative_prompt
            if mapping.duration_param:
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
                operation_name="Hugging Face I2V generation",
            )

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name="Hugging Face I2V generation",
            on_status=on_status,
        )

    def switch_space(self, new_space_id: str) -> None:
        """Switch to a fallback Hugging Face Space cleanly."""
        self.close()
        self.space_id = new_space_id

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None
        self._mapping = None


def generate_60s_video(
    scene_plan: dict[str, Any],
    output_dir: str | Path,
    *,
    video_client: ZeroGPUVideoClient | None = None,
    resume: bool = True,
    trim_boundary_frame: bool = True,
    timeout_seconds: float = 360.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    on_scene_complete: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Generate six stylized 3D animated scenes and stitch them into an MP4."""
    scenes = list(scene_plan.get("scenes") or [])
    if not scenes:
        raise ValueError("scene_plan contains no scenes.")

    out_root = Path(output_dir)
    inputs_dir = out_root / "inputs"
    subclips_dir = out_root / "subclips"
    clips_dir = out_root / "clips"
    frames_dir = out_root / "frames"
    for d in (inputs_dir, subclips_dir, clips_dir, frames_dir):
        d.mkdir(parents=True, exist_ok=True)

    prepared_input_image = prepare_input_image(
        INPUT_IMAGE_PATH,
        inputs_dir / INPUT_IMAGE_PATH.name,
    )

    def _emit(stage: str, message: str, completed: int, total: int) -> None:
        if progress_callback:
            progress_callback(
                {
                    "stage": stage,
                    "message": message,
                    "completed_scenes": completed,
                    "total_scenes": total,
                }
            )

    owns_client = video_client is None
    space_candidates = get_video_space_candidates(video_client.space_id if video_client else None)
    client = video_client or ZeroGPUVideoClient(space_id=space_candidates[0], download_dir=out_root / "downloads")
    clip_records: list[dict[str, Any]] = []
    scene_mp4s: list[Path] = []
    last_frame_path: Path | None = None

    def _generate_part_with_space_fallback(
        *,
        image_path: Path,
        prompt: str,
        negative_prompt: str,
        duration_seconds: float,
        seed: int | None,
        output_path: Path,
        scene_idx: int,
        total_scenes: int,
    ) -> None:
        if not owns_client:
            client.generate_clip(
                image_path=image_path,
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_seconds=duration_seconds,
                seed=seed,
                timeout_seconds=timeout_seconds,
                output_path=output_path,
                on_status=lambda msg, _i=scene_idx: _emit("generating", msg, _i - 1, total_scenes),
            )
            return

        # Try active Space first, then remaining fallback Spaces on non-quota failures.
        ordered_spaces = [client.space_id] + [s for s in space_candidates if s != client.space_id]
        last_exc: Exception | None = None
        for sp_idx, space_id in enumerate(ordered_spaces):
            if client.space_id != space_id:
                _emit(
                    "generating",
                    f"Switching to fallback HF Space: {space_id}...",
                    scene_idx - 1,
                    total_scenes,
                )
                client.switch_space(space_id)
            try:
                client.generate_clip(
                    image_path=image_path,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    duration_seconds=duration_seconds,
                    seed=seed,
                    timeout_seconds=timeout_seconds,
                    max_retries=2,
                    output_path=output_path,
                    on_status=lambda msg, _i=scene_idx: _emit("generating", msg, _i - 1, total_scenes),
                )
                return
            except ZeroGPUQuotaError:
                raise
            except Exception as exc:
                last_exc = exc
                if sp_idx < len(ordered_spaces) - 1:
                    _emit(
                        "generating",
                        f"Space {space_id} failed ({exc}); trying backup Space...",
                        scene_idx - 1,
                        total_scenes,
                    )
                    continue
        assert last_exc is not None
        raise last_exc

    try:
        try:
            space_cap = client.max_clip_duration(default_max=TARGET_CLIP_DURATION_SECONDS)
        except Exception:
            space_cap = TARGET_CLIP_DURATION_SECONDS

        clip_target = (
            min(space_cap, TARGET_CLIP_DURATION_SECONDS)
            if space_cap >= 1.0
            else TARGET_CLIP_DURATION_SECONDS
        )
        base_seed = int(scene_plan.get("seed") or DEFAULT_VIDEO_SEED)
        total_scenes = len(scenes)
        for idx, scene in enumerate(scenes, start=1):
            scene_num = int(scene.get("scene_number") or idx)
            scene_dur = float(scene.get("duration_seconds") or SCENE_DURATION_SECONDS)
            current_input = _resolve_scene_input(
                prepared_input_image,
                last_frame_path,
                idx,
            )

            scene_mp4 = clips_dir / f"scene_{scene_num:02d}.mp4"
            scene_frame = frames_dir / f"last_frame_{scene_num:02d}.png"

            if resume and scene_mp4.is_file() and scene_mp4.stat().st_size > 0:
                _emit("generating", f"Reusing completed scene {idx}/{total_scenes} ({scene.get('character', '')}).", idx, total_scenes)
                extract_last_frame(scene_mp4, scene_frame)
                last_frame_path = scene_frame
                scene_mp4s.append(scene_mp4)
                record = {
                    "scene_number": scene_num,
                    "character": scene.get("character", ""),
                    "duration_seconds": scene_dur,
                    "clip_path": str(scene_mp4),
                    "last_frame_path": str(scene_frame),
                }
                clip_records.append(record)
                if on_scene_complete:
                    on_scene_complete(record)
                continue

            num_parts = max(1, round(scene_dur / max(1.0, clip_target)))
            part_dur = round(clip_target, 1)
            part_paths: list[Path] = []
            part_input = current_input

            for p_idx in range(1, num_parts + 1):
                part_mp4 = subclips_dir / f"scene_{scene_num:02d}_part_{p_idx}.mp4"
                part_frame = frames_dir / f"scene_{scene_num:02d}_part_{p_idx}.png"
                part_prompt = build_full_context_video_prompt(
                    scene_plan,
                    scene,
                    part_index=p_idx,
                    total_parts=num_parts,
                )

                if resume and part_mp4.is_file() and part_mp4.stat().st_size > 0:
                    pass
                else:
                    label = (
                        f"Generating scene {idx}/{total_scenes} ({scene.get('character', '')}) — part {p_idx}/{num_parts} ({part_dur:.1f}s)..."
                        if num_parts > 1
                        else f"Generating scene {idx}/{total_scenes} ({scene.get('character', '')}, {part_dur:.1f}s)..."
                    )
                    _emit("generating", label, idx - 1, total_scenes)
                    clip_seed = base_seed + (scene_num - 1) * 10 + p_idx
                    raw_retries = os.getenv("VIDEO_MAX_DRIFT_RETRIES", "1").strip()
                    drift_retries = max(0, int(raw_retries)) if raw_retries.isdigit() else 1
                    for attempt in range(drift_retries + 1):
                        attempt_seed = clip_seed + (attempt * 100)
                        _generate_part_with_space_fallback(
                            image_path=part_input,
                            prompt=part_prompt,
                            negative_prompt=merge_negative_prompt(scene.get("negative_prompt")),
                            duration_seconds=part_dur,
                            seed=attempt_seed,
                            output_path=part_mp4,
                            scene_idx=idx,
                            total_scenes=total_scenes,
                        )
                        extract_last_frame(part_mp4, part_frame)
                        ok, reason = _check_frame_drift(prepared_input_image, part_frame)
                        if ok:
                            break
                        if attempt < drift_retries:
                            _emit(
                                "generating",
                                f"Scene {idx} part {p_idx} failed drift guardrail ({reason}); retrying with clean reference...",
                                idx - 1,
                                total_scenes,
                            )
                            part_input = prepared_input_image
                        else:
                            _emit(
                                "generating",
                                f"Scene {idx} part {p_idx} drift warning ({reason}); resetting next segment to clean reference.",
                                idx - 1,
                                total_scenes,
                            )

                if not part_frame.is_file():
                    extract_last_frame(part_mp4, part_frame)
                ok_next, _ = _check_frame_drift(prepared_input_image, part_frame)
                part_input = part_frame if ok_next else prepared_input_image
                part_paths.append(part_mp4)

            if len(part_paths) == 1:
                shutil.copy2(part_paths[0], scene_mp4)
            else:
                stitch_videos(part_paths, scene_mp4, trim_boundary_frame=trim_boundary_frame)

            extract_last_frame(scene_mp4, scene_frame)
            last_frame_path = scene_frame
            scene_mp4s.append(scene_mp4)
            cumulative_path: str | None = None
            if len(scene_mp4s) >= 2:
                cum_mp4 = clips_dir / f"cumulative_{scene_num:02d}.mp4"
                try:
                    if not (resume and cum_mp4.is_file() and cum_mp4.stat().st_size > 0):
                        stitch_videos(scene_mp4s, cum_mp4, trim_boundary_frame=trim_boundary_frame)
                    cumulative_path = str(cum_mp4)
                except Exception:
                    cumulative_path = None
            record = {
                "scene_number": scene_num,
                "character": scene.get("character", ""),
                "duration_seconds": scene_dur,
                "clip_path": str(scene_mp4),
                "cumulative_path": cumulative_path,
                "last_frame_path": str(scene_frame),
            }
            clip_records.append(record)
            if on_scene_complete:
                on_scene_complete(record)
            _emit("generating", f"Completed scene {idx}/{total_scenes} ({int(scene_dur)}s).", idx, total_scenes)

        _emit("stitching", "Stitching all generated visual scenes...", total_scenes, total_scenes)
        final_mp4 = stitch_videos(
            scene_mp4s,
            out_root / "final_video.mp4",
            trim_boundary_frame=trim_boundary_frame,
        )
        return {
            "output_dir": str(out_root),
            "space_id": client.space_id,
            "final_video_path": str(final_mp4),
            "scenes": clip_records,
        }
    finally:
        if owns_client:
            client.close()
