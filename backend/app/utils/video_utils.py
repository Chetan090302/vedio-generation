"""Video and image utility helpers for sequential I2V frame chaining."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

import imageio_ffmpeg
from PIL import Image, ImageOps


def prepare_input_image(
    source_path: str | Path,
    output_path: str | Path,
    *,
    max_dimension: int = 1280,
    align_multiple: int = 16,
) -> Path:
    """Normalize an image to RGB PNG with dimensions aligned for video diffusion models."""
    src = Path(source_path)
    dst = Path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size

        if max(width, height) > max_dimension:
            scale = max_dimension / float(max(width, height))
            width = int(round(width * scale))
            height = int(round(height * scale))

        if align_multiple > 1:
            width = max(align_multiple, (width // align_multiple) * align_multiple)
            height = max(align_multiple, (height // align_multiple) * align_multiple)

        if (width, height) != img.size:
            img = img.resize((width, height), Image.Resampling.LANCZOS)

        img.save(dst, format="PNG")

    return dst


def make_multi_character_frame(
    source_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    blend_px: int = 48,
) -> Path:
    """Compose 2+ character portraits side-by-side into a seamless cinematic reference frame.

    Used whenever a scene puts multiple static characters together in the same frame so the
    Image-to-Video model preserves every character's exact likeness from frame 0.
    """
    paths = [Path(p) for p in source_paths]
    if not paths:
        raise ValueError("source_paths cannot be empty.")
    if len(paths) == 1:
        return prepare_input_image(paths[0], output_path, max_dimension=max(width, height))

    width = max(320, (width // 16) * 16)
    height = max(240, (height // 16) * 16)
    count = len(paths)
    panel_w = width // count
    half_blend = max(4, min(blend_px // 2, panel_w // 6))

    canvas = Image.new("RGB", (width, height), (28, 22, 16))
    for idx, src in enumerate(paths):
        if not src.is_file():
            raise FileNotFoundError(f"Character image not found: {src}")
        is_last = idx == count - 1
        slot_w = width - idx * panel_w if is_last else panel_w
        # Extend internal edges slightly so feathered alpha blending has no gap.
        draw_x = max(0, idx * panel_w - (half_blend if idx > 0 else 0))
        extra_left = idx * panel_w - draw_x
        extra_right = half_blend if not is_last else 0
        target_w = slot_w + extra_left + extra_right

        with Image.open(src) as img:
            panel = ImageOps.exif_transpose(img).convert("RGB")
            panel = ImageOps.fit(
                panel,
                (target_w, height),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.25),
            )

        mask = Image.new("L", (target_w, height), 255)
        if idx > 0:
            # Smooth horizontal fade-in on left boundary to avoid harsh split-screen seam.
            px = mask.load()
            for x in range(min(half_blend * 2, target_w)):
                alpha = int(255 * (x / float(max(1, half_blend * 2))))
                for y in range(height):
                    px[x, y] = alpha

        canvas.paste(panel, (draw_x, 0), mask)

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="PNG")
    return dst


def extract_last_frame(
    video_path: str | Path,
    output_image_path: str | Path,
) -> Path:
    """Decode a video and save its exact final frame as an RGB PNG."""
    src = Path(video_path)
    dst = Path(output_image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    reader = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    try:
        meta = next(reader)
        width, height = meta["size"]
        last_frame_bytes: bytes | None = None
        for frame_bytes in reader:
            last_frame_bytes = frame_bytes
    finally:
        reader.close()

    if last_frame_bytes is None:
        raise RuntimeError(f"Video contains no readable frames: {src}")

    img = Image.frombytes("RGB", (width, height), last_frame_bytes)
    img.save(dst, format="PNG")
    return dst


def stitch_videos(
    clip_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    trim_boundary_frame: bool = True,
) -> Path:
    """Concatenate sequential video clips into a single seamless MP4.

    When ``trim_boundary_frame`` is True, frame 0 of each clip after clip 1 is
    skipped (when the clip has >1 frame) because clip k starts from clip k-1's
    final frame, preventing a 1-frame freeze at every splice point.
    """
    paths = [Path(p) for p in clip_paths]
    if not paths:
        raise ValueError("clip_paths cannot be empty.")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Clip not found for stitching: {p}")

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if len(paths) == 1:
        shutil.copy2(paths[0], dst)
        return dst

    first_reader = imageio_ffmpeg.read_frames(str(paths[0]), pix_fmt="rgb24")
    try:
        first_meta = next(first_reader)
        target_w, target_h = first_meta["size"]
        # H.264 yuv420p requires even dimensions.
        target_w -= target_w % 2
        target_h -= target_h % 2
        target_size = (target_w, target_h)
        fps = float(first_meta.get("fps") or 0) or 16.0

        writer = imageio_ffmpeg.write_frames(
            str(dst),
            size=target_size,
            fps=fps,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=9,
            output_params=["-crf", "16", "-preset", "medium"],
        )
        writer.send(None)
    except Exception:
        first_reader.close()
        raise

    try:
        _write_clip_frames(
            writer=writer,
            reader=first_reader,
            src_size=tuple(first_meta["size"]),
            target_size=target_size,
            skip_first_frame=False,
        )
        for clip_path in paths[1:]:
            reader = imageio_ffmpeg.read_frames(str(clip_path), pix_fmt="rgb24")
            try:
                meta = next(reader)
                _write_clip_frames(
                    writer=writer,
                    reader=reader,
                    src_size=tuple(meta["size"]),
                    target_size=target_size,
                    skip_first_frame=trim_boundary_frame,
                )
            finally:
                reader.close()
    finally:
        first_reader.close()
        writer.close()

    return dst


def _write_clip_frames(
    *,
    writer,
    reader,
    src_size: tuple[int, int],
    target_size: tuple[int, int],
    skip_first_frame: bool,
) -> None:
    """Stream frames from an imageio-ffmpeg reader into a writer, handling resizes."""
    needs_resize = src_size != target_size

    def _encode_frame(raw: bytes) -> bytes:
        if not needs_resize:
            return raw
        img = Image.frombytes("RGB", src_size, raw).resize(
            target_size, Image.Resampling.LANCZOS
        )
        return img.tobytes()

    if not skip_first_frame:
        for frame_bytes in reader:
            writer.send(_encode_frame(frame_bytes))
        return

    # Only skip frame 0 if there is at least a second frame in this clip.
    first_frame: bytes | None = None
    wrote_any_after_skip = False
    for idx, frame_bytes in enumerate(reader):
        if idx == 0:
            first_frame = frame_bytes
            continue
        wrote_any_after_skip = True
        writer.send(_encode_frame(frame_bytes))

    if not wrote_any_after_skip and first_frame is not None:
        writer.send(_encode_frame(first_frame))


def smooth_video_fps(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_fps: float = 16.0,
) -> Path:
    """Re-encode a silent 3D video at clean target FPS without ghost-blending frames."""
    import subprocess

    src = Path(input_path)
    dst = Path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-vf",
            f"fps={target_fps:g}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return dst
