"""ZeroGPU lip-sync and audio-driven talking character clients."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

from gradio_client import Client, handle_file

from config import get_hf_token
from gradio_helpers import extract_video_path, run_with_zerogpu_retries

DEFAULT_OMNIAVATAR_SPACE = "alexnasa/OmniAvatar"
DEFAULT_LATENTSYNC_SPACE = "fffiloni/LatentSync"
OMNIAVATAR_MAX_AUDIO_SECONDS = 4.8


class OmniAvatarClient:
    """Audio-driven talking character generator (`alexnasa/OmniAvatar` on ZeroGPU)."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        self.space_id = space_id or os.getenv(
            "HF_OMNIAVATAR_SPACE", DEFAULT_OMNIAVATAR_SPACE
        )
        self.hf_token = get_hf_token(hf_token)
        self.download_dir = str(download_dir) if download_dir else None
        self._client_factory = client_factory
        self._client: Any | None = None

    def connect(self) -> None:
        if self._client is None:
            kwargs: dict[str, Any] = {}
            if self.hf_token:
                kwargs["token"] = self.hf_token
            if self.download_dir:
                kwargs["download_files"] = self.download_dir
            self._client = self._client_factory(self.space_id, **kwargs)

    def generate_talking_clip(
        self,
        *,
        image_path: str | Path,
        audio_path: str | Path,
        prompt: str,
        output_path: str | Path,
        num_steps: int = 4,
        timeout_seconds: float = 360.0,
        max_retries: int = 3,
    ) -> Path:
        """Generate a lip-synced talking character clip from image + speech WAV."""
        self.connect()
        img = Path(image_path)
        aud = Path(audio_path)
        if not img.is_file():
            raise FileNotFoundError(f"Character frame not found: {img}")
        if not aud.is_file():
            raise FileNotFoundError(f"Dialogue audio not found: {aud}")

        def _invoke() -> Path:
            job = self._client.submit(
                image_path=handle_file(str(img)),
                audio_path=handle_file(str(aud)),
                text=prompt,
                num_steps=int(num_steps),
                api_name="/infer_scene",
            )
            result = job.result(timeout=timeout_seconds)
            downloaded = extract_video_path(result)
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, out)
            return out

        return run_with_zerogpu_retries(
            _invoke,
            max_retries=max_retries,
            operation_name="OmniAvatar talking clip generation",
        )

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


class LatentSyncClient:
    """Video-to-video lip-sync client (`fffiloni/LatentSync` on ZeroGPU)."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        self.space_id = space_id or os.getenv(
            "HF_LATENTSYNC_SPACE", DEFAULT_LATENTSYNC_SPACE
        )
        self.hf_token = get_hf_token(hf_token)
        self.download_dir = str(download_dir) if download_dir else None
        self._client_factory = client_factory
        self._client: Any | None = None

    def connect(self) -> None:
        if self._client is None:
            kwargs: dict[str, Any] = {}
            if self.hf_token:
                kwargs["token"] = self.hf_token
            if self.download_dir:
                kwargs["download_files"] = self.download_dir
            self._client = self._client_factory(self.space_id, **kwargs)

    def lipsync_clip(
        self,
        *,
        video_path: str | Path,
        audio_path: str | Path,
        output_path: str | Path,
        timeout_seconds: float = 360.0,
        max_retries: int = 3,
    ) -> Path:
        """Synchronize visible speaker lips in `video_path` to `audio_path`."""
        self.connect()
        vid = Path(video_path)
        aud = Path(audio_path)
        if not vid.is_file():
            raise FileNotFoundError(f"Base video clip not found: {vid}")
        if not aud.is_file():
            raise FileNotFoundError(f"Dialogue audio not found: {aud}")

        def _invoke() -> Path:
            job = self._client.submit(
                input_video_path=handle_file(str(vid)),
                input_audio_path=handle_file(str(aud)),
                api_name="/generate_lip_sync_video",
            )
            result = job.result(timeout=timeout_seconds)
            downloaded = extract_video_path(result)
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, out)
            return out

        return run_with_zerogpu_retries(
            _invoke,
            max_retries=max_retries,
            operation_name="LatentSync video lip-sync",
        )

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
