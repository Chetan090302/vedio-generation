"""ZeroGPU lip-sync and audio-driven talking character clients."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

from gradio_client import Client, handle_file

from config import get_hf_tokens
from gradio_helpers import (
    execute_with_hf_token_rotation,
    extract_video_path,
    run_with_zerogpu_retries,
)

DEFAULT_OMNIAVATAR_SPACE = "alexnasa/OmniAvatar"
DEFAULT_LATENTSYNC_SPACE = "fffiloni/LatentSync"
OMNIAVATAR_MAX_AUDIO_SECONDS = 4.8


class _RotatingGradioClientBase:
    """Shared Gradio Space client wrapper that rotates through HF_TOKENS on quota errors."""

    def __init__(
        self,
        space_id: str,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        self.space_id = space_id
        self.hf_tokens = get_hf_tokens(hf_token)
        self._active_token: str | None = self.hf_tokens[0] if self.hf_tokens else None
        self.download_dir = str(download_dir) if download_dir else None
        self._client_factory = client_factory
        self._client: Any | None = None

    @property
    def hf_token(self) -> str | None:
        return self._active_token

    def connect(self, token: str | None = None) -> None:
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

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None


class OmniAvatarClient(_RotatingGradioClientBase):
    """Audio-driven talking character generator (`alexnasa/OmniAvatar` on ZeroGPU)."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        super().__init__(
            space_id or os.getenv("HF_OMNIAVATAR_SPACE", DEFAULT_OMNIAVATAR_SPACE),
            hf_token=hf_token,
            download_dir=download_dir,
            client_factory=client_factory,
        )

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
        on_status: Callable[[str], None] | None = None,
    ) -> Path:
        """Generate a lip-synced talking character clip from image + speech WAV."""
        img = Path(image_path)
        aud = Path(audio_path)
        if not img.is_file():
            raise FileNotFoundError(f"Character frame not found: {img}")
        if not aud.is_file():
            raise FileNotFoundError(f"Dialogue audio not found: {aud}")

        def _for_token(tok: str | None) -> Path:
            self.connect(token=tok)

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

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name="OmniAvatar talking clip generation",
            on_status=on_status,
        )


class LatentSyncClient(_RotatingGradioClientBase):
    """Video-to-video lip-sync client (`fffiloni/LatentSync` on ZeroGPU)."""

    def __init__(
        self,
        space_id: str | None = None,
        *,
        hf_token: str | None = None,
        download_dir: str | Path | None = None,
        client_factory: Callable[..., Any] = Client,
    ) -> None:
        super().__init__(
            space_id or os.getenv("HF_LATENTSYNC_SPACE", DEFAULT_LATENTSYNC_SPACE),
            hf_token=hf_token,
            download_dir=download_dir,
            client_factory=client_factory,
        )

    def lipsync_clip(
        self,
        *,
        video_path: str | Path,
        audio_path: str | Path,
        output_path: str | Path,
        timeout_seconds: float = 360.0,
        max_retries: int = 3,
        on_status: Callable[[str], None] | None = None,
    ) -> Path:
        """Synchronize visible speaker lips in `video_path` to `audio_path`."""
        vid = Path(video_path)
        aud = Path(audio_path)
        if not vid.is_file():
            raise FileNotFoundError(f"Base video clip not found: {vid}")
        if not aud.is_file():
            raise FileNotFoundError(f"Dialogue audio not found: {aud}")

        def _for_token(tok: str | None) -> Path:
            self.connect(token=tok)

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

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name="LatentSync video lip-sync",
            on_status=on_status,
        )
