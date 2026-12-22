"""Quick diagnostic helper to check .env keys and inspect ZeroGPU Space APIs."""

from __future__ import annotations

import os

from config import get_hf_token, get_openai_api_key, load_repo_env
from lipsync_generator import DEFAULT_LATENTSYNC_SPACE, DEFAULT_OMNIAVATAR_SPACE
from video_generator import DEFAULT_VIDEO_SPACE, ZeroGPUVideoClient


def main() -> None:
    load_repo_env()
    has_hf = bool(get_hf_token())
    try:
        has_openai = bool(get_openai_api_key())
    except ValueError:
        has_openai = False
    print(f"HF_TOKEN configured: {has_hf}")
    print(f"OPENAI_KEY configured: {has_openai}")

    space_id = os.getenv("HF_VIDEO_SPACE", DEFAULT_VIDEO_SPACE)
    print(f"Inspecting I2V Space: {space_id}")
    print(f"Lip-sync Spaces configured: OmniAvatar={DEFAULT_OMNIAVATAR_SPACE}, LatentSync={DEFAULT_LATENTSYNC_SPACE}")
    client = ZeroGPUVideoClient(space_id=space_id)
    try:
        mapping = client.connect()
        print("Detected I2V mapping:", mapping)
        assert client._client is not None
        client._client.view_api()
    finally:
        client.close()


if __name__ == "__main__":
    main()
