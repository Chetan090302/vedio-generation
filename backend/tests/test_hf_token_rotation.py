"""Tests for HF_TOKENS list parsing and automatic quota rotation across HF clients."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

import config
from gradio_helpers import (
    ZeroGPUQuotaError,
    clear_exhausted_hf_tokens,
    execute_with_hf_token_rotation,
    mask_hf_token,
)
from lipsync_generator import OmniAvatarClient
from video_generator import ZeroGPUVideoClient


@pytest.fixture(autouse=True)
def _reset_exhausted_tokens() -> None:
    clear_exhausted_hf_tokens()
    yield
    clear_exhausted_hf_tokens()


def test_parse_hf_tokens_formats_and_deduplication(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config._parse_token_list('["hf_aaa", "hf_bbb"]') == ["hf_aaa", "hf_bbb"]
    assert config._parse_token_list("['hf_ccc', 'hf_ddd']") == ["hf_ccc", "hf_ddd"]
    assert config._parse_token_list("hf_1, hf_2 , hf_3") == ["hf_1", "hf_2", "hf_3"]
    assert config._parse_token_list("hf_x;hf_y") == ["hf_x", "hf_y"]

    monkeypatch.setattr(config, "load_repo_env", lambda: None)
    monkeypatch.setenv("HF_TOKENS", '["hf_first", "hf_second"]')
    monkeypatch.setenv("HF_TOKEN", "hf_second")
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    assert config.get_hf_tokens() == ["hf_first", "hf_second"]
    assert config.get_hf_token() == "hf_first"
    assert "first" not in mask_hf_token("hf_first_secret_1234")


def test_omniavatar_rotates_to_next_hf_token_on_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "load_repo_env", lambda: None)
    monkeypatch.setenv("HF_TOKENS", "hf_exhausted_1111,hf_healthy_2222")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    img = tmp_path / "char.png"
    aud = tmp_path / "line.wav"
    Image.new("RGB", (32, 32), color=(120, 120, 120)).save(img)
    aud.write_bytes(b"RIFF")

    fake_mp4 = tmp_path / "generated.mp4"
    fake_mp4.write_bytes(b"mp4bytes")

    seen_tokens: list[str | None] = []

    class FakeClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.tok = kwargs.get("token")
            seen_tokens.append(self.tok)

        def submit(self, **kwargs: Any) -> Any:
            if self.tok == "hf_exhausted_1111":
                return SimpleNamespace(
                    result=lambda timeout=None: (_ for _ in ()).throw(
                        RuntimeError("You have exceeded your ZeroGPU quota")
                    )
                )
            return SimpleNamespace(result=lambda timeout=None: str(fake_mp4))

        def close(self) -> None:
            pass

    client = OmniAvatarClient(client_factory=FakeClient)
    out = client.generate_talking_clip(
        image_path=img,
        audio_path=aud,
        prompt="Speak warmly",
        output_path=tmp_path / "out.mp4",
    )
    assert out.is_file()
    assert seen_tokens == ["hf_exhausted_1111", "hf_healthy_2222"]


def test_zerogpu_video_client_rotates_and_fails_when_all_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "load_repo_env", lambda: None)
    monkeypatch.setenv("HF_TOKENS", '["hf_a_1111", "hf_b_2222"]')
    monkeypatch.delenv("HF_TOKEN", raising=False)

    img = tmp_path / "hero.png"
    Image.new("RGB", (32, 32), color=(100, 100, 100)).save(img)

    seen_tokens: list[str | None] = []

    class AlwaysQuotaClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.config = None
            seen_tokens.append(kwargs.get("token"))

        def view_api(self, print_info: bool = True, return_format: str | None = None) -> dict[str, Any]:
            return {
                "named_endpoints": {
                    "/generate_video": {
                        "parameters": [
                            {"parameter_name": "input_image", "component": "Image"},
                            {"parameter_name": "prompt", "component": "Textbox"},
                        ],
                        "returns": [{"component": "Video"}],
                    }
                }
            }

        def submit(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                result=lambda timeout=None: (_ for _ in ()).throw(
                    RuntimeError("GPU quota exceeded")
                )
            )

        def close(self) -> None:
            pass

    client = ZeroGPUVideoClient(client_factory=AlwaysQuotaClient)
    with pytest.raises(ZeroGPUQuotaError, match="all 2 Hugging Face tokens exhausted"):
        client.generate_clip(image_path=img, prompt="Walk", output_path=tmp_path / "out.mp4")

    assert seen_tokens == ["hf_a_1111", "hf_b_2222"]


def test_execute_with_hf_token_rotation_skips_cooled_down_token() -> None:
    attempts: list[str | None] = []

    def _run(tok: str | None) -> str:
        attempts.append(tok)
        if tok == "tok_one_1111":
            raise ZeroGPUQuotaError("quota hit")
        return f"ok:{tok}"

    assert execute_with_hf_token_rotation(["tok_one_1111", "tok_two_2222"], _run) == "ok:tok_two_2222"
    assert attempts == ["tok_one_1111", "tok_two_2222"]

    attempts.clear()
    # Second call should go straight to tok_two_2222 without wasting a call on tok_one_1111
    assert execute_with_hf_token_rotation(["tok_one_1111", "tok_two_2222"], _run) == "ok:tok_two_2222"
    assert attempts == ["tok_two_2222"]


def test_gender_matched_voice_selection() -> None:
    from character_generator import _infer_character_gender, _pick_gender_matched_voice
    from prompts import FEMALE_TTS_VOICES, MALE_TTS_VOICES

    male_entry = {"name": "Captain Arjun", "gender": "male", "role": "Lighthouse keeper"}
    female_entry = {"name": "Dr. Elena Rao", "gender": "female", "role": "Archaeologist"}

    used: set[str] = set()
    # Even if LLM mistakenly asks for female 'marin' for male Captain Arjun, it gets a male voice!
    arjun_voice = _pick_gender_matched_voice("marin", _infer_character_gender(male_entry), used, 1)
    assert arjun_voice in MALE_TTS_VOICES
    used.add(arjun_voice)

    # Even if LLM mistakenly asks for male 'onyx' for female Dr. Elena Rao, she gets a female voice!
    elena_voice = _pick_gender_matched_voice("onyx", _infer_character_gender(female_entry), used, 2)
    assert elena_voice in FEMALE_TTS_VOICES


def test_read_hf_tokens_from_env_file_handles_bom_and_multiline(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '\ufeffHF_TOKENS=[\n  "hf_first_1111",\n  "hf_second_2222",\n]\nHF_TOKEN=hf_third_3333\n',
        encoding="utf-8",
    )
    assert config._read_hf_tokens_from_env_file(env_file) == [
        "hf_first_1111",
        "hf_second_2222",
        "hf_third_3333",
    ]
