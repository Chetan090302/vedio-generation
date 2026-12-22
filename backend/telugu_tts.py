"""Hugging Face Telugu Text-to-Speech (TTS) client with multi-Space & Inference Router fallback."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import imageio_ffmpeg
from gradio_client import Client

from config import get_hf_tokens
from gradio_helpers import (
    ZeroGPUQuotaError,
    execute_with_hf_token_rotation,
    extract_audio_path,
    run_with_zerogpu_retries,
)
from prompts import normalize_language

OPENAI_VOICE_MODEL_REALTIME_MINI = "openai:gpt-realtime-2.1-mini"
OPENAI_VOICE_MODEL_REALTIME = "openai:gpt-realtime-2.1"
OPENAI_VOICE_MODEL_LIVE = "openai:gpt-live-1.2"
OPENAI_VOICE_MODEL_AUDIO = "openai:gpt-audio-1.5"

DEFAULT_OPENAI_VOICE_MODEL = OPENAI_VOICE_MODEL_REALTIME_MINI
TELUGU_OPENAI_TTS_MODEL = DEFAULT_OPENAI_VOICE_MODEL
DEFAULT_TELUGU_TTS_MODEL = DEFAULT_OPENAI_VOICE_MODEL

TELUGU_TTS_SPACE_PARLER = "ai4bharat/indic-parler-tts"
TELUGU_TTS_SPACE_HIMA = "Prahaladha/hima-tts-nano-te"
TELUGU_TTS_SPACE_SVAR = "copycat1/svar-telugu-tts-demo"
TELUGU_TTS_INFERENCE_MMS = "facebook/mms-tts-tel"

AVAILABLE_OPENAI_VOICE_MODELS = (
    {
        "id": OPENAI_VOICE_MODEL_REALTIME_MINI,
        "label": "OpenAI GPT-Realtime 2.1 Mini (Recommended Latest Voice)",
    },
    {
        "id": OPENAI_VOICE_MODEL_REALTIME,
        "label": "OpenAI GPT-Realtime 2.1 (Flagship Reasoning Voice)",
    },
    {
        "id": OPENAI_VOICE_MODEL_LIVE,
        "label": "OpenAI GPT-Live 1.2 (ChatGPT Full-Duplex Live Voice)",
    },
    {
        "id": OPENAI_VOICE_MODEL_AUDIO,
        "label": "OpenAI GPT-Audio 1.5 (Fast REST Chat Audio)",
    },
)

AVAILABLE_TELUGU_TTS_MODELS = (
    *AVAILABLE_OPENAI_VOICE_MODELS,
    {
        "id": "auto",
        "label": "Hugging Face Auto (Indic Parler-TTS -> Hima Telugu -> Svar -> Meta MMS)",
    },
    {
        "id": TELUGU_TTS_SPACE_PARLER,
        "label": "HF Space: AI4Bharat Indic Parler-TTS (Lalitha / Prakash / Kiran)",
    },
    {
        "id": TELUGU_TTS_SPACE_HIMA,
        "label": "HF Space: Hima TTS Nano Telugu (Bhavana / Srinivas / Karthik)",
    },
    {
        "id": TELUGU_TTS_SPACE_SVAR,
        "label": "HF Space: Svar Telugu TTS Demo (Male / Female)",
    },
    {
        "id": TELUGU_TTS_INFERENCE_MMS,
        "label": "HF Inference: Meta MMS-TTS Telugu",
    },
)

FEMALE_CAST_VOICES = {"marin", "coral", "nova", "shimmer", "sage", "alloy"}
PARLER_TELUGU_SPEAKERS = {
    "marin": "Lalitha",
    "coral": "Lalitha",
    "nova": "Lalitha",
    "shimmer": "Lalitha",
    "sage": "Lalitha",
    "alloy": "Lalitha",
    "cedar": "Prakash",
    "onyx": "Prakash",
    "ash": "Prakash",
    "echo": "Kiran",
    "fable": "Kiran",
    "verse": "Kiran",
    "ballad": "Kiran",
}
HIMA_TELUGU_VOICES = {
    "marin": "Bhavana",
    "coral": "Bhavana",
    "nova": "Lakshmi",
    "shimmer": "Sravani",
    "sage": "Bhavana",
    "alloy": "Lakshmi",
    "cedar": "Srinivas",
    "onyx": "Srinivas",
    "ash": "Srinivas",
    "echo": "Karthik",
    "fable": "Pranay",
    "verse": "Karthik",
    "ballad": "Pranay",
}


def _telugu_voice_profile(voice: str, style_note: str = "") -> dict[str, str]:
    v = str(voice or "ash").strip().lower()
    is_female = v in FEMALE_CAST_VOICES
    parler_speaker = PARLER_TELUGU_SPEAKERS.get(v, "Lalitha" if is_female else "Prakash")
    hima_voice = HIMA_TELUGU_VOICES.get(v, "Bhavana" if is_female else "Srinivas")
    svar_gender = "Female" if is_female else "Male"

    clean_style = style_note.strip()
    if clean_style:
        description = (
            f"{parler_speaker} speaks clearly in Telugu with a {clean_style} tone at a steady natural pace. "
            "The recording is very high quality with no background noise and very clear audio."
        )
    else:
        description = (
            f"{parler_speaker} speaks clearly in Telugu with a natural, expressive tone at a steady pace. "
            "The recording is very high quality with no background noise and very clear audio."
        )
    return {
        "parler_speaker": parler_speaker,
        "parler_description": description,
        "hima_voice": hima_voice,
        "svar_gender": svar_gender,
    }


def _convert_audio_to_wav(src_audio: Path, dst_wav: Path) -> Path:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_audio),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio conversion failed: {proc.stderr.strip()}")
    return dst_wav


def _pick_endpoint_and_kwargs(
    api_info: dict[str, Any],
    *,
    text: str,
    profile: dict[str, str],
) -> tuple[str | int, dict[str, Any] | None, list[Any]]:
    """Inspect Gradio view_api metadata to bind Telugu TTS text/description/voice params."""
    named = api_info.get("named_endpoints") or {}
    unnamed = api_info.get("unnamed_endpoints") or {}

    chosen_key: str | int | None = None
    chosen_spec: dict[str, Any] | None = None

    for ep_name, ep_spec in named.items():
        returns = ep_spec.get("returns") or []
        if any(str(r.get("component") or "").lower() == "audio" for r in returns):
            chosen_key = ep_name
            chosen_spec = ep_spec
            break

    if chosen_spec is None and named:
        for preferred in ("/predict", "/synthesize", "/generate", "/generate_audio", "/tts"):
            if preferred in named:
                chosen_key = preferred
                chosen_spec = named[preferred]
                break
        if chosen_spec is None:
            chosen_key, chosen_spec = next(iter(named.items()))

    if chosen_spec is None and unnamed:
        chosen_key, chosen_spec = next(iter(unnamed.items()))

    if chosen_spec is None or chosen_key is None:
        raise RuntimeError("Target Hugging Face Telugu TTS Space exposes no API endpoints.")

    params = chosen_spec.get("parameters") or []
    kwargs: dict[str, Any] = {}
    positional: list[Any] = []
    all_keys_named = True

    text_assigned = False
    desc_assigned = False

    def _pick_choice(param: dict[str, Any], candidates: list[str], fallback: Any) -> Any:
        raw_choices = (
            param.get("python_type", {}).get("enum")
            or param.get("choices")
            or []
        )
        if not raw_choices:
            return fallback
        normalized_choices: list[str] = []
        for item in raw_choices:
            if isinstance(item, (list, tuple)) and item:
                normalized_choices.append(str(item[0]))
            else:
                normalized_choices.append(str(item))
        lower_map = {c.lower(): c for c in normalized_choices}
        for cand in candidates:
            if cand.lower() in lower_map:
                return lower_map[cand.lower()]
        for cand in candidates:
            for lc, orig in lower_map.items():
                if cand.lower() in lc:
                    return orig
        return normalized_choices[0]

    for p in params:
        param_name = p.get("parameter_name")
        label = str(param_name or p.get("label") or "")
        low = label.lower()
        comp = str(p.get("component") or "").lower()

        if any(tok in low for tok in ("desc", "caption", "style", "instruct")):
            val = profile["parler_description"]
            desc_assigned = True
        elif "lang" in low:
            val = _pick_choice(p, ["telugu", "te", "tel", "te-in"], "Telugu")
        elif any(tok in low for tok in ("voice", "speaker", "gender")):
            val = _pick_choice(
                p,
                [
                    profile["hima_voice"],
                    profile["parler_speaker"],
                    profile["svar_gender"],
                ],
                profile["hima_voice"],
            )
        elif not text_assigned and (
            comp in {"textbox", "text", ""}
            or any(tok in low for tok in ("text", "input", "prompt", "sentence"))
        ):
            val = text
            text_assigned = True
        elif not desc_assigned and comp in {"textbox", "text"} and len(params) >= 2:
            val = profile["parler_description"]
            desc_assigned = True
        elif p.get("parameter_has_default"):
            val = p.get("parameter_default")
        elif comp in {"dropdown", "radio"}:
            val = _pick_choice(p, [profile["hima_voice"], "Telugu"], "")
        else:
            val = None

        if val is not None:
            positional.append(val)
            if param_name:
                kwargs[str(param_name)] = val
            else:
                all_keys_named = False
        elif p.get("parameter_has_default"):
            default_v = p.get("parameter_default")
            positional.append(default_v)
            if param_name:
                kwargs[str(param_name)] = default_v
            else:
                all_keys_named = False

    if not text_assigned and params:
        first_key = params[0].get("parameter_name")
        if first_key:
            kwargs[str(first_key)] = text
        if positional:
            positional[0] = text
        else:
            positional.append(text)

    return chosen_key, (kwargs if all_keys_named else None), positional


class HuggingFaceTeluguTTSClient:
    """Resilient client generating Telugu speech WAVs via Hugging Face Spaces & Inference API."""

    def __init__(
        self,
        *,
        hf_token: str | None = None,
        client_factory: Callable[..., Any] = Client,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.hf_tokens = get_hf_tokens(hf_token)
        self._client_factory = client_factory
        self.timeout_seconds = float(timeout_seconds)
        self._clients: dict[tuple[str, str | None], Any] = {}

    @property
    def hf_token(self) -> str | None:
        return self.hf_tokens[0] if self.hf_tokens else None

    def _get_space_client(self, space_id: str, download_dir: Path, token: str | None) -> Any:
        key = (space_id, token)
        if key not in self._clients:
            kwargs: dict[str, Any] = {"download_files": str(download_dir)}
            if token:
                kwargs["token"] = token
            self._clients[key] = self._client_factory(space_id, **kwargs)
        return self._clients[key]

    def _synthesize_via_space(
        self,
        *,
        space_id: str,
        text: str,
        voice: str,
        style_note: str,
        output_wav_path: Path,
    ) -> Path:
        def _for_token(tok: str | None) -> Path:
            client = self._get_space_client(space_id, output_wav_path.parent, tok)
            api_info = client.view_api(print_info=False, return_format="dict")
            profile = _telugu_voice_profile(voice, style_note)
            ep_key, kwargs, positional = _pick_endpoint_and_kwargs(
                api_info,
                text=text,
                profile=profile,
            )

            def _invoke() -> Path:
                if kwargs is not None:
                    submit_kwargs = dict(kwargs)
                    if isinstance(ep_key, str):
                        submit_kwargs["api_name"] = ep_key
                    else:
                        submit_kwargs["fn_index"] = ep_key
                    job = client.submit(**submit_kwargs)
                else:
                    submit_kwargs = (
                        {"api_name": ep_key} if isinstance(ep_key, str) else {"fn_index": ep_key}
                    )
                    job = client.submit(*positional, **submit_kwargs)

                result = job.result(timeout=self.timeout_seconds)
                raw_audio_path = extract_audio_path(result)
                if not raw_audio_path.is_file():
                    raise RuntimeError(f"HF Space did not return a readable audio file: {raw_audio_path}")
                return _convert_audio_to_wav(raw_audio_path, output_wav_path)

            return run_with_zerogpu_retries(
                _invoke,
                max_retries=2,
                operation_name=f"Hugging Face Telugu TTS ({space_id})",
            )

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name=f"Hugging Face Telugu TTS ({space_id})",
        )

    def _synthesize_via_inference_api(
        self,
        *,
        model_id: str,
        text: str,
        output_wav_path: Path,
    ) -> Path:
        url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
        payload = json.dumps({"inputs": text}).encode("utf-8")

        def _for_token(tok: str | None) -> Path:
            headers = {"Content-Type": "application/json"}
            if tok:
                headers["Authorization"] = f"Bearer {tok}"

            last_err: Exception | None = None
            for attempt in range(3):
                req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                        content_type = str(resp.headers.get("Content-Type") or "").lower()
                        body = resp.read()
                    if "application/json" in content_type:
                        parsed = json.loads(body.decode("utf-8"))
                        if isinstance(parsed, dict) and parsed.get("error"):
                            raise RuntimeError(str(parsed["error"]))
                        b64_audio = (
                            parsed.get("audio")
                            if isinstance(parsed, dict)
                            else (parsed[0].get("audio") if isinstance(parsed, list) and parsed else None)
                        )
                        if not b64_audio:
                            raise RuntimeError(f"Unexpected JSON payload from HF inference: {parsed!r}")
                        audio_bytes = base64.b64decode(b64_audio)
                        ext = ".flac"
                    else:
                        audio_bytes = body
                        ext = ".flac" if "flac" in content_type else (".wav" if "wav" in content_type else ".bin")

                    raw_tmp = output_wav_path.with_suffix(f".hf_raw{ext}")
                    raw_tmp.parent.mkdir(parents=True, exist_ok=True)
                    raw_tmp.write_bytes(audio_bytes)
                    try:
                        return _convert_audio_to_wav(raw_tmp, output_wav_path)
                    finally:
                        if raw_tmp.exists():
                            raw_tmp.unlink()
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    if exc.code in {402, 429}:
                        raise ZeroGPUQuotaError(f"HTTP {exc.code}: {err_body}") from exc
                    last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
                    if exc.code == 503 and attempt < 2:
                        time.sleep(6)
                        continue
                    raise last_err from exc
                except Exception as exc:
                    last_err = exc
                    if attempt < 2:
                        time.sleep(3)
                        continue
                    raise

            raise RuntimeError(f"Hugging Face Inference TTS failed: {last_err}")

        return execute_with_hf_token_rotation(
            self.hf_tokens,
            _for_token,
            operation_name=f"Hugging Face Inference TTS ({model_id})",
        )

    def synthesize(
        self,
        *,
        text: str,
        output_wav_path: str | Path,
        voice: str = "ash",
        style_note: str = "",
        preferred_model: str | None = None,
    ) -> tuple[Path, str]:
        """Synthesize Telugu speech to a 48kHz WAV and return (wav_path, used_backend_id)."""
        out_path = Path(output_wav_path)
        selected = (
            preferred_model
            or os.getenv("HF_TELUGU_TTS_MODEL")
            or DEFAULT_TELUGU_TTS_MODEL
        ).strip()

        candidates: list[tuple[str, str]] = []
        env_space = os.getenv("HF_TELUGU_TTS_SPACE")
        if env_space:
            candidates.append(("space", env_space.strip()))

        default_chain: list[tuple[str, str]] = [
            ("space", TELUGU_TTS_SPACE_PARLER),
            ("space", TELUGU_TTS_SPACE_HIMA),
            ("space", TELUGU_TTS_SPACE_SVAR),
            ("inference", TELUGU_TTS_INFERENCE_MMS),
        ]

        if selected and selected.lower() != "auto":
            kind = "inference" if selected == TELUGU_TTS_INFERENCE_MMS else "space"
            candidates.append((kind, selected))
            for item in default_chain:
                if item not in candidates:
                    candidates.append(item)
        else:
            for item in default_chain:
                if item not in candidates:
                    candidates.append(item)

        errors: list[str] = []
        for kind, target_id in candidates:
            try:
                if kind == "space":
                    self._synthesize_via_space(
                        space_id=target_id,
                        text=text,
                        voice=voice,
                        style_note=style_note,
                        output_wav_path=out_path,
                    )
                else:
                    self._synthesize_via_inference_api(
                        model_id=target_id,
                        text=text,
                        output_wav_path=out_path,
                    )
                return out_path, target_id
            except Exception as exc:
                errors.append(f"{target_id}: {exc}")
                print(f"Warning: Telugu TTS provider '{target_id}' failed ({exc}); trying next...")

        raise RuntimeError(
            "All Hugging Face Telugu TTS models failed: " + " | ".join(errors)
        )

    def close(self) -> None:
        for client in self._clients.values():
            if hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass
        self._clients.clear()
