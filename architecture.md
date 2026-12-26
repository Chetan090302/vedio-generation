# Story Builder — Architecture

**Story Builder** turns an optional seed idea and the repository-root `input.png` into a stylized **3D animated MP4** across six continuous **10-second scenes** (`6 × 10s = 60s`). It supports three execution modes:

- **Narrated Video (`video_only=false, audio_only=false`):** **Video-first frame-aware narration** — generates all 6 × `10.0s` silent 3D scenes first, uses OpenAI Vision (`10` timestamped frames / `~1 fps` per scene) to write frame-matched Telugu narration + emotion + `eleven_v3` delivery tag, synthesizes `10.0s`-locked audio via **ElevenLabs** (default **Brian** `nPczCjzI2devNBz1zQrb`) or **Sarvam** (`TTS_PROVIDER` in `.env`), deterministically muxes & validates A/V sync, runs final QA (`qa_report.json`), and uploads privately to YouTube when OAuth credentials (`client_secret.json` / `token.json`) exist.
- **3D Video Only (`video_only=true`):** Generates six continuous 10s scenes (in `5s` sub-clips), smooths the final video with `smooth_video_fps(..., target_fps=16.0)`, and skips narration and upload.
- **Audio Only (`audio_only=true`):** Generates the 6-scene Telugu story and synthesizes 6 scene WAVs + **`combined_audio.mp3`** with the active `TTS_PROVIDER` (`elevenlabs` or `sarvam`) without calling Hugging Face GPU.

## End-to-End Flow (Narrated Mode — Video-First Sync)

```mermaid
flowchart TD
    UI["React UI (Story Builder)\nfrontend/src/App.jsx"] -->|POST /api/generate| API["FastAPI Router\nbackend/app/api/routes.py"]
    API --> BG["Background Job Worker\n(atomic JSON status, max 150 logs)"]
    BG --> STORY["story_generator.py\n6-scene Telugu story (<=120 words)\n+ English translation + visual direction"]
    STORY --> PLAN["story_planner.py (gpt-6.2-sol)\nvisual_bible + 6 × 10s scenes\n(strict identity lock + zero lip movement)"]
    PLAN --> VG["video_generator.py\n6 × 10s (2 × 5s chained) from input.png\nHF_TOKENS rotation + 5-Space fallback\n+ cumulative_02..06.mp4 previews"]
    VG --> DIR["scene_qa.py: direct_narration_from_frames\n10 timestamped frames (~1 fps) per scene\n→ telugu_text + emotion + delivery_tag"]
    DIR --> TTS["sarvam_audio.py (elevenlabs | sarvam)\n6 WAVs locked to 10.0s + combined_audio.mp3"]
    TTS --> MUX["FFmpeg Mux + Concat + Validate\n1080×1920, 16fps, 48kHz AAC, loudnorm"]
    MUX --> QA["scene_qa.py: run_semantic_qa\nqa_report.json (score, PASS/WARN, drift_ms)"]
    QA --> YT{"client_secret.json /\ntoken.json present?"}
    YT -->|Yes| UPLOAD["youtube_uploader.py\nprivate upload"]
    YT -->|No| DONE["UI Theater + Per-Scene & 1–N Download"]
    UPLOAD --> DONE
```

## Module Layout

| Path | Responsibility |
| :--- | :--- |
| [backend/app/main.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/main.py) | FastAPI entrypoint; mounts `/api`, `/static` (character assets), `/runs` (outputs), and `frontend/dist`. |
| [backend/app/api/routes.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/api/routes.py) | REST endpoints (`/health`, `/api/health`, `/api/characters`, `/api/runs`, `/api/runs/{run_id}`, `/api/generate`, `/api/runs/{run_id}/resume`, `/api/jobs/{job_id}`), `_build_scene_display_summary()` (50–100 word UI summary), auto-stitching of missing `cumulative_02..06.mp4` for past runs, atomic JSON writes with Windows/OneDrive `PermissionError` retries, bounded `_JOBS` (`50`) and `logs` (`150`), and safe optional YouTube upload. |
| [backend/app/core/config.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/core/config.py) | `.env` mtime auto-reload, `OPENAI_KEY`, multi-token `HF_TOKENS` parser, `INPUT_IMAGE_PATH` (`input.png`), `SCENE_COUNT = 6`, `SCENE_DURATION_SECONDS = 10.0`, `TARGET_CLIP_DURATION_SECONDS = 5.0`, `DEFAULT_VIDEO_SEED` (`42`), static character catalog, and prioritized HF I2V Space list. |
| [backend/app/core/prompts.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/core/prompts.py) | `EXPAND_STORY_SYSTEM_PROMPT`, `SCENE_BREAKDOWN_SYSTEM_PROMPT`, strict identity-lock & zero-lip-movement directives, `merge_negative_prompt()`, and `build_full_context_video_prompt()`. |
| [backend/app/services/story_generator.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/story_generator.py) | Generates the 6-scene Telugu story (`MAX_TELUGU_WORDS = 120`, `16–20` words/scene for `~10s`), English translation, and allowed emotions (`normal`, `angry`, `happy`, `sad`, `fearful`). |
| [backend/app/services/story_planner.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/story_planner.py) | 2-step OpenAI planner (`gpt-6.2-sol`), dynamic `single` / `two_shot` scene planning, and `supporting_cast` preservation. |
| [backend/app/services/video_generator.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/video_generator.py) | ZeroGPU client, `input.png` seed frame, `2 × 5.0s` last-frame chaining per `10.0s` scene, cumulative preview stitching (`cumulative_02..06.mp4`), `HF_TOKENS` rotation, and 5-Space auto-fallback. |
| [backend/app/services/sarvam_audio.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/sarvam_audio.py) | 2-provider Telugu TTS (`TTS_PROVIDER=elevenlabs|sarvam`), ElevenLabs `eleven_v3` emotion tags + Brian default (`nPczCjzI2devNBz1zQrb`), stdlib `wave` duration check, per-scene `10.0s` locking (`atempo` / `apad` / `atrim`), `concatenate_audio_clips()` (`.mp3` / `.wav`), deterministic `mux_scene_audio()`, `measure_sync_metrics()`, and `validate_final_video()`. |
| [backend/app/services/scene_qa.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/scene_qa.py) | `extract_keyframes()` (default **`10` frames / `~1 fps`**, configurable via `QA_KEYFRAME_COUNT`), `direct_narration_from_frames()` (writes `narration_direction.json`), and `run_semantic_qa()` (writes `qa_report.json`). |
| [backend/app/services/youtube_uploader.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/youtube_uploader.py) | Optional resumable YouTube uploader (`youtube.upload` scope, 8 MB chunks) using `client_secret.json` / `token.json`. |
| [backend/app/utils/gradio_helpers.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/utils/gradio_helpers.py) | `ZeroGPUQuotaError`, token masking, cooldown tracking, `execute_with_hf_token_rotation()`, transient retry backoff, and `extract_video_path()`. |
| [backend/app/utils/video_utils.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/utils/video_utils.py) | `prepare_input_image()`, `make_multi_character_frame()`, `extract_last_frame()`, boundary-trimmed `stitch_videos()`, and `smooth_video_fps()`. |
| [frontend/src/App.jsx](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/frontend/src/App.jsx) | Single-screen **Story Builder** UI: static cast, **3D Video Only** & **Audio Only** checkboxes, live progress/resume, **Generated Audio Tracks** (`combined_audio.mp3` + per-scene WAV), final MP4 player, and per-scene **Play clip / Download** + **Play 1–N / Download 1–N** buttons. |
| `scripts/` | Archived standalone scratch scripts (not imported by `backend/app/`). |
| [pyrightconfig.json](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/pyrightconfig.json) | Configures VS Code Pylance/Pyright import resolution for `backend` + `.venv`. |

## Hugging Face Space Priority (Pure Video Only)

1. `zerogpu-aoti/wan2-2-fp8da-aoti-faster` *(default — override via `HF_VIDEO_SPACE`)*
2. `Upsampler/wan-2-2-14b-image-to-video`
3. `prithivMLmods/Wan2.2-Fast`
4. `multimodalart/Hunyuan-Video-1-5`
5. `Lightricks/LTX-Video-Fast`

Quota errors rotate through all `HF_TOKENS` first. Non-quota Space failures retry twice and automatically switch to the next healthy Space in order.

## Reliability Guarantees

- **Atomic persistence:** `story.json`, `plan.json`, `narration_direction.json`, `qa_report.json`, and `job_status.json` are written via `.tmp` + `os.replace()` with exponential backoff for Windows/OneDrive locks.
- **Crash-safe run listing:** `_read_json_safe()` isolates corrupted run files so `GET /api/runs` stays healthy.
- **Exact timing & sync:** Every scene locks to **`10.0s`** (`2 × 5.0s`), muxes at uniform `16fps` / `48kHz` AAC with `loudnorm`, and validates total drift.
- **Graceful optional steps:** Missing YouTube OAuth credentials skip upload cleanly; transient QA errors never discard a completed video.
- **Stale poll protection:** Frontend tracks `activeJobIdRef` so late responses never overwrite a reset or switched run.
