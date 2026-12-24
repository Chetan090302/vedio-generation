# Story Builder — Architecture

**Story Builder** turns an automatically generated Tenali story and two static character portraits (**Tenali Ramakrishna** and **Sri Krishnadevaraya**) into a narrated **60-second Telugu MP4** (`6 × 10s` scenes), then uploads it to YouTube as a private video.

## End-to-End Flow

```mermaid
flowchart TD
    UI["React UI (Story Builder)\nfrontend/src/App.jsx"] -->|POST /api/generate| API["FastAPI Router\nbackend/app/api/routes.py"]
    API --> BG["Background Job Worker\n(atomic JSON status, bounded logs)"]
    BG --> STORY["sarvam.py: generate random six-scene story\nEnglish narration + Telugu dialogue"]
    STORY --> S1["OpenAI Step 1: expand_story_verbose\n350-500 word visual narrative"]
    S1 --> S2["OpenAI Step 2: plan_60s_story\nvisual_bible + 6 × 10s scenes\n(single / two_shot + supporting_cast)"]
    S2 --> PLAN["plan.json (atomic write)"]
    PLAN --> VG["generate_60s_video\nbackend/app/services/video_generator.py"]
    VG --> COMP["Frame Prep\nprepare_input_image / make_multi_character_frame"]
    COMP --> PROMPT["build_full_context_video_prompt\n(style + anchors + supporting cast + continuity)"]
    PROMPT --> HF["Hugging Face ZeroGPU I2V\n(HF_TOKENS rotation + 5-Space auto-fallback)"]
    HF --> CHAIN["Auto-chain 2 × 5s sub-clips per 10s scene\nvia extract_last_frame"]
    CHAIN --> STITCH["stitch_videos (FFmpeg)\n6 scenes → final_video.mp4 (60s pure video)"]
    STITCH --> TTS["Sarvam Bulbul Telugu TTS\none narration per scene"]
    TTS --> MUX["Mux narration with existing 60s MP4"]
    MUX --> UPLOAD["Existing YouTube uploader\nprivate upload"]
    UPLOAD --> OUT["UI Theater + YouTube link + Per-Scene Download"]
```

## Module Layout

| Path | Responsibility |
| :--- | :--- |
| [backend/app/main.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/main.py) | FastAPI entrypoint; mounts `/api`, `/static` (character assets), `/runs` (outputs), and `frontend/dist`. |
| [backend/app/api/routes.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/api/routes.py) | REST endpoints (`/health`, `/api/health`, `/api/characters`, `/api/runs`, `/api/runs/{run_id}`, `/api/generate`, `/api/runs/{run_id}/resume`, `/api/jobs/{job_id}`), atomic JSON writes, safe run reads, bounded `_JOBS` (50) and `logs` (200). |
| [backend/app/core/config.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/core/config.py) | `.env` mtime auto-reload, `OPENAI_KEY`, multi-token `HF_TOKENS` parser, static character catalog, `6 × 10s = 60s` constants, and prioritized HF I2V Space list. |
| [backend/app/core/prompts.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/core/prompts.py) | `EXPAND_STORY_SYSTEM_PROMPT`, `SCENE_BREAKDOWN_SYSTEM_PROMPT`, and `build_full_context_video_prompt()` (global `visual_bible`, lead identity anchors, left/right two-shot grounding, and `supporting_cast`). |
| [backend/app/services/story_planner.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/story_planner.py) | 2-step OpenAI planner with Vision on both static portraits, dynamic `single` / `two_shot` resolution (`composite:`), and `supporting_cast` preservation. |
| [backend/app/services/video_generator.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/services/video_generator.py) | Gradio ZeroGPU client, automatic `2 × 5s` last-frame chaining per `10s` scene, token rotation, and automatic fallback across 5 pure-video HF Spaces. |
| `sarvam.py` | Generates the random six-scene story, translates each scene to Telugu, and generates Sarvam Bulbul narration. |
| `upload.py` | Existing resumable YouTube uploader used after the narrated MP4 is ready. |
| [backend/app/utils/gradio_helpers.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/utils/gradio_helpers.py) | `ZeroGPUQuotaError`, token masking, cooldown tracking, `execute_with_hf_token_rotation()`, transient retry backoff, and `extract_video_path()`. |
| [backend/app/utils/video_utils.py](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/backend/app/utils/video_utils.py) | `prepare_input_image()`, feathered side-by-side `make_multi_character_frame()`, `extract_last_frame()`, and boundary-trimmed `stitch_videos()`. |
| [frontend/src/App.jsx](file:///c:/Users/madhu_53wg3ls/OneDrive/Documents/vedio-generation/frontend/src/App.jsx) | Single-screen **Story Builder** UI: static cast, **Generate 60s Video**, live progress/resume, previous runs, final MP4 player, YouTube link, and per-scene **Play 10s** / **Download** actions. |

## Hugging Face Space Priority (Pure Video Only)

1. `zerogpu-aoti/wan2-2-fp8da-aoti-faster` *(default — override via `HF_VIDEO_SPACE`)*
2. `Upsampler/wan-2-2-14b-image-to-video`
3. `prithivMLmods/Wan2.2-Fast`
4. `multimodalart/Hunyuan-Video-1-5`
5. `Lightricks/LTX-Video-Fast`

Quota errors rotate through all `HF_TOKENS` first. Non-quota Space failures retry twice and automatically switch to the next healthy Space in order.

## Reliability Guarantees

- **Atomic persistence:** `plan.json` and `job_status.json` are written via `.tmp` + `os.replace()`.
- **Crash-safe run listing:** `_read_json_safe()` isolates corrupted run files so `GET /api/runs` stays healthy.
- **Resumable generation:** Completed scenes and `5s` sub-clips in `backend/runs/<run_id>/` are reused on resume.
- **Stale poll protection:** Frontend tracks `activeJobIdRef` so late responses never overwrite a reset or switched run.
- **Separate media stages:** the existing scene generator creates the video-only H.264 MP4; Sarvam narration is muxed onto that finished video before upload.
