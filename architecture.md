# Lip-Sync Character Video Studio — Visual Architecture Guide

This guide breaks down the entire repository into five complementary diagrams covering system components, API flow, sequential video/lip-sync generation, frame-locked audio engineering, and job state transitions.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph User["User Browser"]
        UI["frontend/src/App.jsx\nReact 19 + Vite UI"]
    end

    subgraph Backend["backend/ (FastAPI on Port 8000)"]
        API["main.py\nREST API + Static /runs + /"]
        Jobs["Background Worker Thread\n_launch_generation_job"]
        CharGen["character_generator.py\nStory-Only AI Cast + Portraits"]
        Planner["scene_planner.py + prompts.py\nCast + Dialogue + Duration Planner"]
        VideoGen["video_generator.py + video_utils.py\nSequential Frame Chaining"]
        LipSync["lipsync_generator.py\nOmniAvatarClient + LatentSyncClient"]
        Audio["audio_sync.py\nTTS + Tempo Lock + FFmpeg Mastering"]
        Disk[("backend/runs/run_id/\nplan.json, cast.json, clips, audio, MP4")]
    end

    subgraph External["External AI & Media Services"]
        OpenAI_LLM["OpenAI Chat + Vision\ngpt-4o-mini (Cast & Storyboard)"]
        OpenAI_IMG["OpenAI Images API\ngpt-image-2.6-* (AI Portraits)"]
        OpenAI_TTS["OpenAI Voice APIs\ngpt-realtime-2.1 / gpt-live-1.2 / gpt-audio-1.5"]
        HF_TeTTS["Hugging Face Telugu TTS\nIndic Parler-TTS / Hima / Svar / MMS"]
        HF_Wan["Hugging Face ZeroGPU\nzerogpu-aoti/wan2-2-fp8da-aoti-faster"]
        HF_Omni["Hugging Face ZeroGPU\nalexnasa/OmniAvatar"]
        HF_Latent["Hugging Face ZeroGPU\nfffiloni/LatentSync"]
        FFmpeg["imageio-ffmpeg Binary\nFFmpeg 9.0.2 (Local)"]
    end

    UI -- "HTTP /api/* & /runs/*\n(Vite Proxy in Dev)" --> API
    API --> CharGen
    API --> Planner
    API --> Jobs
    API <--> Disk

    Jobs --> CharGen
    Jobs --> Planner
    Jobs --> VideoGen
    VideoGen --> LipSync
    VideoGen --> Audio
    VideoGen <--> Disk
    Audio <--> Disk

    CharGen -- "Story -> Cast JSON + Prompts" --> OpenAI_LLM
    CharGen -- "Generate Portraits" --> OpenAI_IMG
    Planner -- "Character Images + Story" --> OpenAI_LLM
    Audio -- "English / Steerable Telugu" --> OpenAI_TTS
    Audio -- "Native Telugu Audio" --> HF_TeTTS
    VideoGen -- "gradio_client" --> HF_Wan
    LipSync -- "gradio_client" --> HF_Omni
    LipSync -- "gradio_client" --> HF_Latent
    Audio -- "subprocess" --> FFmpeg
```

---

## 2. End-to-End Request & Job Sequence

```mermaid
sequenceDiagram
    actor User
    participant FE as "Frontend (App.jsx)"
    participant API as "FastAPI (main.py)"
    participant OA as "OpenAI (Vision + TTS)"
    participant ZG as "HF ZeroGPU Spaces"
    participant FS as "backend/runs/run_id/"

    User->>FE: Upload character images + names + story
    opt Optional Preview Before Spending GPU Quota
        User->>FE: Click Preview Storyboard
        FE->>API: POST /api/plan (multipart/form-data)
        API->>FS: Save characters/ and cast.json
        API->>OA: Vision + JSON scene plan request
        OA-->>API: Scenes with speaker, voice, dialogue, motion_prompt
        API->>FS: Save plan.json
        API-->>FE: Return run_id + editable scenes
        User->>FE: Edit dialogue or motion prompts
    end

    User->>FE: Click Generate Lip-Synced Video
    FE->>API: POST /api/jobs/generate
    API->>FS: Save edited plan.json / story.txt / optional BGM
    API-->>FE: Return job_id + run_id (status queued)

    loop Poll every 2.5 seconds
        FE->>API: GET /api/jobs/{job_id}
        API-->>FE: stage, progress_percent, logs, completed clip URLs
    end

    Note over API,ZG: Background worker runs sequential clips
    API->>OA: Synthesize & align per-scene character WAVs
    loop Scene 1 to N
        API->>ZG: Generate clip_i (from character image or last_frame)
        ZG-->>API: clip_i.mp4
        API->>FS: Extract last_frame_i.png & save clip_i.mp4
    end
    API->>FS: Stitch & master final_video_synced.mp4
    FE->>API: Load final video stream from /runs/{run_id}/final_video_synced.mp4
    API-->>User: Play lip-synced ~30s video in browser
```

---

## 3. Sequential Video Generation & Lip-Sync Pipeline

This diagram shows how **speaker cuts**, **last-frame chaining**, and the **three delivery modes** in [video_generator.py](backend/video_generator.py) work together so a ~30-second story is assembled from short 4.8–5.0s clips.

```mermaid
flowchart TD
    Plan["Storyboard Plan (plan.json)\nScenes 1..N with speaker, voice, dialogue, input_source"]
    Mode{"delivery_mode?"}

    Plan --> Mode

    %% Mode 1: OmniAvatar
    Mode -- "omniavatar (1-Stage Lip-Sync)" --> OA_TTS["Pre-Synthesize & Align Audio\nAll scenes capped <= 4.8s WAV"]
    OA_TTS --> OA_Loop["For Scene i = 1..N"]
    OA_Loop --> OA_Input{"input_source == previous_last_frame?"}
    OA_Input -- "Yes (same speaker)" --> OA_Prev["Use last_frame_(i-1).png"]
    OA_Input -- "No (speaker cut)" --> OA_Char["Use prepared character PNG"]
    OA_Prev --> OA_Call["OmniAvatarClient (/infer_scene)\nImage + Dialogue WAV + Motion Prompt"]
    OA_Char --> OA_Call
    OA_Call --> OA_Extract["extract_last_frame -> last_frame_i.png"]
    OA_Extract --> OA_Next{"More scenes?"}
    OA_Next -- "Yes" --> OA_Loop
    OA_Next -- "No" --> StitchAV["stitch_av_clips (FFmpeg concat + loudnorm)"]

    %% Mode 2 & 3: Wan2.2 Base
    Mode -- "latentsync or narration" --> W_Loop["For Scene i = 1..N"]
    W_Loop --> W_Input{"input_source == previous_last_frame?"}
    W_Input -- "Yes" --> W_Prev["Use last_frame_(i-1).png"]
    W_Input -- "No" --> W_Char["Use prepared character PNG"]
    W_Prev --> W_Call["ZeroGPUVideoClient (Wan2.2 14B Fast)\nImage + Motion Prompt -> base clip_i.mp4"]
    W_Char --> W_Call
    W_Call --> W_Extract["extract_last_frame -> last_frame_i.png"]
    W_Extract --> W_Next{"More scenes?"}
    W_Next -- "Yes" --> W_Loop
    W_Next -- "No" --> Split2{"delivery_mode?"}

    Split2 -- "narration" --> StitchV["stitch_videos -> final_video.mp4\n(drops duplicate frame 0 on chained clips)"]
    StitchV --> SyncPost["sync_audio_to_run\nAlign TTS to exact clip durations + mux AAC"]

    Split2 -- "latentsync (2-Stage Lip-Sync)" --> LS_TTS["Align Dialogue WAVs\nto each base clip_i exact duration"]
    LS_TTS --> LS_Loop["For each speaking clip i"]
    LS_Loop --> LS_Call["LatentSyncClient (/generate_lip_sync_video)\nbase clip_i.mp4 + aligned_i.wav"]
    LS_Call -- "Success" --> LS_Ok["Save lip-synced clip_i.mp4"]
    LS_Call -- "Non-quota face/timeout fallback" --> LS_Fallback["Keep base clip_i.mp4 + aligned_i.wav"]
    LS_Ok --> StitchAV
    LS_Fallback --> StitchAV
```

---

## 4. Frame-Locked Audio Sync & Mastering Pipeline

Located in [audio_sync.py](backend/audio_sync.py), this pipeline ensures zero cumulative drift across all cuts.

```mermaid
flowchart LR
    Text["Scene Dialogue + Character Voice + Acting Style"] --> TTS["OpenAI gpt-4o-mini-tts\nraw_0i.wav (Cached by SHA-256)"]
    TTS --> Clean["_normalize_to_clean_wav\nFFmpeg decode fixes 0xFFFFFFFF headers\n+ trims edge silence (-48 dB)"]
    ClipDur["Target Duration\nfrom exact video frame count / fps"] --> FitCheck{"raw_dur <= available_window?"}
    Clean --> FitCheck

    FitCheck -- "Yes (fits naturally)" --> Pad["1.0x speed + 0.12s lead-in delay\n+ apad/atrim to exact 48kHz samples"]
    FitCheck -- "No (speech overflows)" --> Tempo["Pitch-preserving FFmpeg atempo chain\n+ minimal lead-in + apad/atrim"]

    Pad --> Aligned["aligned_0i.wav\nExact integer samples at 48 kHz Stereo"]
    Tempo --> Aligned

    Aligned --> MuxCheck{"BGM file provided?"}
    MuxCheck -- "No" --> Loud["loudnorm (I=-16 LUFS, TP=-1.5)\n+ AAC 192k + MP4 +faststart"]
    MuxCheck -- "Yes" --> Duck["sidechaincompress\nVoice ducks BGM smoothly (-6 ratio)\n+ fade in/out + loudnorm"]
    Duck --> Final["final_video_synced.mp4\n0.0 ms sync drift"]
    Loud --> Final
```

---

## 5. Background Job Lifecycle & Resume Mechanism

Because video generation on ZeroGPU takes minutes and free accounts have daily GPU quotas, every run writes checkpoints (`plan.json`, `cast.json`, `clips/clip_0i.mp4`, `frames/last_frame_0i.png`, `audio/raw_0i.wav`, `job_status.json`) to disk after each step.

```mermaid
stateDiagram-v2
    [*] --> queued : POST /api/jobs/generate
    queued --> starting : Worker thread starts
    starting --> planning : No plan.json yet
    starting --> synthesizing_audio : Using existing plan.json (omniavatar)
    starting --> generating_video : Using existing plan.json (Wan2.2)

    planning --> synthesizing_audio : omniavatar mode
    planning --> generating_video : latentsync or narration

    synthesizing_audio --> lip_syncing : omniavatar mode
    synthesizing_audio --> lip_syncing : latentsync stage 2
    synthesizing_audio --> completed : narration final mux done

    generating_video --> stitching : narration mode
    generating_video --> synthesizing_audio : latentsync stage 1 done

    lip_syncing --> stitching : All clips finished
    stitching --> completed : final_video_synced.mp4 written

    generating_video --> quota_exceeded : ZeroGPUQuotaError
    lip_syncing --> quota_exceeded : ZeroGPUQuotaError
    quota_exceeded --> starting : POST /api/runs/run_id/resume (reuses saved clips)

    planning --> failed : Validation or OpenAI error
    generating_video --> failed : Unrecoverable error
    completed --> [*]
```

---

## 6. Repository File Map

| Layer | File | Core Responsibility |
| :--- | :--- | :--- |
| **Frontend** | [frontend/src/App.jsx](frontend/src/App.jsx) | Character cast uploader, story editor, storyboard editor, job polling, MP4 player |
| **Frontend** | [frontend/vite.config.js](frontend/vite.config.js) | Dev proxy mapping `/api` and `/runs` to FastAPI (`127.0.0.1:8000`) |
| **API & CLI** | [backend/main.py](backend/main.py) | FastAPI endpoints, background job manager, static `/runs` & `frontend/dist`, CLI |
| **Config** | [backend/config.py](backend/config.py) | Shared path constants (`RUNS_DIR`, `REPO_ROOT`) and `.env` key lookup |
| **Planning** | [backend/prompts.py](backend/prompts.py) | Story-cast prompts, dialogue word-budgeting, and exact second allocation |
| **AI Characters** | [backend/character_generator.py](backend/character_generator.py) | Extracts cast from story text and generates OpenAI character portraits |
| **Planning** | [backend/scene_planner.py](backend/scene_planner.py) | OpenAI Vision storyboard generator and speaker-cut normalization |
| **Video I2V** | [backend/video_generator.py](backend/video_generator.py) | ZeroGPU endpoint schema discovery, duration clamping, sequential loop |
| **Lip-Sync** | [backend/lipsync_generator.py](backend/lipsync_generator.py) | `OmniAvatarClient` and `LatentSyncClient` ZeroGPU wrappers |
| **Helpers** | [backend/gradio_helpers.py](backend/gradio_helpers.py) | Exponential retry, quota detection (`ZeroGPUQuotaError`), result path parsing |
| **Video Ops** | [backend/video_utils.py](backend/video_utils.py) | Image alignment (16px multiples), exact last-frame extraction, video stitching |
| **Audio Sync** | [backend/audio_sync.py](backend/audio_sync.py) | Per-scene English/Telugu TTS, FFmpeg header/tempo alignment, BGM ducking, mastering |
| **Telugu TTS** | [backend/telugu_tts.py](backend/telugu_tts.py) | Hugging Face Telugu TTS client (`Indic Parler-TTS`, `Hima`, `Svar`, `MMS-TTS`) |
| **Tests** | [backend/tests/](backend/tests/) | 14 unit/API/FFmpeg tests across pipeline, audio sync, and lip-sync |
