# Story Builder

A Telugu story-video studio that creates stylized 3D animated videos, built with **FastAPI**, **React/Vite**, **OpenAI**, **Sarvam**, and **Hugging Face ZeroGPU** (`Wan2.2` with automatic Space fallback). Video duration follows the generated narration and may exceed 70 seconds.

## How It Works

1. Shows the Tenali and King cast cards. The video pipeline uses the repository-root `input.png` as its only seed image.
2. OpenAI writes the six-scene story in Telugu first, then translates it into English for visual planning.
3. The planner directs six continuous stylized 3D animated scenes from story and character descriptions (without sending the cast portraits). Sarvam generates Telugu speech for each scene, and its measured durations set the matching scene lengths.
4. Hugging Face ZeroGPU generates each animated clip (chaining sub-clips via last-frame extraction when needed), with automatic `HF_TOKENS` rotation and Space fallback. The video prompts explicitly prohibit live-action and photorealistic rendering. The backend attaches each voice clip to its matching video clip, concatenates all six narrated clips, and uploads the MP4 to YouTube as **private**. It also saves a separate complete silent video for testing alternate audio tracks.

Place the starting image at `input.png` in the repository root. Scene 1 uses it as the I2V image; later scenes continue from the previous generated frame.

## Project Structure

```text
vedio-generation/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint (app.main:app)
│   │   ├── api/routes.py            # REST API, background jobs, atomic JSON writes
│   │   ├── core/
│   │   │   ├── config.py            # .env reloader, HF_TOKENS, static cast, HF Space chain
│   │   │   └── prompts.py           # Story expansion, 6×10s scene planner, full-context builder
│   │   ├── services/
│   │   │   ├── story_generator.py   # Telugu-first story generation and English translation
│   │   │   ├── story_planner.py     # OpenAI visual planner (Vision + two-shot + supporting cast)
│   │   │   ├── sarvam_audio.py      # Scene-level Telugu TTS, muxing, and concatenation
│   │   │   ├── video_generator.py   # ZeroGPU I2V runner with token rotation & Space fallback
│   │   │   └── youtube_uploader.py  # Resumable private YouTube uploads
│   │   └── utils/
│   │       ├── gradio_helpers.py    # HF token cooldown/rotation & retry helpers
│   │       └── video_utils.py       # Image prep, two-shot compositor, last-frame extract, stitch
│   ├── assets/characters/
│   │   ├── tenali_ramakrishna.jpg
│   │   └── sri_krishnadevaraya.jpeg
│   ├── runs/                        # Generated videos (resumable per run)
│   ├── tests/
│   │   ├── test_video_studio.py
│   │   ├── test_story_generator.py
│   │   └── test_sarvam_audio.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/App.jsx                  # Single-screen Story Builder UI
│   ├── src/styles.css
│   ├── index.html
│   └── vite.config.js
├── architecture.md
├── sarvam.py                        # Standalone Sarvam translation/TTS helper
├── upload.py                        # Legacy resumable YouTube uploader
└── .env                             # OpenAI, Sarvam, and HF credentials
```

## Environment Variables (`.env`)

```env
OPENAI_KEY=your_openai_key
SARVAM_API_KEY=your_sarvam_key
HF_TOKENS=["hf_token_1","hf_token_2"]
# Optional: override the Telugu narration voice
# SARVAM_TELUGU_PERSONA_ID=kavitha_te_narration
# Optional: override the default primary Hugging Face Space
# HF_VIDEO_SPACE=zerogpu-aoti/wan2-2-fp8da-aoti-faster
```

Automatic YouTube upload uses a valid `token.json` in the repository root. First-time authentication or reauthentication also requires a YouTube Data API OAuth desktop-app file named `client_secret.json`. Keep OAuth credentials private.

## Test Sarvam Translation and Speech

With `SARVAM_API_KEY` set in the repository `.env`, run:

```powershell
.\.venv\Scripts\python.exe .\sarvam_translate_tts_test.py "Hello, this is a Sarvam test."
```

The script prints the Telugu translation and saves a WAV file to `output\sarvam_translation_test.wav`. You can also run it without text to enter a sentence interactively, or pass `--output` to choose another WAV path.

## Run Locally

### Backend
From the repo root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
```
Or from inside `backend/`:
```powershell
uvicorn app.main:app --reload --port 8000
```

### Frontend
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173`.

## Tests & Build

```powershell
# Backend unit tests
.\.venv\Scripts\python.exe -m pytest backend\tests

# Frontend production build
npm --prefix frontend run build
```

See [architecture.md](./architecture.md) for the full pipeline diagram, HF Space fallback order, and reliability details.

## YouTube Upload

The backend muxes Telugu narration into each generated scene, combines the six narrated scenes, and uploads the final video as **private**. Each run also contains `silent_video.mp4`, the complete stitched video without narration, for testing other audio tracks; download it from the run in the Story Builder UI. Enable YouTube Data API v3. A valid `token.json` is sufficient for upload; `client_secret.json` is needed for first-time authentication or reauthentication. Both credential files are ignored by Git.
