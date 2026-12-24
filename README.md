# Story Builder

A 60-second Telugu story-video studio built with **FastAPI**, **React/Vite**, **OpenAI**, **Sarvam**, and **Hugging Face ZeroGPU** (`Wan2.2` with automatic Space fallback).

## How It Works

1. Shows the 2 static character portraits (**Tenali Ramakrishna** and **Sri Krishnadevaraya**).
2. Generates an original six-scene Tenali story, then OpenAI adapts it into **6 × 10-second visual scenes** (`60s` total) with a shared `visual_bible`, dynamic `single` or `two_shot` framing, and supporting cast when needed.
3. Hugging Face ZeroGPU generates each `10s` scene (auto-chaining `2 × 5s` sub-clips via last-frame extraction if the Space caps single calls at `5s`) with automatic `HF_TOKENS` rotation and 5-Space fallback.
4. Sarvam generates Telugu narration for each scene. The backend muxes the narration with the existing 60-second video and uploads the final MP4 to YouTube as **private**.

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
│   │   │   ├── story_planner.py     # 2-step OpenAI planner (Vision + two-shot + supporting cast)
│   │   │   └── video_generator.py   # ZeroGPU I2V runner with token rotation & Space fallback
│   │   └── utils/
│   │       ├── gradio_helpers.py    # HF token cooldown/rotation & retry helpers
│   │       └── video_utils.py       # Image prep, two-shot compositor, last-frame extract, stitch
│   ├── assets/characters/
│   │   ├── tenali_ramakrishna.jpg
│   │   └── sri_krishnadevaraya.jpeg
│   ├── runs/                        # Generated videos (resumable per run)
│   ├── tests/
│   │   ├── test_video_studio.py
│   │   └── test_sarvam_story.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/App.jsx                  # Single-screen Story Builder UI
│   ├── src/styles.css
│   ├── index.html
│   └── vite.config.js
├── architecture.md
├── sarvam.py                        # Random story and Sarvam Telugu narration
├── upload.py                        # Existing resumable YouTube uploader
└── .env                             # OpenAI, Sarvam, and HF credentials
```

## Environment Variables (`.env`)

```env
OPENAI_KEY=your_openai_key
SARVAM_API_KEY=your_sarvam_key
HF_TOKENS=["hf_token_1","hf_token_2"]
# Optional: override the default primary Hugging Face Space
# HF_VIDEO_SPACE=zerogpu-aoti/wan2-2-fp8da-aoti-faster
```

Automatic YouTube upload also requires a YouTube Data API OAuth desktop-app file named `client_secret.json` in the repository root. Keep OAuth credentials private.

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

After the Telugu narration is muxed into the generated video, the existing `upload.py` uploader sends it to YouTube as a **private** video. Enable YouTube Data API v3 and provide a Desktop OAuth client file named `client_secret.json` in the repository root. The uploader stores its OAuth token locally in `token.json`; both files are ignored by Git.
