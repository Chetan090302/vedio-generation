# Story Builder

A minimal, pure-video Image-Text-to-Video studio (no audio, TTS, or lip-sync) built with **FastAPI**, **React/Vite**, **OpenAI**, and **Hugging Face ZeroGPU** (`Wan2.2` with automatic Space fallback).

## How It Works

1. Shows the 2 static character portraits (**Tenali Ramakrishna** and **Sri Krishnadevaraya**).
2. Takes your initial story in the **Story Builder** UI.
3. OpenAI expands the story into rich visual detail and breaks it into **6 × 10-second scenes** (`60s` total) with a shared `visual_bible`, dynamic `single` or `two_shot` framing, and generated `supporting_cast` (ministers, guards, villagers, crowds) when needed by the story.
4. Hugging Face ZeroGPU generates each `10s` scene (auto-chaining `2 × 5s` sub-clips via last-frame extraction if the Space caps single calls at `5s`) with automatic `HF_TOKENS` rotation and 5-Space fallback, then stitches everything into `final_video.mp4`.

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
│   ├── tests/test_video_studio.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/App.jsx                  # Single-screen Story Builder UI
│   ├── src/styles.css
│   ├── index.html
│   └── vite.config.js
├── architecture.md
└── .env                             # OPENAI_KEY and HF_TOKENS
```

## Environment Variables (`.env`)

```env
OPENAI_KEY=your_openai_key
HF_TOKENS=["hf_token_1","hf_token_2"]
# Optional: override the default primary Hugging Face Space
# HF_VIDEO_SPACE=zerogpu-aoti/wan2-2-fp8da-aoti-faster
```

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
.\.venv\Scripts\python.exe -m pytest backend\tests\test_video_studio.py

# Frontend production build
npm --prefix frontend run build
```

See [architecture.md](./architecture.md) for the full pipeline diagram, HF Space fallback order, and reliability details.

## Upload a Video to YouTube

1. Enable **YouTube Data API v3** in the Google Cloud project for your OAuth client.
2. Download an OAuth client JSON for a **Desktop app** and save it as `youtube key 54321.json` in the repository root. Keep this file private; it is ignored by Git. If you use a different filename or location, pass it with `--client-secrets`.
3. Install the uploader dependencies:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-youtube.txt
   ```

4. Run the uploader with a video path and title:

   ```powershell
   .\.venv\Scripts\python.exe youtube_upload.py "backend\runs\<run-id>\final_video.mp4" --title "My video" --description "Video description" --tags story tenali
   ```

   The first run opens a Google sign-in and consent page. The OAuth token is saved locally as `.youtube_token.json` and is ignored by Git. Uploads are **private** by default; use `--privacy unlisted` or `--privacy public` only when you want that visibility.
