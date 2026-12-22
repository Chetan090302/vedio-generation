# Lip-Synced Character Video Studio

Full-stack prototype that takes **character images + character names + an initial whole story** and generates a sequential **~30-second lip-synced video** where characters deliver their lines with frame-locked OpenAI TTS audio.

## Repository Structure

```text
.
├── .env                  # HF_TOKEN & OPENAI_KEY
├── .venv/                # Python virtual environment
├── backend/              # FastAPI backend, OpenAI planner, ZeroGPU I2V + Lip-Sync & FFmpeg mastering
│   ├── main.py           # FastAPI server (/api/plan, /api/jobs/generate, /api/runs) & CLI
│   ├── prompts.py        # Dialogue, voice-casting & motion storyboard prompts
│   ├── scene_planner.py  # OpenAI Vision character-aware scene planner
│   ├── video_generator.py# Sequential I2V + last-frame chaining + lip-sync pipeline
│   ├── lipsync_generator.py # OmniAvatar & LatentSync ZeroGPU clients
│   ├── audio_sync.py     # Per-scene OpenAI TTS, tempo alignment, loudness mastering & muxing
│   ├── video_utils.py    # Frame extraction & video stitching utilities
│   ├── config.py         # Shared path & .env loader
│   ├── requirements.txt
│   ├── Dockerfile
│   └── tests/
└── frontend/             # React + Vite studio UI
    ├── package.json
    ├── vite.config.js    # Proxies /api and /runs -> http://127.0.0.1:8000
    └── src/App.jsx
```

## Quick Start

1. **Start the backend API** (from `backend/`):
   ```powershell
   cd backend
   ..\.venv\Scripts\uvicorn.exe main:app --reload --port 8000
   ```
2. **Start the frontend UI** (in a second terminal, from `frontend/`):
   ```powershell
   cd frontend
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser:
   - Upload your character images and enter each character's name (and optional voice).
   - Enter your initial whole story.
   - Choose a lip-sync engine (**OmniAvatar** 1-stage lip-synced character delivery or **Wan2.2 + LatentSync** 2-stage motion + mouth lip-sync).
   - Click **Preview Storyboard** to inspect/edit character dialogue before spending ZeroGPU quota, or **Generate Lip-Synced Video**.
   - Previously generated runs appear in the **Load existing run** dropdown in the header.

## Running Backend Tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```
