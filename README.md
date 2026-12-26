# Story Builder

A production-ready **3D Animated Story Video Studio** built with **FastAPI**, **React/Vite**, **OpenAI**, **Hugging Face ZeroGPU** (`Wan2.2` with 5-Space fallback), and **ElevenLabs / Sarvam** Telugu narration.

## Execution Modes

1. **Generate Narrated Video** *(both checkboxes unticked)* — **Video-first frame-aware sync**:
   - Generates 6 × `10.0s` continuous 3D video scenes (`2 × 5.0s` chained from `input.png`).
   - OpenAI Vision inspects **10 timestamped keyframes (`~1 fps`)** from each rendered scene to write the exact matching Telugu line (`15–20` words), emotion, and `eleven_v3` delivery tag.
   - **ElevenLabs** (default **Brian** `nPczCjzI2devNBz1zQrb`) or **Sarvam** synthesizes 6 WAVs locked to **`10.0s`** each + `combined_audio.mp3`.
   - FFmpeg deterministically muxes (`1080×1920`, `16fps`, `48kHz` AAC, `loudnorm`), validates drift, runs OpenAI semantic QA (`qa_report.json`), and uploads privately to YouTube if `client_secret.json` / `token.json` exist.
2. **3D Video Only** — generates the smooth `16fps` silent 3D MP4 (skips narration & upload).
3. **Audio Only** — generates the 6-scene Telugu story, 6 WAV clips, and **`combined_audio.mp3`** without using Hugging Face GPU.

## Environment Variables (`.env`)

```env
OPENAI_KEY=your_openai_key
HF_TOKENS=["hf_token_1","hf_token_2"]

# Choose narration provider: elevenlabs | sarvam
TTS_PROVIDER=elevenlabs

# ElevenLabs (used when TTS_PROVIDER=elevenlabs)
ELEVENLABS_API_KEY=your_elevenlabs_api_key
ELEVENLABS_VOICE_ID=nPczCjzI2devNBz1zQrb
# ELEVENLABS_MODEL_ID=eleven_v3

# Sarvam (used when TTS_PROVIDER=sarvam)
# SARVAM_API_KEY=your_sarvam_key
# SARVAM_TTS_MODEL=bulbul:v4-flash
# SARVAM_TELUGU_PERSONA_ID=kavitha_te_narration

# Optional tuning
# QA_KEYFRAME_COUNT=10
# HF_VIDEO_SPACE=zerogpu-aoti/wan2-2-fp8da-aoti-faster
```

## Run Locally

### Backend
From inside `backend/`:
```powershell
uvicorn app.main:app --reload --port 8000
```
Or from repo root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

### Frontend
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173`.

## Tests & Build

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests
npm --prefix frontend run build
```

See [architecture.md](./architecture.md) for the full pipeline diagram, module table, HF Space priority, and reliability guarantees.
