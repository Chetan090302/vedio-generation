"""FastAPI entrypoint for the Telugu-narrated Tenali story video studio."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.config import ASSETS_DIR, REPO_ROOT, RUNS_DIR, load_repo_env

load_repo_env()
RUNS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Story Builder",
    description=(
        "Telugu-first Tenali story generation, stylized 3D animated scene planning, "
        "Sarvam narration, six animated video clips, and private YouTube upload."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

if ASSETS_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(ASSETS_DIR)), name="static")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
