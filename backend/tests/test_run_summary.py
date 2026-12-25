from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import routes


def test_run_summary_exposes_complete_silent_video(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_id = "run_test"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "plan.json").write_text(
        json.dumps({"title": "Story", "scenes": []}),
        encoding="utf-8",
    )
    (run_dir / "silent_video.mp4").write_bytes(b"silent video")
    monkeypatch.setattr(routes, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(routes, "_static_char_url_map", lambda: {})

    summary = routes._inspect_run_summary(run_dir)

    assert summary["silent_video_url"] == (
        f"/runs/{run_id}/silent_video.mp4"
    )


def test_atomic_json_write_retries_transient_windows_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "job_status.json"
    original_replace = routes.os.replace
    attempts = 0

    def replace_with_transient_lock(source, destination) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(5, "Access is denied", str(destination))
        original_replace(source, destination)

    monkeypatch.setattr(routes.os, "replace", replace_with_transient_lock)
    monkeypatch.setattr(routes.time, "sleep", lambda _: None)

    routes._write_json_atomic(path, {"status": "running"})

    assert attempts == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "status": "running"
    }
    assert list(tmp_path.glob("*.tmp")) == []
