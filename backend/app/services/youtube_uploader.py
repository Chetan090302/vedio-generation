"""Resumable YouTube uploads for completed narrated videos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import REPO_ROOT

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRET_FILE = REPO_ROOT / "client_secret.json"
TOKEN_FILE = REPO_ROOT / "token.json"
CHUNK_SIZE = 8 * 1024 * 1024


def _get_youtube() -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    credentials = None
    if TOKEN_FILE.is_file():
        credentials = Credentials.from_authorized_user_file(
            str(TOKEN_FILE),
            SCOPES,
        )

    if not credentials or not credentials.valid:
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
        else:
            if not CLIENT_SECRET_FILE.is_file():
                raise FileNotFoundError(
                    f"YouTube OAuth credentials are missing: {CLIENT_SECRET_FILE}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CLIENT_SECRET_FILE),
                SCOPES,
            )
            credentials = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(credentials.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=credentials)


def upload_video(
    video_path: Path,
    *,
    title: str,
    description: str,
    tags: list[str],
    privacy: str = "private",
    made_for_kids: bool = False,
) -> str:
    path = Path(video_path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Video to upload not found: {path}")
    if privacy not in {"private", "unlisted", "public"}:
        raise ValueError(f"Unsupported YouTube privacy status: {privacy}")

    from googleapiclient.http import MediaFileUpload

    youtube = _get_youtube()
    request = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": title[:100],
                "description": description,
                "tags": tags,
                "categoryId": "22",
            },
            "status": {
                "privacyStatus": privacy,
                "selfDeclaredMadeForKids": made_for_kids,
            },
        },
        media_body=MediaFileUpload(
            str(path),
            mimetype="video/mp4",
            chunksize=CHUNK_SIZE,
            resumable=True,
        ),
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"YouTube upload progress: {int(status.progress() * 100)}%")

    video_id = response.get("id")
    if not video_id:
        raise RuntimeError("YouTube upload completed without returning a video ID.")
    return video_id
