import os
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError

# YouTube upload permission
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

# Configuration
BASE_DIR = Path(__file__).resolve().parent
CLIENT_SECRET_FILE = BASE_DIR / "client_secret.json"
TOKEN_FILE = BASE_DIR / "token.json"
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB


def get_youtube():
    """Authenticate with Google and return the YouTube API client."""

    creds = None

    # Load previously saved credentials
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(
            TOKEN_FILE,
            SCOPES
        )

    # Check whether credentials are valid
    if not creds or not creds.valid:

        # Refresh expired credentials automatically
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())

        else:
            # First-time browser authentication
            if not CLIENT_SECRET_FILE.is_file():
                raise FileNotFoundError(
                    f"OAuth credentials file not found: {CLIENT_SECRET_FILE}"
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                CLIENT_SECRET_FILE,
                SCOPES
            )

            creds = flow.run_local_server(port=0)

        # Save credentials for future uploads
        with open(TOKEN_FILE, "w", encoding="utf-8") as token:
            token.write(creds.to_json())

    return build(
        "youtube",
        "v3",
        credentials=creds
    )


def upload_vedio(
    path,
    title,
    description="",
    tags=None,
    category="22",
    privacy="private",
    made_for_kids=False
):
    """Upload a video to YouTube using resumable upload."""

    video_path = Path(path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    youtube = get_youtube()

    # Video metadata
    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": tags or [],
            "categoryId": category
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": made_for_kids
        }
    }

    # Prepare video file for resumable upload
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=CHUNK_SIZE,
        resumable=True
    )

    # Start upload request
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media
    )

    response = None

    print(f"Uploading: {video_path.name}")

    # Upload video in chunks
    while response is None:

        status, response = request.next_chunk()

        if status:
            progress = int(status.progress() * 100)
            print(f"Upload progress: {progress}%")

    video_id = response["id"]

    print("\nUpload completed successfully!")
    print(f"Video ID: {video_id}")
    print(f"Video URL: https://youtu.be/{video_id}")

    return video_id


if __name__ == "__main__":

    try:
        upload_vedio(
            path="Tenali ramakrishna videos.mp4",
            title="Tenaliramakrishna Puzzle Solution",
            description="Tenaliramakrishna is a legendary figure in Indian folklore, known for his wit and intelligence. This video presents a puzzle that showcases his cleverness and problem-solving skills.",
            tags=["Tenalir", "api", "technology"],
            category="22",
            privacy="private",
            made_for_kids=True
        )

    except HttpError as error:
        print("YouTube API error:", error)

    except Exception as error:
        print("Error:", error)
